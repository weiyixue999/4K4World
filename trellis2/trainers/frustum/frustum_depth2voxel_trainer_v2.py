"""V2 Depth2Voxel trainer：在线聚合稠密逐帧点云和图像特征。"""

from __future__ import annotations

import os
import json
import time
import subprocess
import functools
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import torch.nn.functional as F

from ...modules import sparse as sp
from ...models.multiviewfusion import aggregate_voxel_observations
from ...utils.data_utils import recursive_to_device, cycle, BalancedResumableSampler
from ...utils.loss_utils import ssim, lpips
from ..basic import BasicTrainer
from ..camera_utils import CameraUtils
from trellis2.representations.frustumgs import (
    FGModel,
    FG_Composer,
)
import torchvision.utils as vutils
from PIL import Image
from easydict import EasyDict as edict
from .construct_featured_voxel import (
    DepthPointVoxelFeatureSampler,
    DepthPointVoxelShuffleFeatureSampler,
    FrustumDinoFeatureBackend,
    FrustumMobileNetFeatureBackend,
)
from ...representations.frustumgs.voxel_geometry import (
    build_planes_depth,
)
from .checker_utils import LoggerAndCheck
from .loss_utils import LossEngine
from ...renderers.gaussian_render import GaussianRender


class _IndexSubset:
    """A tiny dataset view that preserves the wrapped dataset's collate/load API."""

    def __init__(self, dataset, indices, name="subset", deterministic_seed=None):
        self.dataset = dataset
        self.indices = [int(index) for index in indices]
        self.name = str(name)
        self.deterministic_seed = deterministic_seed
        if hasattr(dataset, "loads"):
            self.loads = [dataset.loads[index] for index in self.indices]
        else:
            self.loads = [1] * len(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = self.indices[index]
        if self.deterministic_seed is not None:
            getter = getattr(self.dataset, "get_deterministic_item", None)
            if getter is not None:
                return getter(source_index, seed=self.deterministic_seed)
        return self.dataset[source_index]

    def collate_fn(self, *args, **kwargs):
        return self.dataset.collate_fn(*args, **kwargs)

    def set_training_step(self, *args, **kwargs):
        setter = getattr(self.dataset, "set_training_step", None)
        if setter is not None:
            setter(*args, **kwargs)

    def __str__(self):
        return f"{self.name}({len(self.indices)}/{len(self.dataset)} from {self.dataset})"

    @property
    def requires_main_process_loading(self):
        return bool(getattr(self.dataset, "requires_main_process_loading", False))


class _BenchmarkSubset:
    """Fixed manifest-backed validation scenes, separate from training data."""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = [int(index) for index in indices]
        self.loads = [1] * len(self.indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        source_index = self.indices[index]
        manifest_path = Path(self.dataset.benchmark_manifests[source_index])
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        item = self.dataset.get_benchmark_item(source_index)
        source_entries = list(manifest["context"])
        target_entries = list(manifest["target"])
        source_names = [str(entry["filename"]) for entry in source_entries]
        target_names = [str(entry["filename"]) for entry in target_entries]
        source_scene = Path(manifest["source"]).expanduser().resolve()
        masks = []
        for frame_name in [*source_names, *target_names]:
            mask_path = source_scene / "render_mask" / f"{Path(frame_name).stem}.png"
            if not mask_path.is_file():
                raise FileNotFoundError(f"Formal validation mask is missing: {mask_path}")
            with Image.open(mask_path) as image:
                array = np.asarray(image.convert("L"), dtype=np.uint8) >= 128
            masks.append(torch.from_numpy(np.ascontiguousarray(array))[None])
        masks = torch.stack(masks).bool()
        if self.dataset.preprocessors["dl3dv_selected"].view_depth_source == "resplat":
            masks = self.dataset._get_resplat_depth_provider().prepare_masks(masks)
        output_size = tuple(map(int, item["x_ref_image"].shape[-2:]))
        if tuple(masks.shape[-2:]) != output_size:
            masks = F.interpolate(masks.float(), size=output_size, mode="nearest").bool()
        source_count = len(source_names)
        base_name = str(manifest["base_frame"])
        item.update(
            {
                "x_scene_id": manifest_path.parent.name,
                "x_source_frame_names": source_names,
                "x_target_frame_names": target_names,
                "x_source_yaw_degrees": torch.tensor(
                    [float(entry["yaw_degrees_from_base"]) for entry in source_entries],
                    dtype=torch.float32,
                ),
                "x_target_yaw_degrees": torch.tensor(
                    [float(entry["yaw_degrees_from_base"]) for entry in target_entries],
                    dtype=torch.float32,
                ),
                "x_source_is_base": torch.tensor(
                    [name == base_name for name in source_names], dtype=torch.bool
                ),
                "x_source_evaluation_mask": masks[:source_count],
                "x_target_evaluation_mask": masks[source_count:],
            }
        )
        return item

    def collate_fn(self, *args, **kwargs):
        return self.dataset.collate_fn(*args, **kwargs)

    @property
    def requires_main_process_loading(self):
        return bool(getattr(self.dataset, "requires_main_process_loading", False))


def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def print_gpu():
    """极简显存打印：仅输出已用/峰值显存（MB）"""
    if torch.cuda.is_available():
        a = torch.cuda.memory_allocated() / 1024**2
        m = torch.cuda.max_memory_allocated() / 1024**2
        print(f"GPU显存：已用{a:.0f}MB | 峰值{m:.0f}MB")
        torch.cuda.reset_max_memory_allocated()  # 重置峰值，方便后续监控


def recoder(path_dict, key, val):
    path_dict[key] += val


def get_rank():
    # 分布式训练：获取真实 rank
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    # 单卡训练：默认 rank = 0
    else:
        return 0


class Validator:
    """Own validation execution while transparently using Trainer state."""

    def __init__(self, trainer):
        object.__setattr__(self, "trainer", trainer)

    def __getattr__(self, name):
        return getattr(self.trainer, name)

    def __setattr__(self, name, value):
        if name == "trainer":
            object.__setattr__(self, name, value)
        else:
            setattr(self.trainer, name, value)

    def refresh_validation_subset(self, step):
        """Resample diagnostics without changing the training sampler."""
        if not self.validation_resample_each_run or not self.is_master:
            return
        full_dataset = getattr(self, "full_dataset", None)
        if full_dataset is None:
            raise RuntimeError("cannot resample validation before full_dataset is set")
        forced = list(self.validation_forced_indices)
        count = min(int(self.validation_count), len(full_dataset))
        if len(forced) > count:
            raise RuntimeError("validation_count is smaller than forced validation paths")
        candidates = np.asarray(
            [index for index in range(len(full_dataset)) if index not in set(forced)],
            dtype=np.int64,
        )
        random_count = count - len(forced)
        rng = np.random.default_rng(int(self.validation_seed) + int(step))
        sampled = rng.choice(candidates, size=random_count, replace=False).tolist()
        indices = [*forced, *sorted(int(index) for index in sampled)]
        self.validation_indices = indices
        self.validation_dataset = _IndexSubset(
            full_dataset,
            indices,
            name="validation",
            deterministic_seed=self.validation_seed,
        )
        self.validation_dataloader = DataLoader(
            self.validation_dataset,
            batch_size=1,
            num_workers=(
                0
                if bool(
                    getattr(
                        self.validation_dataset,
                        "requires_main_process_loading",
                        False,
                    )
                )
                else self.validation_num_workers
            ),
            pin_memory=True,
            drop_last=False,
            shuffle=False,
            collate_fn=functools.partial(self.validation_dataset.collate_fn, split_size=None),
        )
        validation_root = os.path.join(
            self.output_dir, "validation_videos", f"step_{int(step):07d}"
        )
        os.makedirs(validation_root, exist_ok=True)
        with open(os.path.join(validation_root, "validation_scenes.json"), "w") as fp:
            json.dump(
                {
                    "seed": int(self.validation_seed) + int(step),
                    "indices": indices,
                    "paths": [str(full_dataset.instances[index]["path"]) for index in indices],
                },
                fp,
                indent=2,
            )
        print(
            f"[validation-resample] step={step} scenes={len(indices)} forced={len(forced)}",
            flush=True,
        )

    @staticmethod
    def _render_preview_scene_tag(x_scene):
        """Return a short dataset tag for dataset-specific preview PNGs."""
        if x_scene is None:
            return None
        value = x_scene
        if isinstance(value, (list, tuple)):
            value = value[0] if len(value) > 0 else None
        if value is None:
            return None
        text = str(value).lower()
        if "dl3dv" in text:
            return "dl3dv"
        if "bedlam" in text:
            return "bedlam"
        safe = "".join(c if c.isalnum() else "_" for c in text).strip("_")
        return safe[:48] or None

    def _save_render_preview(self, grid, suffix=None):
        """Write the rolling preview and preserve the experiment's initial render.

        ``output_v*.png`` remains the rolling preview used for quick monitoring.
        The first preview written for each filename is additionally saved as
        ``*_iter000000.png`` and is never overwritten.  This deliberately uses
        the first preview of the *current experiment* rather than ``self.step``:
        a finetuning run may start from a non-zero checkpoint step, but its
        unoptimized starting render is still iteration zero for that run.
        """
        filename = self.render_preview_filename
        # Configs should be portable across experiment names.  Treat a relative
        # preview name as relative to this run's output directory, never to the
        # repository working directory.
        if not os.path.isabs(filename):
            filename = os.path.join(self.output_dir, filename)
        if suffix:
            stem, ext = os.path.splitext(filename)
            filename = f"{stem}_{suffix}{ext or '.png'}"
        if hasattr(self, "_has_enough_disk_space") and not self._has_enough_disk_space(
            filename, "render preview"
        ):
            return
        name = self.trainer.__class__.__name__
        snake = "".join([f"_{c.lower()}" if c.isupper() else c for c in name]).lstrip("_")
        if hasattr(self, "writer") and self.writer is not None:
            tag = f"render_preview/{snake}"
            if suffix:
                tag = f"{tag}/{suffix}"
            self.writer.add_image(
                tag,
                grid.detach().float().clamp(0, 1),
                self.step,
            )
            if self.render_preview_flush:
                self.writer.flush()
        if self.render_preview_save_png:
            preview_parent = os.path.dirname(os.path.abspath(filename))
            os.makedirs(preview_parent, exist_ok=True)
            preview = Image.fromarray(
                (grid.permute(1, 2, 0).detach().cpu().numpy() * 255).astype("uint8")
            )
            preview.save(filename)

            stem, ext = os.path.splitext(filename)
            initial_filename = f"{stem}_iter000000{ext or '.png'}"
            # The file-existence guard makes the initial preview immutable even
            # when training resumes in an existing output directory.
            if not os.path.exists(initial_filename):
                if not hasattr(self, "_has_enough_disk_space") or self._has_enough_disk_space(
                    initial_filename, "initial render preview"
                ):
                    preview.save(initial_filename)

    def _save_scene_render_preview(self, grid, x_path):
        """Save one rank's preview under a stable per-scene directory."""
        value = x_path
        while isinstance(value, (list, tuple)):
            value = value[0] if value else None
        if value is None:
            raise ValueError("Per-scene render preview requires x_path")
        scene_path = Path(str(value))
        shard = scene_path.parent.name or "scenes"
        scene = scene_path.name
        filename = os.path.join(
            self.output_dir,
            self.render_preview_per_scene_dir,
            shard,
            scene,
            os.path.basename(self.render_preview_filename),
        )
        if hasattr(self, "_has_enough_disk_space") and not self._has_enough_disk_space(
            filename, "per-scene render preview"
        ):
            return
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        preview = Image.fromarray(
            (grid.permute(1, 2, 0).detach().float().clamp(0, 1).cpu().numpy() * 255).astype("uint8")
        )
        preview.save(filename)

    def snapshot(self):
        """Save decoded Gaussian samples using the same online aggregation path."""
        if hasattr(self, "_join_data_prefetch"):
            self._join_data_prefetch()
        tracked = [
            model
            for name, model in self.models.items()
            if name
            in {
                "encoder",
                "decoder",
                "cnn_feature",
                "dino_feature",
                "cnn_dino_fusion",
                "context_feature_residual",
                "point_fusion",
                "point_fusion_dino",
                "feature_fusion",
                "base_image_condition",
            }
        ]
        previous_modes = [model.training for model in tracked]
        for model in tracked:
            model.eval()
        with torch.no_grad():
            data = recursive_to_device(next(self.data_iterator), self.device)
            if isinstance(data, list):
                data = data[0]
            x_intrinsic = self._resolve_current_plane_intrinsic(
                data["x_intrinsic"],
                data.get("x_image_intrinsic"),
                data["x_ref_image"],
                data["x_ref_view_idx"],
                data.get("x_image_size"),
            )
            sparse_build = self._build_sparse_input(
                pcd=data["pcd"],
                frustum_mask=data["frustum_mask"],
                pcd_conf=data["pcd_conf"],
                x_ref_image=data["x_ref_image"],
                x_intrinsic=x_intrinsic,
                x_c2w=data["x_c2w"],
                x_ref_view_idx=data["x_ref_view_idx"],
                x_image_intrinsic=data.get("x_image_intrinsic"),
                x_image_size=data.get("x_image_size"),
                x_multiview_feature=data.get("x_multiview_feature"),
            )
            sparse_input = sparse_build
            z, _, _ = self.models["encoder"](sparse_input, sample_posterior=False, return_raw=True)
            decoded = self._decode_latent(
                z,
                x_ref_image=data["x_ref_image"],
                x_ref_view_idx=data["x_ref_view_idx"],
            )
            pred_x = decoded[0] if isinstance(decoded, (tuple, list)) else decoded
            folder = os.path.join(
                self.output_dir,
                "gaussian_samples",
                f"rank_{get_rank()}",
                f"step_{self.step:07d}",
            )
            os.makedirs(folder, exist_ok=True)
            intrinsics = self.camera_utils.intrinsics_as_tensor(
                x_intrinsic, pred_x.shape[0], device=pred_x.feats.device
            )
            for batch_idx in range(min(pred_x.shape[0], self.snapshot_batch_size)):
                intrinsic = intrinsics[batch_idx]
                self.FG_pred.set_scene_plane_geometry(intrinsic)
                features, xyz = self._compose_predicted_gaussians(
                    pred_x[batch_idx].coords[:, 1:],
                    pred_x[batch_idx].feats,
                    batch_idx=batch_idx,
                )
                self.FG_pred.load_planes2gs(
                    features,
                    xyz,
                    sh_degree=self.render_sh_degree,
                    scales_are_ndc=self.render_scales_are_ndc,
                )
                before_count, keep_count = self.FG_pred.filter_invalid_gaussians_()
                if keep_count == 0:
                    if is_main_process():
                        print(
                            f"skip snapshot batch={batch_idx}: all "
                            f"{before_count} Gaussians are invalid"
                        )
                    continue
                if is_main_process() and keep_count != before_count:
                    print(
                        f"snapshot batch={batch_idx}: filtered "
                        f"{before_count - keep_count}/{before_count} invalid Gaussians"
                    )
                try:
                    self.FG_pred.save_ply(
                        os.path.join(folder, f"voxel_gaussian_batch_{batch_idx}.ply")
                    )
                except (RuntimeError, torch._C._LinAlgError) as error:
                    # A diagnostic PLY must never terminate a long training
                    # run. Render previews and checkpoints are independent.
                    if is_main_process():
                        print(
                            f"skip snapshot PLY batch={batch_idx}: {type(error).__name__}: {error}"
                        )
            self._clear_fg_model(self.FG_pred, device=pred_x.feats.device)
        for model, was_training in zip(tracked, previous_modes):
            model.train(was_training)

    def run_snapshot(self):
        self.snapshot()
        if dist.get_world_size() > 1:
            dist.barrier()

    def maybe_run_validation(self):
        """Run fixed holdout validation every ``validation_interval`` steps.

        Rank 0 performs the actual no-grad forward/render pass.  The remaining
        ranks wait at barriers so DDP training resumes from a clean, synchronized
        step boundary.  Validation temporarily uses the plain modules in
        ``self.models`` instead of DDP wrappers, because one-rank-only DDP
        forwards can otherwise wait for collectives that other ranks never join.
        """
        explicit_step = self.step in self.validation_steps
        periodic_step = (
            self.validation_interval > 0
            and self.step > 0
            and self.step % self.validation_interval == 0
        )
        if not (explicit_step or periodic_step):
            return
        has_val = (
            getattr(self, "validation_dataloader", None) is not None
            or getattr(self, "training_validation_dataloader", None) is not None
        )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        if self.is_master and has_val:
            train_loader = getattr(self, "training_validation_dataloader", None)
            if train_loader is not None:
                self._run_validation(
                    val_loader=train_loader,
                    suite_name="training_fixed",
                )
            benchmark_loader = getattr(self, "validation_dataloader", None)
            if benchmark_loader is not None:
                self._run_validation(
                    val_loader=benchmark_loader,
                    suite_name="benchmark_fixed",
                )
        elif self.is_master:
            print(
                "[validation] skipped: validation_count=0 or no validation dataloader",
                flush=True,
            )
        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    @staticmethod
    def _validation_single_string(value, name):
        while isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        if not isinstance(value, str):
            raise RuntimeError(f"Expected one string for {name}, got {value!r}")
        return value

    @staticmethod
    def _validation_frame_names(value, name):
        if (
            isinstance(value, (list, tuple))
            and len(value) == 1
            and isinstance(value[0], (list, tuple))
        ):
            value = value[0]
        if not isinstance(value, (list, tuple)) or not all(isinstance(item, str) for item in value):
            raise RuntimeError(f"Expected frame-name list for {name}, got {value!r}")
        return list(value)

    def _formal_validation_mask(self, mask, height, width):
        """Apply the formal benchmark's erosion-then-border-intersection policy."""
        mask = mask.bool()
        radius = int(self.validation_mask_erosion_pixels)
        if radius > 0:
            mask = (
                -F.max_pool2d(
                    -mask[None].float(),
                    kernel_size=2 * radius + 1,
                    stride=1,
                    padding=radius,
                )[0]
                > 0.5
            )
        border = int(self.validation_border_crop_pixels)
        if 2 * border >= height or 2 * border >= width:
            raise RuntimeError(f"validation border crop {border} is invalid for {height}x{width}")
        row_slice = slice(border, height - border if border else height)
        col_slice = slice(border, width - border if border else width)
        border_mask = torch.zeros_like(mask)
        border_mask[:, row_slice, col_slice] = True
        return mask & border_mask, row_slice, col_slice

    def _render_formal_validation_split(
        self,
        *,
        scene_id,
        split,
        images,
        image_intrinsics,
        c2ws,
        frame_names,
        yaw_degrees,
        is_base,
        evaluation_masks,
    ):
        """Render one source/target split and return per-frame formal metrics."""
        view_count = int(images.shape[1])
        intrinsics = self.camera_utils.view_intrinsics_as_tensor(
            image_intrinsics, 1, view_count, device=images.device
        )[0]
        poses = self.camera_utils.view_poses_as_tensor(c2ws, 1, view_count, device=images.device)[0]
        records, predictions, references = [], [], []
        for view_idx in range(view_count):
            intrinsic = intrinsics[view_idx]
            pose = poses[view_idx].detach().cpu().numpy()
            viewpoint = GaussianRender.construct_viewpoint(
                float((intrinsic[0] / self.image_w).detach().cpu()),
                float((intrinsic[1] / self.image_h).detach().cpu()),
                R_c2w=pose[:3, :3],
                T_c2w=pose[:3, 3],
                image_width=self.image_w,
                image_height=self.image_h,
            )
            colors = self._render_precomputed_colors(
                self.FG_pred, viewpoint, batch_idx=0, view_idx=view_idx
            )
            render_result = GaussianRender.render(viewpoint, self.FG_pred, colors_precomp=colors)
            prediction = render_result["render"].float()
            reference = images[0, view_idx].float()
            if prediction.shape != reference.shape:
                raise RuntimeError(
                    f"Formal validation render/GT mismatch: "
                    f"{tuple(prediction.shape)} != {tuple(reference.shape)}"
                )
            if not bool(torch.isfinite(prediction).all()):
                raise RuntimeError(
                    f"Non-finite formal validation render for "
                    f"{scene_id}/{split}/{frame_names[view_idx]}"
                )
            height, width = prediction.shape[-2:]
            metric_mask, rows, cols = self._formal_validation_mask(
                evaluation_masks[0, view_idx], height, width
            )
            valid_pixels = int(metric_mask.sum().detach().cpu())
            if valid_pixels <= 0:
                raise RuntimeError(
                    f"Empty formal validation mask for {scene_id}/{split}/{frame_names[view_idx]}"
                )
            cropped_mask = metric_mask[:, rows, cols].to(prediction.dtype)
            cropped_prediction = prediction[:, rows, cols]
            cropped_reference = reference[:, rows, cols]
            mse = ((cropped_prediction - cropped_reference).square() * cropped_mask).sum() / (
                cropped_mask.sum() * prediction.shape[0]
            ).clamp_min(1.0)
            compared_prediction = cropped_prediction * cropped_mask
            compared_reference = cropped_reference * cropped_mask
            yaw = float(yaw_degrees[view_idx].detach().cpu())
            memberships = ["all"]
            memberships.extend(
                f"yaw_{threshold}" for threshold in (15, 30, 45) if abs(yaw) <= float(threshold)
            )
            base = bool(is_base[view_idx].detach().cpu())
            if split == "source" and base:
                memberships.append("base")
            records.append(
                {
                    "scene_id": scene_id,
                    "split": split,
                    "frame_name": frame_names[view_idx],
                    "is_base": base,
                    "groups": memberships,
                    "evaluation_mask_pixels": valid_pixels,
                    "evaluation_mask_coverage": float(metric_mask.float().mean().cpu()),
                    "psnr": float((-10.0 * torch.log10(mse.clamp_min(1e-12))).cpu()),
                    "ssim": float(ssim(compared_prediction[None], compared_reference[None]).cpu()),
                    "lpips": float(
                        lpips(compared_prediction[None], compared_reference[None]).cpu()
                    ),
                }
            )
            predictions.append(prediction.detach())
            references.append(reference.detach())
        return records, predictions, references

    def _evaluate_formal_validation_scene(self, data):
        """Decode one scene once, then evaluate both formal source and target sets."""
        images = data["x_ref_image"]
        x_intrinsic = self._resolve_current_plane_intrinsic(
            data["x_intrinsic"],
            data.get("x_image_intrinsic"),
            images,
            data["x_ref_view_idx"],
            data.get("x_image_size"),
        )
        sparse_input = self._build_sparse_input(
            pcd=data["pcd"],
            frustum_mask=data["frustum_mask"],
            pcd_conf=data["pcd_conf"],
            x_ref_image=images,
            x_intrinsic=x_intrinsic,
            x_c2w=data["x_c2w"],
            x_ref_view_idx=data["x_ref_view_idx"],
            x_image_intrinsic=data.get("x_image_intrinsic"),
            x_image_size=data.get("x_image_size"),
            x_multiview_feature=data.get("x_multiview_feature"),
        )
        z, _, _ = self.models["encoder"](sparse_input, sample_posterior=False, return_raw=True)
        decoded = self._decode_latent(z, x_ref_image=images, x_ref_view_idx=data["x_ref_view_idx"])
        pred_x = decoded[0] if isinstance(decoded, (tuple, list)) else decoded
        frustum_intrinsic = self.camera_utils.intrinsics_as_tensor(
            x_intrinsic, 1, device=pred_x.feats.device
        )[0]
        self.FG_pred.set_scene_plane_geometry(frustum_intrinsic)
        features, xyz = self._compose_predicted_gaussians(
            pred_x[0].coords[:, 1:], pred_x[0].feats, batch_idx=0
        )
        self.FG_pred.load_planes2gs(
            features,
            xyz,
            sh_degree=self.render_sh_degree,
            scales_are_ndc=self.render_scales_are_ndc,
        )
        _, valid_count = self.FG_pred.filter_invalid_gaussians_()
        if valid_count <= 0:
            raise RuntimeError("Formal validation scene has no valid Gaussians")
        validation_ply_path = getattr(self, "_validation_ply_path", None)
        if validation_ply_path and is_main_process():
            os.makedirs(os.path.dirname(validation_ply_path), exist_ok=True)
            self.FG_pred.save_ply(validation_ply_path)
        scene_id = self._validation_single_string(data["x_scene_id"], "x_scene_id")
        source_names = self._validation_frame_names(
            data["x_source_frame_names"], "x_source_frame_names"
        )
        target_names = self._validation_frame_names(
            data["x_target_frame_names"], "x_target_frame_names"
        )
        source_records, source_pred, source_ref = self._render_formal_validation_split(
            scene_id=scene_id,
            split="source",
            images=data["x_ref_image"],
            image_intrinsics=data["x_image_intrinsic"],
            c2ws=data["x_c2w"],
            frame_names=source_names,
            yaw_degrees=data["x_source_yaw_degrees"][0],
            is_base=data["x_source_is_base"][0],
            evaluation_masks=data["x_source_evaluation_mask"],
        )
        target_records, target_pred, target_ref = self._render_formal_validation_split(
            scene_id=scene_id,
            split="target",
            images=data["x_target_ref_image"],
            image_intrinsics=data["x_target_image_intrinsic"],
            c2ws=data["x_target_c2w"],
            frame_names=target_names,
            yaw_degrees=data["x_target_yaw_degrees"][0],
            is_base=torch.zeros_like(data["x_target_yaw_degrees"][0], dtype=torch.bool),
            evaluation_masks=data["x_target_evaluation_mask"],
        )
        return source_records + target_records, source_pred + target_pred, source_ref + target_ref

    @staticmethod
    def _aggregate_formal_validation(records):
        """Mask-area-weight frames per scene, then equally weight scenes."""
        metric_names = ("psnr", "ssim", "lpips")

        def aggregate(selected):
            mask_pixels = sum(int(row["evaluation_mask_pixels"]) for row in selected)
            result = {
                "frame_count": len(selected),
                "mask_pixels": mask_pixels,
            }
            if not selected or mask_pixels <= 0:
                result.update({metric: None for metric in metric_names})
                return result
            weighted_mse = (
                sum(
                    int(row["evaluation_mask_pixels"]) * 10.0 ** (-float(row["psnr"]) / 10.0)
                    for row in selected
                )
                / mask_pixels
            )
            result["psnr"] = -10.0 * math.log10(max(weighted_mse, 1e-12))
            for metric in ("ssim", "lpips"):
                result[metric] = (
                    sum(int(row["evaluation_mask_pixels"]) * float(row[metric]) for row in selected)
                    / mask_pixels
                )
            return result

        by_scene = {}
        for record in records:
            by_scene.setdefault(record["scene_id"], []).append(record)
        per_scene = {}
        for scene_id, scene_records in by_scene.items():
            source = [row for row in scene_records if row["split"] == "source"]
            target = [row for row in scene_records if row["split"] == "target"]
            base = [row for row in source if row["is_base"]]
            groups = {}
            for group in ("base", "yaw_15", "yaw_30", "yaw_45", "all"):
                selected = [row for row in source if group in row["groups"]]
                groups[f"source/{group}"] = selected
            for group in ("yaw_15", "yaw_30", "yaw_45", "all"):
                selected = [row for row in target if group in row["groups"]]
                groups[f"target_only/{group}"] = selected
                groups[f"target_with_base/{group}"] = base + selected
            per_scene[scene_id] = {name: aggregate(selected) for name, selected in groups.items()}
        metrics = {}
        group_names = sorted(next(iter(per_scene.values()))) if per_scene else ()
        for group in group_names:
            for metric in metric_names:
                values = [
                    scene[group][metric]
                    for scene in per_scene.values()
                    if scene[group][metric] is not None
                ]
                if values:
                    metrics[f"{group}/{metric}"] = sum(values) / len(values)
            valid_scenes = [
                scene[group] for scene in per_scene.values() if scene[group]["frame_count"] > 0
            ]
            metrics[f"{group}/valid_scenes"] = float(len(valid_scenes))
            metrics[f"{group}/frames"] = float(sum(scene["frame_count"] for scene in valid_scenes))
        metrics["meta/scenes"] = float(len(per_scene))
        metrics["meta/frames"] = float(len(records))
        return metrics, per_scene

    def _run_validation(self, val_loader=None, suite_name="validation"):
        """Evaluate fixed validation scenes and log JSONL/TensorBoard metrics."""
        if val_loader is None and hasattr(self, "refresh_validation_subset"):
            self.refresh_validation_subset(self.step)
        if val_loader is None:
            val_loader = getattr(self, "validation_dataloader", None)
        if val_loader is None:
            return
        max_batches = self.validation_max_batches
        if max_batches <= 0:
            max_batches = len(val_loader)
        max_batches = min(max_batches, len(val_loader))
        if max_batches <= 0:
            return

        print(
            f"[validation:{suite_name}] step={self.step} scenes={max_batches} start",
            flush=True,
        )
        start_time = time.time()
        was_training = {name: model.training for name, model in self.models.items()}
        old_training_models = self.training_models
        old_preview_interval = self.render_preview_interval
        old_preview_filename = self.render_preview_filename
        old_validation_deterministic = getattr(self, "_validation_deterministic", False)
        old_validation_collect_masked_metrics = getattr(
            self,
            "_validation_collect_masked_metrics",
            False,
        )
        old_step = self.step

        self.training_models = self.models
        self._validation_deterministic = self.validation_deterministic
        self._validation_collect_masked_metrics = self.validation_collect_masked_metrics
        for model in self.models.values():
            model.eval()

        metric_sums = {}
        metric_counts = {}
        formal_records = []
        formal_validation = suite_name == "benchmark_fixed"
        evaluated = 0
        # ``_save_render_preview`` treats relative filenames as relative to
        # ``output_dir``.  Resolve validation roots here so an output_dir such
        # as ``experiment_name`` is not prepended for a second time.
        preview_root = os.path.abspath(
            os.path.join(
                self.output_dir,
                f"validation_previews_{suite_name}",
                f"step_{self.step:07d}",
            )
        )
        ply_root = os.path.abspath(
            os.path.join(
                self.output_dir,
                f"validation_gaussians_{suite_name}",
                f"step_{self.step:07d}",
            )
        )
        try:
            with torch.no_grad():
                for val_idx, data in enumerate(val_loader):
                    if val_idx >= max_batches:
                        break
                    data = recursive_to_device(data, self.device)
                    if isinstance(data, list):
                        data = data[0]

                    if self.validation_save_previews and val_idx < self.validation_preview_count:
                        os.makedirs(preview_root, exist_ok=True)
                        self.render_preview_interval = 1
                        self.render_preview_filename = os.path.join(
                            preview_root,
                            f"val_{val_idx:02d}.png",
                        )
                    else:
                        self.render_preview_interval = 0

                    if self.validation_save_gaussians:
                        os.makedirs(ply_root, exist_ok=True)
                        self._validation_ply_path = os.path.join(ply_root, f"val_{val_idx:02d}.ply")
                    else:
                        self._validation_ply_path = None
                    if formal_validation:
                        records, predictions, references = self._evaluate_formal_validation_scene(
                            data
                        )
                        formal_records.extend(records)
                        if self.render_preview_interval > 0 and predictions:
                            grid = vutils.make_grid(
                                torch.stack([*predictions, *references]),
                                nrow=len(predictions),
                                normalize=True,
                            )
                            self._save_render_preview(grid)
                        loss, status = {}, {}
                        self._clear_fg_model(self.FG_pred, device=self.device)
                        if self._cnn_feature_map_cache is not None:
                            self._cnn_feature_map_cache.clear()
                        self._cnn_feature_map_cache = None
                    else:
                        loss, status = self.training_losses(**data)
                    self._validation_ply_path = None
                    if (
                        self.validation_video_enabled
                        and (
                            self.step in self.validation_video_steps
                            or (
                                self.validation_video_interval > 0
                                and self.step % self.validation_video_interval == 0
                            )
                        )
                        and (
                            self.validation_video_count <= 0
                            or val_idx < self.validation_video_count
                        )
                    ):
                        self._render_validation_video(data, val_idx)
                    evaluated += 1
                    for prefix, values in (("loss", loss), ("status", status)):
                        for key, value in values.items():
                            if torch.is_tensor(value):
                                if value.numel() != 1:
                                    continue
                                value = float(value.detach().cpu().item())
                            elif isinstance(value, (int, float)):
                                value = float(value)
                            else:
                                continue
                            if not torch.isfinite(torch.tensor(value)):
                                continue
                            metric_key = f"{prefix}/{key}"
                            metric_sums[metric_key] = metric_sums.get(metric_key, 0.0) + value
                            metric_counts[metric_key] = metric_counts.get(metric_key, 0) + 1
        finally:
            self.step = old_step
            self.render_preview_interval = old_preview_interval
            self.render_preview_filename = old_preview_filename
            self._validation_deterministic = old_validation_deterministic
            self._validation_collect_masked_metrics = old_validation_collect_masked_metrics
            self.training_models = old_training_models
            for name, model in self.models.items():
                model.train(was_training.get(name, True))
            self._validation_ply_path = None
            self._clear_fg_model(self.FG_pred, device=self.device)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if formal_validation:
            metrics, per_scene = self._aggregate_formal_validation(formal_records)
            per_frame_path = os.path.join(
                self.output_dir,
                f"val_per_frame_{suite_name}_step_{int(self.step):07d}.jsonl",
            )
            with open(per_frame_path, "w", encoding="utf-8") as fp:
                for frame_record in sorted(
                    formal_records,
                    key=lambda row: (row["scene_id"], row["split"], row["frame_name"]),
                ):
                    fp.write(json.dumps(frame_record, sort_keys=True) + "\n")
            per_scene_path = os.path.join(
                self.output_dir,
                f"val_per_scene_{suite_name}_step_{int(self.step):07d}.json",
            )
            with open(per_scene_path, "w", encoding="utf-8") as fp:
                json.dump(per_scene, fp, indent=2, sort_keys=True)
        else:
            metrics = {
                key: metric_sums[key] / max(metric_counts[key], 1) for key in sorted(metric_sums)
            }
            metrics["meta/scenes"] = float(evaluated)
        metrics["meta/seconds"] = float(time.time() - start_time)
        for key, value in metrics.items():
            self.writer.add_scalar(f"validation/{suite_name}/{key}", value, self.step)
        self.writer.flush()
        record = {"step": int(self.step), "metrics": metrics}
        if formal_validation:
            record["protocol"] = {
                "aggregation": (
                    "mask-area-weighted frames within scene (PSNR via weighted MSE), "
                    "then equal scene mean"
                ),
                "mask": (
                    "disk render_mask eroded inward, intersected with an equal "
                    "crop on all four image borders"
                ),
                "mask_erosion_pixels": int(self.validation_mask_erosion_pixels),
                "border_crop_pixels": int(self.validation_border_crop_pixels),
            }
        with open(os.path.join(self.output_dir, f"val_metrics_{suite_name}.jsonl"), "a") as fp:
            fp.write(json.dumps(record, sort_keys=True) + "\n")
        important = (
            {
                "source/all/psnr",
                "source/all/ssim",
                "source/all/lpips",
                "target_only/all/psnr",
                "target_only/all/ssim",
                "target_only/all/lpips",
                "target_with_base/all/psnr",
                "target_with_base/all/ssim",
                "target_with_base/all/lpips",
                "meta/scenes",
                "meta/frames",
                "meta/seconds",
            }
            if formal_validation
            else {
                "loss/loss",
                "loss/rgb",
                "loss/lpips",
                "loss/ssim",
                "loss/high_freq",
                "meta/scenes",
                "meta/seconds",
            }
        )
        compact = ", ".join(
            f"{key}={metrics[key]:.4g}" for key in sorted(important & metrics.keys())
        )
        print(f"[validation:{suite_name}] step={self.step} {compact}", flush=True)

    @staticmethod
    def _interpolate_validation_cameras(c2ws, intrinsics, frame_count):
        """Piecewise SE(3) interpolation through the selected camera window.

        ``c2ws`` are already cropped by the active validation view policy.  The
        interpolation therefore never expands the voxel-building window; it
        only supplies novel render cameras between the same ordered poses.
        """
        from scipy.spatial.transform import Rotation, Slerp

        count = int(c2ws.shape[0])
        if count <= 0:
            raise RuntimeError("cannot interpolate an empty camera sequence")
        frame_count = max(int(frame_count), 1)
        if count == 1:
            return c2ws.repeat(frame_count, 1, 1), intrinsics.repeat(frame_count, 1)
        positions = np.linspace(0.0, float(count - 1), frame_count)
        source_times = np.arange(count, dtype=np.float64)
        source_rotations = Rotation.from_matrix(c2ws[:, :3, :3].detach().cpu().numpy())
        rotations = Slerp(source_times, source_rotations)(positions).as_matrix()
        lower = np.floor(positions).astype(np.int64)
        upper = np.minimum(lower + 1, count - 1)
        alpha = (positions - lower).astype(np.float32)
        translations = (1.0 - alpha[:, None]) * c2ws[lower, :3, 3].detach().cpu().numpy() + alpha[
            :, None
        ] * c2ws[upper, :3, 3].detach().cpu().numpy()
        interp_intrinsics = (1.0 - alpha[:, None]) * intrinsics[
            lower
        ].detach().cpu().numpy() + alpha[:, None] * intrinsics[upper].detach().cpu().numpy()
        result = torch.eye(4, dtype=c2ws.dtype).repeat(frame_count, 1, 1)
        result[:, :3, :3] = torch.from_numpy(rotations).to(dtype=c2ws.dtype)
        result[:, :3, 3] = torch.from_numpy(translations).to(dtype=c2ws.dtype)
        return result.to(c2ws.device), torch.from_numpy(interp_intrinsics).to(
            device=intrinsics.device, dtype=intrinsics.dtype
        )

    def _render_validation_video(self, data, val_idx):
        """Render a 120-frame novel-view video from a fixed validation scene.

        All Dataset context views build the sparse input. Only the renderer
        receives interpolated cameras.
        """
        video_root = os.path.join(self.output_dir, "validation_videos", f"step_{self.step:07d}")
        os.makedirs(video_root, exist_ok=True)
        video_path = os.path.join(video_root, f"val_{val_idx:02d}.mp4")
        metadata_path = os.path.join(video_root, f"val_{val_idx:02d}.json")
        if self.reuse_cnn_feature_maps:
            self._cnn_feature_map_cache = {}
        try:
            x_image_paths = data.get("x_image_paths")
            # Preserve the dataset/benchmark order for the camera path.  The
            # feature pipeline may reorder the same views around its frustum
            # reference camera, but that order can jump along a trajectory and
            # must not define a validation fly-through.
            video_source_c2w = data["x_c2w"]
            video_source_image_intrinsic = data.get("x_image_intrinsic")
            video_source_paths = x_image_paths
            video_source_view_count = int(data["x_ref_image"].shape[1])
            pcd = data["pcd"]
            frustum_mask = data["frustum_mask"]
            pcd_conf = data["pcd_conf"]
            x_ref_image = data["x_ref_image"]
            x_c2w = data["x_c2w"]
            x_ref_view_idx = data["x_ref_view_idx"]
            x_image_intrinsic = data.get("x_image_intrinsic")
            x_image_size = data.get("x_image_size")
            x_intrinsic = self._resolve_current_plane_intrinsic(
                data["x_intrinsic"],
                x_image_intrinsic,
                x_ref_image,
                x_ref_view_idx,
                x_image_size,
            )
            sparse_build = self._build_sparse_input(
                pcd=pcd,
                frustum_mask=frustum_mask,
                pcd_conf=pcd_conf,
                x_ref_image=x_ref_image,
                x_intrinsic=x_intrinsic,
                x_c2w=x_c2w,
                x_ref_view_idx=x_ref_view_idx,
                x_image_intrinsic=x_image_intrinsic,
                x_image_size=x_image_size,
                x_multiview_feature=data.get("x_multiview_feature"),
            )
            sparse_input = sparse_build
            z, _, _ = self.models["encoder"](sparse_input, sample_posterior=False, return_raw=True)
            decoded = self._decode_latent(z, x_ref_image=x_ref_image, x_ref_view_idx=x_ref_view_idx)
            pred_x = decoded[0] if isinstance(decoded, (tuple, list)) else decoded
            if pred_x.shape[0] != 1:
                raise RuntimeError("validation video currently requires batch_size=1")

            frustum_intrinsic = self.camera_utils.intrinsics_as_tensor(
                x_intrinsic, 1, device=pred_x.feats.device
            )[0]
            image_intrinsics = self.camera_utils.resolve_image_intrinsics(
                data["x_intrinsic"],
                1,
                video_source_view_count,
                device=pred_x.feats.device,
                image_intrinsic=video_source_image_intrinsic,
            )[0]
            image_c2ws = self.camera_utils.view_poses_as_tensor(
                video_source_c2w,
                1,
                video_source_view_count,
                device=pred_x.feats.device,
            )[0]
            video_frame_count = self.validation_video_num_frames
            if self.validation_video_frames_per_pair > 0:
                video_frame_count = (
                    max(int(image_c2ws.shape[0]) - 1, 0) * self.validation_video_frames_per_pair + 1
                )
            video_c2ws, video_intrinsics = self._interpolate_validation_cameras(
                image_c2ws, image_intrinsics, video_frame_count
            )
            self.FG_pred.set_scene_plane_geometry(frustum_intrinsic)
            features, xyz = self._compose_predicted_gaussians(
                pred_x[0].coords[:, 1:],
                pred_x[0].feats,
                batch_idx=0,
            )
            self.FG_pred.load_planes2gs(
                features,
                xyz,
                sh_degree=self.render_sh_degree,
                scales_are_ndc=self.render_scales_are_ndc,
            )
            before_count, keep_count = self.FG_pred.filter_invalid_gaussians_()
            if keep_count == 0:
                raise RuntimeError(f"validation video has no valid Gaussians ({before_count})")

            command = [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pixel_format",
                "rgb24",
                "-video_size",
                f"{self.image_w}x{self.image_h}",
                "-framerate",
                str(self.validation_video_fps),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-preset",
                self.validation_video_preset,
                "-crf",
                str(self.validation_video_crf),
                "-pix_fmt",
                "yuv420p",
                video_path,
            ]
            encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
            frustum_w2c = torch.eye(4, device=pred_x.feats.device, dtype=image_c2ws.dtype)
            try:
                for frame_idx, (c2w, intrinsic) in enumerate(zip(video_c2ws, video_intrinsics)):
                    c2f = frustum_w2c @ c2w
                    c2f_np = c2f.detach().cpu().numpy()
                    vp = GaussianRender.construct_viewpoint(
                        float((intrinsic[0] / self.image_w).detach().cpu()),
                        float((intrinsic[1] / self.image_h).detach().cpu()),
                        R_c2w=c2f_np[:3, :3],
                        T_c2w=c2f_np[:3, 3],
                        image_width=self.image_w,
                        image_height=self.image_h,
                    )
                    colors = self.loss_engine._render_precomputed_colors(
                        self.FG_pred,
                        vp,
                        batch_idx=0,
                        view_idx=min(frame_idx, image_c2ws.shape[0] - 1),
                    )
                    rendered = GaussianRender.render(
                        vp,
                        self.FG_pred,
                        colors_precomp=colors,
                    )["render"]
                    rgb = rendered.detach().clamp(0, 1).mul(255).byte()
                    frame = rgb.permute(1, 2, 0).contiguous().cpu().numpy()
                    encoder.stdin.write(frame.tobytes())
            finally:
                encoder.stdin.close()
                return_code = encoder.wait()
            if return_code != 0:
                raise RuntimeError(f"ffmpeg failed with exit code {return_code}")
            metadata = {
                "step": int(self.step),
                "fps": self.validation_video_fps,
                "num_frames": int(video_frame_count),
                "frames_per_adjacent_pair": self.validation_video_frames_per_pair,
                "encoder": {
                    "codec": "libx264",
                    "crf": self.validation_video_crf,
                    "preset": self.validation_video_preset,
                    "pixel_format": "yuv420p",
                },
                "selected_pose_count": int(image_c2ws.shape[0]),
                "context_view_indices": list(range(int(x_ref_image.shape[1]))),
                "render_path_source_images": (
                    video_source_paths[0]
                    if isinstance(video_source_paths, (list, tuple))
                    else video_source_paths
                ),
            }
            with open(metadata_path, "w") as fp:
                json.dump(metadata, fp, indent=2)
            print(
                f"[validation-video] step={self.step} scene={val_idx} "
                f"gaussians={keep_count} frames={video_frame_count} path={video_path}",
                flush=True,
            )
        finally:
            if self._cnn_feature_map_cache is not None:
                self._cnn_feature_map_cache.clear()
            self._cnn_feature_map_cache = None
            self._clear_fg_model(self.FG_pred, device=self.device)


class FrustumDepth2VoxelTrainerv2(BasicTrainer):
    """Online RGB-D to sparse-voxel Gaussian trainer.

    Dataset-selected context views are converted into sparse voxels and all
    Dataset-selected target views supervise Gaussian rendering.

    Args:
        models (dict[str, nn.Module]): Models to train.
        dataset (torch.utils.data.Dataset): Dataset.
        output_dir (str): Output directory.
        load_dir (str): Load directory.
        step (int): Step to load.
        batch_size (int): Batch size.
        batch_size_per_gpu (int): Batch size per GPU. If specified, batch_size will be ignored.
        batch_split (int): Split batch with gradient accumulation.
        max_steps (int): Max steps.
        optimizer (dict): Optimizer config.
        lr_scheduler (dict): Learning rate scheduler config.
        elastic (dict): Elastic memory management config.
        grad_clip (float or dict): Gradient clip config.
        ema_rate (float or list): Exponential moving average rates.
            - None: No FP16.
            - 'inflat_all': Hold a inflated fp32 master param for all params.
            - 'amp': Automatic mixed precision.
        fp16_scale_growth (float): Scale growth for FP16 gradient backpropagation.
        finetune_ckpt (dict): Finetune checkpoint.
        log_param_stats (bool): Log parameter stats.
        i_print (int): Print interval.
        i_log (int): Log interval.
        i_sample (int): Sample interval.
        i_save (int): Save interval.
        i_ddpcheck (int): DDP check interval.

        lambda_subdiv (float): Subdivision loss weight.
        lambda_kl (float): KL loss weight.
    """

    def _init_rendering_and_losses(
        self,
        *args,
        lambda_subdiv: float = 0.1,
        lambda_kl: float = 1e-6,
        lambda_rgb: float = 20,
        lambda_lpips: float = 1.0,
        lambda_ssim: float = 1.0,
        sample_posterior_training: bool = True,
        lambda_high_freq: float = 0.0,
        high_freq_edge_boost: float = 4.0,
        high_freq_edge_threshold: float = 0.05,
        render_depth_weight: bool = False,
        render_depth_weight_power: float = 1.0,
        render_depth_weight_min: float = 0.5,
        render_depth_weight_max: float = 2.0,
        render_inverse_depth_eps: float = 1e-8,
        inverse_depth_loss_start_weight: float = 0.0,
        inverse_depth_loss_end_weight: float = 0.0,
        inverse_depth_loss_decay_steps: int = 100000,
        render_scales_are_ndc: bool = True,
        **kwargs,
    ):
        """初始化渲染、Gaussian 几何参数和 loss 权重等训练期公共状态。"""
        super().__init__(*args, **kwargs)
        self.lambda_subdiv = lambda_subdiv
        self.lambda_rgb = lambda_rgb
        self.lambda_lpips = lambda_lpips
        self.lambda_ssim = lambda_ssim
        # Stochastic latent training samples from q(z|x).  A deterministic autoencoder
        # ablation can opt out explicitly, which is especially useful for a
        # one-scene capacity test where latent noise would confound overfitting.
        self.sample_posterior_training = bool(sample_posterior_training)
        # Keep the Gaussian covariance interpretation explicit.  Recent
        # models predict NDC-space scales that are unprojected through the
        # plane intrinsic; legacy checkpoints were optimized by passing the
        # composed scale/rotation directly to the rasterizer.  A config switch
        # is required for controlled compatibility A/B tests instead of
        # silently hard-coding one interpretation at every render call.
        self.render_scales_are_ndc = bool(render_scales_are_ndc)
        self.lambda_high_freq = float(lambda_high_freq)
        self.high_freq_edge_boost = float(high_freq_edge_boost)
        self.high_freq_edge_threshold = float(high_freq_edge_threshold)
        if self.lambda_high_freq < 0:
            raise ValueError("lambda_high_freq must be >= 0")
        if self.high_freq_edge_boost < 0:
            raise ValueError("high_freq_edge_boost must be >= 0")
        if self.high_freq_edge_threshold <= 0:
            raise ValueError("high_freq_edge_threshold must be > 0")
        self.render_depth_weight = bool(render_depth_weight)
        self.render_depth_weight_power = float(render_depth_weight_power)
        self.render_depth_weight_min = float(render_depth_weight_min)
        self.render_depth_weight_max = float(render_depth_weight_max)
        self.render_inverse_depth_eps = float(render_inverse_depth_eps)
        self.inverse_depth_loss_start_weight = float(inverse_depth_loss_start_weight)
        self.inverse_depth_loss_end_weight = float(inverse_depth_loss_end_weight)
        self.inverse_depth_loss_decay_steps = int(inverse_depth_loss_decay_steps)
        if (
            min(
                self.inverse_depth_loss_start_weight,
                self.inverse_depth_loss_end_weight,
            )
            < 0
        ):
            raise ValueError("inverse-depth loss weights must be >= 0")
        if self.inverse_depth_loss_decay_steps <= 0:
            raise ValueError("inverse_depth_loss_decay_steps must be > 0")
        if self.render_depth_weight_power <= 0:
            raise ValueError("render_depth_weight_power must be > 0")
        if not (0 < self.render_depth_weight_min <= 1.0 <= self.render_depth_weight_max):
            raise ValueError("render depth weights must satisfy 0 < min <= 1 <= max")
        if self.render_inverse_depth_eps < 0:
            raise ValueError("render_inverse_depth_eps must be >= 0")
        self.lambda_kl = lambda_kl
        self.first_level_scale = kwargs["first_level_scale"]
        self.num_plane = kwargs["num_plane"]
        self.first_level_num_plane = kwargs["first_level_num_plane"]
        self.far_scale = kwargs["far_scale"]
        self.delta_M = kwargs["delta_M"]
        self.plane_sampling_mode = str(
            kwargs.get("plane_sampling_mode", "hybrid_uniform_disparity")
        ).lower()
        if self.plane_sampling_mode not in {
            "hybrid_uniform_disparity",
            "pixel_footprint",
        }:
            raise ValueError(
                "plane_sampling_mode must be 'hybrid_uniform_disparity' or "
                f"'pixel_footprint', got {self.plane_sampling_mode!r}"
            )
        self.frustum_plane_resolution = str(kwargs.get("frustum_plane_resolution", "half")).lower()
        if self.frustum_plane_resolution not in {"quarter", "half", "full"}:
            raise ValueError(
                "frustum_plane_resolution must be 'quarter', 'half' or 'full', got "
                f"{self.frustum_plane_resolution!r}"
            )
        # Scene dimensions are unknown until the first dataset batch arrives.
        # Keep that state explicit instead of constructing geometry with fake
        # 1x1/2x2 dimensions.
        self.plane_w = None
        self.plane_h = None
        self.image_w = None
        self.image_h = None
        self._scene_spatial_size_ready = False
        self.render_cuda_sync = bool(kwargs.get("render_cuda_sync", False))
        self.render_min_loss_mask_pixels = int(kwargs.get("render_min_loss_mask_pixels", 64))
        self.render_min_projected_gaussians = int(kwargs.get("render_min_projected_gaussians", 0))
        if self.render_min_projected_gaussians < 0:
            raise ValueError("render_min_projected_gaussians must be non-negative")
        self.render_preview_save_png = bool(kwargs.get("render_preview_save_png", True))
        self.render_preview_interval = int(kwargs.get("render_preview_interval", 50))
        self.render_preview_flush = bool(kwargs.get("render_preview_flush", False))
        self.render_preview_save_dataset_tag = bool(
            kwargs.get("render_preview_save_dataset_tag", False)
        )
        self.render_preview_save_per_scene = bool(
            kwargs.get("render_preview_save_per_scene", False)
        )
        self.render_preview_per_scene_dir = str(
            kwargs.get("render_preview_per_scene_dir", "scene_outputs")
        )
        self.render_preview_filename = str(kwargs.get("render_preview_filename", "output.png"))
        # V1 keeps the legacy defaults unless its config explicitly overrides
        # them; V2 configs set the wider coverage/range explicitly.
        self.pixel_coverage = float(kwargs.get("pixel_coverage", 0.1))
        self.axial_scale_ratio = float(kwargs.get("axial_scale_ratio", 1.0))
        self.axial_scale_mode = str(kwargs.get("axial_scale_mode", "lateral_geomean"))
        self.axial_scale_first_interval_ratio = float(
            kwargs.get("axial_scale_first_interval_ratio", 0.2)
        )
        self.min_scale_resize = float(kwargs.get("min_scale_resize", 0.01))
        self.max_scale_resize = float(kwargs.get("max_scale_resize", 2.0))
        self.scale_factor_mode = str(kwargs.get("scale_factor_mode", "bounded_sigmoid"))
        self.position_offset_range = float(kwargs.get("position_offset_range", 1.0))
        self.opacity_mode = str(kwargs.get("opacity_mode", "layered_base_delta")).lower()
        self.scale_factor_stats_interval = int(kwargs.get("scale_factor_stats_interval", 0))
        self.scale_factor_stats_max_samples = int(
            kwargs.get("scale_factor_stats_max_samples", 200000)
        )

        # Initialize Frustum Gaussian
        # self.FG_gt = FGModel(K_frustum_x = 0,
        # K_frustum_y = 0,
        # plane_w = self.plane_w,
        # plane_h = self.plane_h,
        # num_plane = self.num_plane,
        # first_level_num_plane = self.first_level_num_plane,
        # first_level_scale = self.first_level_scale,
        # delta_M=self.delta_M,
        # far_scale = self.far_scale)

        self.FG_pred = FGModel(
            K_frustum_x=0,
            K_frustum_y=0,
            plane_w=self.plane_w,
            plane_h=self.plane_h,
            num_plane=self.num_plane,
            first_level_num_plane=self.first_level_num_plane,
            first_level_scale=self.first_level_scale,
            delta_M=self.delta_M,
            far_scale=self.far_scale,
            plane_sampling_mode=self.plane_sampling_mode,
            pixel_coverage=self.pixel_coverage,
            axial_scale_ratio=self.axial_scale_ratio,
            axial_scale_mode=self.axial_scale_mode,
            axial_scale_first_interval_ratio=self.axial_scale_first_interval_ratio,
            min_scale_resize=self.min_scale_resize,
            max_scale_resize=self.max_scale_resize,
            scale_factor_mode=self.scale_factor_mode,
            position_offset_range=self.position_offset_range,
            opacity_mode=self.opacity_mode,
        )

        # Initialize Composer
        self.composer = FG_Composer(self.FG_pred)
        self.camera_utils = CameraUtils(
            plane_w=self.plane_w,
            plane_h=self.plane_h,
            image_w=self.image_w,
            image_h=self.image_h,
        )

    def _render_precomputed_colors(self, fg_model, viewpoint_camera, *, batch_idx, view_idx):
        """Bypass SH evaluation for base-only colors; keep SH3 view-dependent."""
        if self.gaussian_representation == "base":
            return 0.5 + 0.28209479177387814 * fg_model._features_dc[:, 0, :]
        return None

    def run_snapshot(self):
        """框架入口：把 snapshot 的完整执行流程交给 Validator。"""
        return self.validator.run_snapshot()

    def prepare_dataloader(self, **kwargs):
        """构建训练 DataLoader，并按配置切出固定的 benchmark/training validation 子集。"""
        data_sampler_seed = int(kwargs.get("data_sampler_seed", 0))
        validation_count = int(kwargs.get("validation_count", 0))
        validation_seed = int(kwargs.get("validation_seed", 0))
        validation_resample_each_run = bool(kwargs.get("validation_resample_each_run", False))
        validation_paths = tuple(str(path) for path in kwargs.get("validation_paths", ()))
        self.validation_dataset = None
        self.validation_dataloader = None
        self.validation_indices = []
        self.validation_resample_each_run = validation_resample_each_run
        self.validation_count = validation_count
        self.validation_seed = validation_seed
        self.validation_forced_indices = []
        self.validation_num_workers = int(kwargs.get("validation_num_workers", 0))
        self.training_validation_dataloader = None
        training_validation_count = int(kwargs.get("training_validation_count", 0))
        training_validation_seed = int(kwargs.get("training_validation_seed", validation_seed))
        benchmark_manifests = getattr(self.dataset, "benchmark_manifests", ())
        if validation_count > 0 and benchmark_manifests:
            if validation_count > len(benchmark_manifests):
                raise RuntimeError(
                    f"validation_count={validation_count} exceeds benchmark size "
                    f"{len(benchmark_manifests)}"
                )
            rng = np.random.default_rng(validation_seed)
            validation_indices = sorted(
                int(index)
                for index in rng.choice(
                    len(benchmark_manifests), size=validation_count, replace=False
                ).tolist()
            )
            self.validation_indices = validation_indices
            self.validation_dataset = _BenchmarkSubset(self.dataset, validation_indices)
            if self.is_master:
                os.makedirs(self.output_dir, exist_ok=True)
                with open(os.path.join(self.output_dir, "validation_indices.json"), "w") as fp:
                    json.dump(
                        {
                            "source": str(self.dataset.resplat_eval_views_root),
                            "seed": validation_seed,
                            "count": validation_count,
                            "indices": validation_indices,
                            "manifests": [
                                str(benchmark_manifests[index]) for index in validation_indices
                            ],
                        },
                        fp,
                        indent=2,
                    )
                print(
                    f"[validation-benchmark] fixed={validation_count} "
                    f"available={len(benchmark_manifests)} seed={validation_seed}",
                    flush=True,
                )
        elif validation_count > 0:
            dataset_len = len(self.dataset)
            validation_count = min(validation_count, max(dataset_len - 1, 0))
            if validation_count > 0:
                rng = np.random.default_rng(validation_seed)
                forced_indices = []
                if validation_paths:
                    if not hasattr(self.dataset, "instances"):
                        raise RuntimeError(
                            "validation_paths requires dataset.instances with per-scene paths"
                        )
                    requested = {
                        os.path.realpath(os.path.normpath(path)): path for path in validation_paths
                    }
                    for index, instance in enumerate(self.dataset.instances):
                        scene_path = os.path.realpath(os.path.normpath(str(instance["path"])))
                        if scene_path in requested:
                            forced_indices.append(index)
                    found = {
                        os.path.realpath(
                            os.path.normpath(str(self.dataset.instances[index]["path"]))
                        )
                        for index in forced_indices
                    }
                    missing = [
                        original
                        for resolved, original in requested.items()
                        if resolved not in found
                    ]
                    if missing:
                        raise RuntimeError(f"validation_paths not found in dataset: {missing}")
                    if len(forced_indices) > validation_count:
                        raise RuntimeError(
                            "validation_count must be at least the number of validation_paths"
                        )
                candidates = np.asarray(
                    [index for index in range(dataset_len) if index not in set(forced_indices)],
                    dtype=np.int64,
                )
                random_count = validation_count - len(forced_indices)
                random_indices = (
                    rng.choice(candidates, size=random_count, replace=False).tolist()
                    if random_count > 0
                    else []
                )
                # Keep explicitly requested scenes first so deterministic
                # validation previews always include them. Random holdouts are
                # sorted only within their own suffix for reproducibility.
                validation_indices = [
                    *forced_indices,
                    *sorted(int(index) for index in random_indices),
                ]
                validation_set = set(validation_indices)
                train_indices = [
                    index for index in range(dataset_len) if index not in validation_set
                ]
                full_dataset = self.dataset
                self.full_dataset = full_dataset
                self.validation_indices = validation_indices
                self.validation_forced_indices = list(forced_indices)
                self.validation_dataset = _IndexSubset(
                    full_dataset,
                    validation_indices,
                    name="validation",
                    deterministic_seed=validation_seed,
                )
                self.dataset = _IndexSubset(
                    full_dataset,
                    train_indices,
                    name="train",
                )
                if self.is_master:
                    os.makedirs(self.output_dir, exist_ok=True)
                    with open(
                        os.path.join(self.output_dir, "validation_indices.json"),
                        "w",
                    ) as fp:
                        json.dump(
                            {
                                "seed": validation_seed,
                                "count": validation_count,
                                "forced_paths": list(validation_paths),
                                "indices": validation_indices,
                                "paths": [
                                    str(full_dataset.instances[index]["path"])
                                    if hasattr(full_dataset, "instances")
                                    else str(index)
                                    for index in validation_indices
                                ],
                            },
                            fp,
                            indent=2,
                        )
                    print(
                        f"[validation-split] holdout={len(validation_indices)} "
                        f"train={len(train_indices)} seed={validation_seed}",
                        flush=True,
                    )

        # self.data_sampler = DistributedSampler(
        #     self.dataset,
        #     num_replicas=torch.distributed.get_world_size(),
        #     rank=torch.distributed.get_rank(),
        #     shuffle=True,
        #     drop_last=True
        # )
        self.data_sampler = BalancedResumableSampler(
            self.dataset,
            shuffle=True,
            seed=data_sampler_seed,
            batch_size=self.batch_size_per_gpu,
        )
        if self.is_master:
            print(f"[dataloader] training sampler seed={data_sampler_seed}", flush=True)

        num_workers = (
            int(self.dataloader_num_workers)
            if self.dataloader_num_workers is not None
            else int(np.ceil(os.cpu_count() / torch.cuda.device_count()))
        )
        if bool(getattr(self.dataset, "requires_main_process_loading", False)):
            if num_workers > 0 and self.is_master:
                print(
                    "[dataloader] forcing num_workers=0 because the dataset "
                    "runs an online depth model on CUDA",
                    flush=True,
                )
            num_workers = 0
        dataloader_kwargs = {
            "num_workers": num_workers,
            "pin_memory": True,
            "drop_last": True,
            "collate_fn": functools.partial(self.dataset.collate_fn, split_size=self.batch_split),
            "sampler": self.data_sampler,
        }
        if num_workers > 0:
            dataloader_kwargs["persistent_workers"] = True
            dataloader_kwargs["prefetch_factor"] = self.dataloader_prefetch_factor

        self.dataloader = DataLoader(
            self.dataset,
            batch_size=self.batch_size_per_gpu,
            **dataloader_kwargs,
        )
        self.data_iterator = cycle(self.dataloader)

        if self.validation_dataset is not None and self.is_master:
            val_num_workers = self.validation_num_workers
            if bool(
                getattr(
                    self.validation_dataset,
                    "requires_main_process_loading",
                    False,
                )
            ):
                val_num_workers = 0
            val_kwargs = {
                "batch_size": 1,
                "num_workers": val_num_workers,
                "pin_memory": True,
                "drop_last": False,
                "shuffle": False,
                "collate_fn": functools.partial(
                    self.validation_dataset.collate_fn,
                    split_size=None,
                ),
            }
            if val_num_workers > 0:
                val_kwargs["persistent_workers"] = True
                val_kwargs["prefetch_factor"] = int(
                    kwargs.get(
                        "validation_prefetch_factor",
                        self.dataloader_prefetch_factor,
                    )
                )
            self.validation_dataloader = DataLoader(
                self.validation_dataset,
                **val_kwargs,
            )

        # A fixed diagnostic subset sampled from the actual training corpus.
        # Unlike the historical validation split this does not remove scenes
        # from training: its purpose is to monitor memorization/generalization
        # side by side with the external benchmark suite.
        if training_validation_count > 0 and self.is_master:
            source_dataset = getattr(self, "full_dataset", self.dataset)
            count = min(training_validation_count, len(source_dataset))
            rng = np.random.default_rng(training_validation_seed)
            indices = sorted(
                int(index) for index in rng.choice(len(source_dataset), size=count, replace=False)
            )
            training_validation_dataset = _IndexSubset(
                source_dataset,
                indices,
                name="training_validation",
                deterministic_seed=training_validation_seed,
            )
            self.training_validation_dataloader = DataLoader(
                training_validation_dataset,
                batch_size=1,
                num_workers=0,
                pin_memory=True,
                drop_last=False,
                shuffle=False,
                collate_fn=functools.partial(
                    training_validation_dataset.collate_fn, split_size=None
                ),
            )
            with open(
                os.path.join(self.output_dir, "training_validation_indices.json"),
                "w",
            ) as fp:
                json.dump(
                    {
                        "seed": training_validation_seed,
                        "count": count,
                        "indices": indices,
                        "paths": [
                            str(source_dataset.instances[index]["path"])
                            if hasattr(source_dataset, "instances")
                            else str(index)
                            for index in indices
                        ],
                    },
                    fp,
                    indent=2,
                )
            print(
                f"[training-validation] fixed={count} seed={training_validation_seed}",
                flush=True,
            )

    def _clear_fg_model(self, fg_model, device=None):
        """将可复用的 FGModel 清为空张量，避免残留上一场景的 Gaussian 状态。"""
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device)
        fg_model._xyz = torch.empty((0, 3), dtype=torch.float32, device=device)
        fg_model._features_dc = torch.empty((0, 1, 3), dtype=torch.float32, device=device)
        fg_model._features_rest = torch.empty((0, 3, 3), dtype=torch.float32, device=device)
        fg_model._opacity = torch.empty((0, 1), dtype=torch.float32, device=device)
        fg_model._scaling = torch.empty((0, 3), dtype=torch.float32, device=device)
        fg_model._rotation = torch.empty((0, 4), dtype=torch.float32, device=device)
        fg_model._covariance_precomp = None

    def _set_scene_spatial_size(self, images, image_size=None):
        """Set scene image size and the configured frustum-plane resolution."""
        if images is None and image_size is None:
            return

        if torch.is_tensor(images):
            if images.ndim not in (4, 5):
                raise RuntimeError(f"Unexpected x_ref_image shape: {tuple(images.shape)}")
            image_h, image_w = map(int, images.shape[-2:])
        else:
            sizes = image_size
            if torch.is_tensor(sizes):
                sizes = sizes.reshape(-1, 2)
                if not torch.equal(sizes, sizes[:1].expand_as(sizes)):
                    raise RuntimeError("Images in one batch must have the same [H, W]")
                image_h, image_w = map(int, sizes[0].tolist())
            else:
                image_h, image_w = map(int, sizes[:2])

        if self.frustum_plane_resolution == "quarter":
            if image_h % 4 != 0 or image_w % 4 != 0:
                raise RuntimeError(
                    "Image size must be divisible by 4 for a quarter-resolution "
                    f"plane, got H={image_h}, W={image_w}"
                )
            plane_h, plane_w = image_h // 4, image_w // 4
        elif self.frustum_plane_resolution == "half":
            if image_h % 2 != 0 or image_w % 2 != 0:
                raise RuntimeError(
                    "Image size must be divisible by 2 for a half-resolution "
                    f"plane, got H={image_h}, W={image_w}"
                )
            plane_h, plane_w = image_h // 2, image_w // 2
        else:
            plane_h, plane_w = image_h, image_w

        # x_image_size is retained in the dataset output both for documentation
        # and for callers that do not pass image tensors. Verify it when present.
        if image_size is not None and torch.is_tensor(image_size):
            declared = image_size.reshape(-1, 2)
            expected = torch.tensor(
                [image_h, image_w], device=declared.device, dtype=declared.dtype
            )
            if not torch.all(declared == expected):
                raise RuntimeError(
                    f"x_image_size {declared.tolist()} does not match "
                    f"x_ref_image HxW={[image_h, image_w]}"
                )

        self.image_h, self.image_w = image_h, image_w
        self.plane_h, self.plane_w = plane_h, plane_w
        self.FG_pred.configure_spatial_size(plane_h=plane_h, plane_w=plane_w)
        self.composer.configure_spatial_size(plane_h=plane_h, plane_w=plane_w)
        self.camera_utils.configure_spatial_size(
            plane_h=plane_h,
            plane_w=plane_w,
            image_h=image_h,
            image_w=image_w,
        )
        cnn_backend = getattr(self, "cnn_feature_backend", None)
        if cnn_backend is not None:
            cnn_backend.sync_sizes(
                plane_h=plane_h,
                plane_w=plane_w,
                image_h=image_h,
                image_w=image_w,
            )
        dino_backend = getattr(self, "dino_feature_backend", None)
        if dino_backend is not None:
            dino_backend.sync_sizes(
                plane_h=plane_h,
                plane_w=plane_w,
                image_h=image_h,
                image_w=image_w,
            )

        self._scene_spatial_size_ready = True

    def __init__(
        self,
        *args,
        pointfusion_max_points_per_voxel=30,
        cnn_upsample_to_plane=True,
        cnn_upsample_target="plane",
        cnn_amp=True,
        point_conf_threshold=0.0,
        near_scale=1.0,
        use_plucker_ray=True,
        plucker_num_freqs=0,
        plucker_include_input=True,
        use_view_dir_feature=False,
        view_dir_num_freqs=0,
        view_dir_include_input=True,
        feature_backbone_freeze_steps=0,
        use_dino_point_feature=False,
        dino_point_patch_size=14,
        dino_point_amp=True,
        dino_point_upsample_to_plane=False,
        use_base_image_condition=True,
        base_image_condition_resize_to_plane=False,
        use_voxel_level_dino_fusion=False,
        use_average_voxel_feature=False,
        use_voxel_mean_base_color=False,
        voxel_feature_mode="sampler",
        shuffle_dino_view_chunk_size=1,
        reuse_cnn_feature_maps=False,
        dino_fusion_stats_interval=50,
        dino_fusion_stats_max_samples=8192,
        **kwargs,
    ):
        """解析 V2 特有配置，校验 feature/voxel 策略并初始化所需模型与运行时状态。"""
        dino_input_w = int(kwargs.get("dino_input_w", kwargs.get("image_w", 2)))
        dino_input_h = int(kwargs.get("dino_input_h", kwargs.get("image_h", 2)))
        voxel_center_offset = float(kwargs.get("voxel_center_offset", 0.0))
        self.voxel_center_offset = voxel_center_offset
        cnn_upsample_to_plane = bool(cnn_upsample_to_plane)
        cnn_upsample_target = str(cnn_upsample_target).lower()
        if cnn_upsample_target not in {"plane", "image"}:
            raise ValueError(
                "cnn_upsample_target must be one of {'plane', 'image'}, "
                f"got {cnn_upsample_target!r}"
            )
        cnn_amp = bool(cnn_amp)
        cnn_upsample_mode = str(kwargs.get("cnn_upsample_mode", "naf"))
        cnn_naf_use_checkpoint = bool(kwargs.get("cnn_naf_use_checkpoint", False))
        dino_naf_repo = str(kwargs.get("dino_naf_repo", "valeoai/NAF"))
        cnn_upsample_view_chunk_size = int(kwargs.get("cnn_upsample_view_chunk_size", 1))
        profile_forward_time = bool(kwargs.get("profile_forward_time", False))

        self._init_rendering_and_losses(*args, **kwargs)
        decoder = self.models["decoder"]
        while hasattr(decoder, "module"):
            decoder = decoder.module
        self.use_subdivision_loss = bool(decoder.pred_subdiv)
        self.gaussian_heads_per_voxel = int(decoder.gaussian_heads_per_voxel)
        # Older base-only decoder classes predate this explicit attribute;
        # their established output layout is the 14-channel base block.
        self.decoder_channels_per_head = int(getattr(decoder, "channels_per_head", 14))
        self.loss_engine = LossEngine(self)
        self.logger_and_check = LoggerAndCheck(self)
        self.max_active_voxels = int(kwargs.get("max_active_voxels", 0))
        if self.max_active_voxels < 0:
            raise ValueError("max_active_voxels must be non-negative")
        self.validation_interval = int(kwargs.get("validation_interval", 0))
        self.validation_max_batches = int(kwargs.get("validation_max_batches", 0))
        self.validation_save_previews = bool(kwargs.get("validation_save_previews", True))
        self.validation_save_gaussians = bool(kwargs.get("validation_save_gaussians", False))
        self.validation_preview_count = int(kwargs.get("validation_preview_count", 4))
        self.validation_deterministic = bool(kwargs.get("validation_deterministic", True))
        self.validation_collect_masked_metrics = bool(
            kwargs.get("validation_collect_masked_metrics", True)
        )
        self.validation_mask_erosion_pixels = int(kwargs.get("validation_mask_erosion_pixels", 0))
        if self.validation_mask_erosion_pixels < 0:
            raise ValueError("validation_mask_erosion_pixels must be non-negative")
        self.validation_border_crop_pixels = int(kwargs.get("validation_border_crop_pixels", 0))
        if self.validation_border_crop_pixels < 0:
            raise ValueError("validation_border_crop_pixels must be non-negative")
        # Training normally avoids auxiliary metric work.  A fixed-scene
        # overfit run can enable it to report reconstruction quality at the
        # ordinary logging interval without a second render forward.
        self.training_collect_masked_metrics = bool(
            kwargs.get("training_collect_masked_metrics", False)
        )
        self._validation_collect_masked_metrics = self.training_collect_masked_metrics
        # Explicit one-off steps are useful immediately after a resumed
        # checkpoint, without changing the regular validation cadence.
        self.validation_steps = tuple(int(step) for step in kwargs.get("validation_steps", ()))
        # A validation fly-through is deliberately independent of supervision:
        # it reuses the same voxel-building views and merely renders novel,
        # interpolated cameras across that already selected pose window.
        self.validation_video_enabled = bool(kwargs.get("validation_video_enabled", False))
        self.validation_video_interval = int(
            kwargs.get("validation_video_interval", self.validation_interval)
        )
        self.validation_video_num_frames = int(kwargs.get("validation_video_num_frames", 120))
        self.validation_video_frames_per_pair = int(
            kwargs.get("validation_video_frames_per_pair", 0)
        )
        self.validation_video_fps = int(kwargs.get("validation_video_fps", 20))
        self.validation_video_crf = int(kwargs.get("validation_video_crf", 14))
        self.validation_video_preset = str(kwargs.get("validation_video_preset", "medium"))
        self.validation_video_count = int(kwargs.get("validation_video_count", 1))
        self.validation_video_steps = tuple(
            int(step) for step in kwargs.get("validation_video_steps", ())
        )
        # Training uses visible-Gaussian thresholds to skip unsafe supervision
        # views. Validation videos are diagnostic renderings; writing a black
        # frame when an interpolated camera crosses those thresholds makes the
        # video look broken and hides the actual model output. Keep the old
        # behavior only when explicitly requested.
        self.validator = Validator(self)
        self.pointfusion_max_points_per_voxel = int(pointfusion_max_points_per_voxel)
        self.use_plucker_ray = bool(use_plucker_ray)
        self.plucker_num_freqs = int(plucker_num_freqs)
        self.plucker_include_input = bool(plucker_include_input)
        self.use_view_dir_feature = bool(use_view_dir_feature)
        self.view_dir_num_freqs = int(view_dir_num_freqs)
        self.view_dir_include_input = bool(view_dir_include_input)
        cnn_model = self.models.get("cnn_feature")
        self.train_feature_model = bool(
            cnn_model is not None
            and any(parameter.requires_grad for parameter in cnn_model.parameters())
        )
        self.feature_backbone_freeze_steps = int(feature_backbone_freeze_steps)
        self._feature_backbone_frozen_state = None
        self.use_dino_point_feature = bool(use_dino_point_feature)
        self.dino_point_patch_size = int(dino_point_patch_size)
        self.dino_point_amp = bool(dino_point_amp)
        self.dino_point_upsample_to_plane = bool(dino_point_upsample_to_plane)
        dino_model = self.models.get("dino_feature")
        self.train_dino_model = bool(
            dino_model is not None
            and any(parameter.requires_grad for parameter in dino_model.parameters())
        )
        self.use_base_image_condition = bool(use_base_image_condition)
        self.base_image_condition_resize_to_plane = bool(base_image_condition_resize_to_plane)
        self.use_voxel_level_dino_fusion = bool(use_voxel_level_dino_fusion)
        self.use_average_voxel_feature = bool(use_average_voxel_feature)
        self.use_voxel_mean_base_color = bool(use_voxel_mean_base_color)
        self._voxel_initialization = None
        self.voxel_feature_mode = str(voxel_feature_mode).lower()
        if self.voxel_feature_mode not in {"sampler", "shuffle"}:
            raise ValueError(
                f"voxel_feature_mode must be 'sampler' or 'shuffle', got {voxel_feature_mode!r}"
            )
        self.shuffle_dino_view_chunk_size = int(shuffle_dino_view_chunk_size)
        if self.shuffle_dino_view_chunk_size <= 0:
            raise ValueError("shuffle_dino_view_chunk_size must be positive")
        self.reuse_cnn_feature_maps = bool(reuse_cnn_feature_maps)
        self._cnn_feature_map_cache = None
        self._cnn_feature_cache_hits = 0
        self._cnn_feature_cache_misses = 0
        representation_by_channels = {14: "base", 59: "sh"}
        inferred_representation = representation_by_channels.get(self.decoder_channels_per_head)
        if inferred_representation is None:
            raise ValueError(
                "The V2 decoder supports exactly 14 channels/head (base only) "
                "or 59 channels/head (base + SH3), got "
                f"{self.decoder_channels_per_head}."
            )
        self.gaussian_representation = inferred_representation
        self.render_sh_degree = 0 if self.gaussian_representation == "base" else 3
        self.near_scale = float(near_scale)
        self.dino_fusion_stats_interval = int(dino_fusion_stats_interval)
        self.dino_fusion_stats_max_samples = int(dino_fusion_stats_max_samples)

        feature_model = self.training_models.get(
            "cnn_feature", self.models.get("cnn_feature", None)
        )
        if feature_model is None:
            raise RuntimeError(
                "FrustumDepth2VoxelTrainerv2 requires models.cnn_feature in the config"
            )
        dino_feature_model = self.training_models.get(
            "dino_feature", self.models.get("dino_feature", None)
        )
        if self.use_dino_point_feature and dino_feature_model is None:
            raise RuntimeError(
                "use_dino_point_feature=true requires models.dino_feature in the config"
            )
        self.cnn_feature_backend = FrustumMobileNetFeatureBackend(
            plane_w=self.plane_w,
            plane_h=self.plane_h,
            image_w=self.image_w,
            image_h=self.image_h,
            dino_input_w=dino_input_w,
            dino_input_h=dino_input_h,
            dino_upsample_to_plane=cnn_upsample_to_plane,
            dino_amp=cnn_amp,
            dino_feature_dtype="float32",
            feature_model=feature_model,
            train_feature_model=self.train_feature_model,
        )
        self.dino_feature_backend = None
        if self.use_dino_point_feature:
            self.dino_feature_backend = FrustumDinoFeatureBackend(
                plane_w=self.plane_w,
                plane_h=self.plane_h,
                image_w=self.image_w,
                image_h=self.image_h,
                dino_input_w=max(self.dino_point_patch_size, dino_input_w),
                dino_input_h=max(self.dino_point_patch_size, dino_input_h),
                dino_patch_size=self.dino_point_patch_size,
                dino_upsample_to_plane=self.dino_point_upsample_to_plane,
                dino_amp=self.dino_point_amp,
                dino_feature_dtype="float32",
                feature_model=dino_feature_model,
                train_feature_model=self.train_dino_model,
            )
        aggregator_cls = {
            "sampler": DepthPointVoxelFeatureSampler,
            "shuffle": DepthPointVoxelShuffleFeatureSampler,
        }[self.voxel_feature_mode]
        # The builder returns raw per-point observations.  Point/voxel feature
        # aggregation is deliberately performed below in this trainer.
        self.point_sampler = aggregator_cls(
            self,
            max_points_per_voxel=pointfusion_max_points_per_voxel,
            point_conf_threshold=point_conf_threshold,
        )

    def _compose_predicted_gaussians(self, coords, feats, batch_idx=0):
        """Compose either base-only or base+SH3 decoder predictions."""
        base_offsets = None
        if self.use_voxel_mean_base_color:
            feats, base_offsets = self._apply_voxel_initialization(
                coords, feats, batch_idx=batch_idx
            )
        expected_channels = self.gaussian_heads_per_voxel * self.decoder_channels_per_head
        if feats.shape[-1] != expected_channels:
            raise RuntimeError(
                f"Decoder produced {feats.shape[-1]} channels, expected "
                f"{self.gaussian_heads_per_voxel} heads * "
                f"{self.decoder_channels_per_head} channels/head = {expected_channels}."
            )

        if self.gaussian_representation == "base":
            composer_feats = feats
            sh_degree = 0
        else:
            # Decoder: [head0(base14, sh45), head1(base14, sh45), ...]
            # Composer: [all heads' base14, all heads' sh45].
            # With one head these layouts are identical.  Avoid materializing
            # a second full [N,59] tensor (hundreds of MiB for large scenes).
            if self.gaussian_heads_per_voxel == 1:
                composer_feats = feats
            else:
                per_head = feats.reshape(feats.shape[0], self.gaussian_heads_per_voxel, 59)
                base = per_head[..., :14].reshape(feats.shape[0], -1)
                sh_rest = per_head[..., 14:].reshape(feats.shape[0], -1)
                composer_feats = torch.cat([base, sh_rest], dim=-1)
            sh_degree = 3

        return self.composer.compose_multi_gaussian_feats(
            coords,
            composer_feats,
            num_heads=self.gaussian_heads_per_voxel,
            channels_per_head=14,
            sh_degree=sh_degree,
            base_offsets=base_offsets,
        )

    def _apply_voxel_initialization(self, coords, feats, batch_idx):
        """Add base DC and return its aligned confidence-weighted offset."""
        cached = self._voxel_initialization
        if cached is None:
            raise RuntimeError("voxel initialization was not constructed before decoding")
        source_mask = cached.coords[:, 0].long() == int(batch_idx)
        source_coords = cached.coords[source_mask, 1:].long()
        source_rgb = cached.rgb[source_mask]
        source_offset = cached.offset[source_mask]
        target_coords = coords.long()
        source_code = (
            source_coords[:, 0] * self.plane_h + source_coords[:, 1]
        ) * self.plane_w + source_coords[:, 2]
        target_code = (
            target_coords[:, 0] * self.plane_h + target_coords[:, 1]
        ) * self.plane_w + target_coords[:, 2]
        sorted_code, order = torch.sort(source_code)
        positions = torch.searchsorted(sorted_code, target_code)
        if positions.numel() and (
            positions.max() >= sorted_code.numel()
            or not torch.equal(sorted_code[positions], target_code)
        ):
            raise RuntimeError("decoder output coordinates do not match voxel base colors")
        base_rgb = source_rgb[order[positions]].to(device=feats.device, dtype=feats.dtype)
        base_offset = source_offset[order[positions]].to(device=feats.device, dtype=feats.dtype)
        base_dc = (base_rgb - 0.5) / 0.28209479177387814
        channels_per_head = feats.shape[-1] // self.gaussian_heads_per_voxel
        per_head = feats.reshape(feats.shape[0], self.gaussian_heads_per_voxel, channels_per_head)
        color = per_head[..., :3] + base_dc[:, None, :]
        initialized = torch.cat([color, per_head[..., 3:]], dim=-1).reshape_as(feats)
        return initialized, base_offset

    def _set_module_trainable(self, module_name: str, trainable: bool):
        """Enable or disable parameter gradients without changing forward semantics.

        Feature backbones expose ``set_trainable`` so they can additionally
        freeze their normalization statistics.  Generic reconstruction
        modules must remain in training mode even when their parameters are
        frozen: the frustum decoder only returns subdivision logits along its
        training forward path.  Calling ``module.eval()`` here would therefore
        change the frozen model's output structure instead of merely stopping
        its optimization.
        """
        module = self.training_models.get(module_name, self.models.get(module_name, None))
        if module is None:
            return
        if hasattr(module, "set_trainable"):
            module.set_trainable(trainable)
        else:
            for parameter in module.parameters():
                parameter.requires_grad_(bool(trainable))

    def _apply_feature_backbone_freeze_schedule(self):
        """Freeze CNN/DINO feature backbones for the warm-up stage.

        The feature backends control whether CNN/DINO extraction keeps an
        autograd graph.  Therefore freezing must update both the module
        parameters and backend flags; setting ``requires_grad=False`` alone
        would still build useless feature-backbone graphs.
        """
        freeze_steps = max(int(self.feature_backbone_freeze_steps), 0)
        should_freeze = freeze_steps > 0 and int(self.step) < freeze_steps
        if self._feature_backbone_frozen_state == should_freeze:
            return
        self._feature_backbone_frozen_state = should_freeze
        cnn_trainable = self.train_feature_model and not should_freeze
        dino_trainable = self.train_dino_model and not should_freeze
        self._set_module_trainable("cnn_feature", cnn_trainable)
        self._set_module_trainable("dino_feature", dino_trainable)
        self.cnn_feature_backend.set_trainable(bool(cnn_trainable))
        if self.dino_feature_backend is not None:
            self.dino_feature_backend.set_trainable(bool(dino_trainable))
        if is_main_process():
            state = "frozen" if should_freeze else "unfrozen"
            print(
                "[feature-backbone-schedule] "
                f"step={self.step} state={state} freeze_steps={freeze_steps} "
                f"cnn_trainable={cnn_trainable} dino_trainable={dino_trainable}",
                flush=True,
            )

    def _prefetch_data_worker(self):
        """Prefetch voxel inputs while keeping independent render GT on CPU."""
        try:
            if torch.cuda.is_available():
                torch.cuda.set_device(self.local_rank)
            data = next(self.data_iterator)
            self._data_prefetched = self._move_dataset_batch_to_device(data)
            self._data_prefetch_error = None
        except BaseException as error:
            self._data_prefetched = None
            self._data_prefetch_error = error

    @staticmethod
    def _batch_target_equals_context(data):
        """Return whether a collated batch aliases render targets to context."""
        value = data.get("x_target_equals_context", False)
        if torch.is_tensor(value):
            return bool(value.bool().all().item())
        if isinstance(value, (list, tuple)):
            return all(bool(item) for item in value)
        return bool(value)

    def _move_dataset_batch_to_device(self, data):
        """Apply the V2 batch residency policy.

        Context tensors and lightweight target camera tensors are needed by
        voxel construction and stay on CUDA.  Independent target RGB/masks are
        render-only data, so retaining all views for both the current and the
        prefetched batch wastes peak CUDA memory.  Keep those pinned CPU
        tensors resident and transfer exactly one view in the render loop.

        Equal context/target batches retain aliases after transfer instead of
        creating duplicate CUDA tensors.
        """
        if isinstance(data, list):
            return [self._move_dataset_batch_to_device(item) for item in data]
        if not isinstance(data, dict):
            return recursive_to_device(data, self.device, non_blocking=True)

        equal = self._batch_target_equals_context(data)
        aliases = {
            "x_target_ref_image": "x_ref_image",
            "x_target_image_intrinsic": "x_image_intrinsic",
            "x_target_c2w": "x_c2w",
            "x_target_render_mask": "x_render_mask",
        }
        cpu_render_keys = {
            "x_target_ref_image",
            "x_target_render_mask",
        }
        moved = {}
        for key, value in data.items():
            if equal and key in aliases:
                continue
            if not equal and key in cpu_render_keys:
                moved[key] = value
            else:
                moved[key] = recursive_to_device(
                    value,
                    self.device,
                    non_blocking=True,
                )
        if equal:
            for target_key, context_key in aliases.items():
                if context_key in moved:
                    moved[target_key] = moved[context_key]
        return moved

    def load_data(self):
        """Load a batch whose context and target views were selected by Dataset."""
        if self.prefetch_data:
            time_start = time.perf_counter()
            data = self._wait_data_prefetch()
            time_after_data = time.perf_counter()
            self._start_data_prefetch()
            self._last_data_profile = {
                "dataset_collate": time_after_data - time_start,
                "h2d": 0.0,
            }
        else:
            time_start = time.perf_counter()
            data = next(self.data_iterator)
            time_after_data = time.perf_counter()
            data = self._move_dataset_batch_to_device(data)
            if self.profile_step_time and torch.cuda.is_available():
                torch.cuda.synchronize()
            time_after_h2d = time.perf_counter()
            self._last_data_profile = {
                "dataset_collate": time_after_data - time_start,
                "h2d": time_after_h2d - time_after_data,
            }
        if isinstance(data, list):
            return data
        if not isinstance(data, dict):
            raise ValueError("Data must be a dict or a list of dicts.")
        if self.batch_split == 1:
            return [data]
        batch_size = next(
            (int(value.shape[0]) for value in data.values() if torch.is_tensor(value)),
            None,
        )
        if batch_size is None:
            raise ValueError("Cannot infer batch size from non-tensor data dict")
        return [
            {
                key: (
                    value[
                        i * batch_size // self.batch_split : (i + 1)
                        * batch_size
                        // self.batch_split
                    ]
                    if torch.is_tensor(value) and int(value.shape[0]) == batch_size
                    else value
                )
                for key, value in data.items()
            }
            for i in range(self.batch_split)
        ]

    def maybe_run_validation(self):
        """Framework entry point; validation implementation lives in Validator."""
        return self.validator.maybe_run_validation()

    def snapshot(self):
        """Framework entry point; snapshot implementation lives in Validator."""
        return self.validator.snapshot()

    def _resolve_current_plane_intrinsic(
        self,
        x_intrinsic,
        x_image_intrinsic,
        x_ref_image,
        x_ref_view_idx,
        x_image_size=None,
    ):
        """Rebuild base-camera intrinsics at the active frustum plane size.

        Datasets historically store ``x_intrinsic`` at their half-resolution
        plane.  A full-plane run must not reuse those pixel values directly:
        doing so halves normalized focal length and changes the FoV.  Per-view
        image intrinsics are the canonical source and are scaled here to the
        current plane selected by ``frustum_plane_resolution``.
        """
        self._set_scene_spatial_size(x_ref_image, x_image_size)
        batch_size, view_count = x_ref_image.shape[:2]
        image_intrinsics = self.camera_utils.resolve_image_intrinsics(
            x_intrinsic,
            batch_size,
            view_count,
            device=x_ref_image.device,
            image_intrinsic=x_image_intrinsic,
        )
        refs = x_ref_view_idx.reshape(-1).long().to(x_ref_image.device)
        if refs.numel() != batch_size:
            raise RuntimeError(f"Expected {batch_size} base indices, got {refs.numel()}")
        base = image_intrinsics[torch.arange(batch_size, device=x_ref_image.device), refs].clone()
        base[:, 0] *= float(self.plane_w) / float(self.image_w)
        base[:, 1] *= float(self.plane_h) / float(self.image_h)
        base[:, 2] *= float(self.plane_w) / float(self.image_w)
        base[:, 3] *= float(self.plane_h) / float(self.image_h)
        return base

    def _build_base_image_condition_input(
        self,
        x_ref_image,
        x_ref_view_idx,
    ):
        """Build the dense condition map from the base image.

        In shuffle mode, RGB and MobileNet features.1/3/6/12 are rearranged
        directly to plane resolution using PixelShuffle/PixelUnshuffle only.
        No NAF or feature interpolation is involved.  Other feature modes keep
        the legacy single-map NAF path.

        1. select exactly one base image per batch item;
        2. run the shared trainable MobileNet at the original image size;
        3. use frozen NAF to upsample its 40-channel feature to image H/W;
        4. PixelUnshuffle(2) concatenates each 2x2 MobileNet neighborhood,
           producing ``[B,160,H/2,W/2]``;
        5. apply the same operation to raw base RGB to obtain 12 exact color
           channels, then concatenate them into ``[B,172,H/2,W/2]``.

        The MobileNet weights are shared with point aggregation, so gradients
        from both paths update one backbone.  Only the base frame incurs the
        extra full-resolution NAF operation.
        """
        if "base_image_condition" not in self.training_models:
            raise RuntimeError("FrustumDepth2VoxelTrainerv2 requires models.base_image_condition")
        if x_ref_image is None or x_ref_image.ndim != 5:
            raise RuntimeError(
                "x_ref_image must be [B,V,3,H,W] for base conditioning, got "
                f"{None if x_ref_image is None else tuple(x_ref_image.shape)}"
            )

        batch_size, view_count = x_ref_image.shape[:2]
        ref_indices = x_ref_view_idx.reshape(-1).long().to(x_ref_image.device)
        if ref_indices.numel() != batch_size:
            raise RuntimeError(f"Expected {batch_size} base indices, got {ref_indices.numel()}")
        if bool(((ref_indices < 0) | (ref_indices >= view_count)).any()):
            raise RuntimeError(
                f"Base indices {ref_indices.tolist()} outside view_count={view_count}"
            )
        batch_indices = torch.arange(batch_size, device=x_ref_image.device)
        base_images = x_ref_image[batch_indices, ref_indices]

        if self.voxel_feature_mode == "shuffle":
            condition_input = self.point_sampler.build_base_condition_feature_map(base_images)
            if condition_input.shape[-2:] != (self.plane_h, self.plane_w):
                if not self.base_image_condition_resize_to_plane:
                    raise RuntimeError(
                        "shuffle base condition/plane size mismatch: "
                        f"{tuple(condition_input.shape[-2:])} vs "
                        f"{(self.plane_h, self.plane_w)}; set "
                        "base_image_condition_resize_to_plane=true explicitly "
                        "to resize the condition map"
                    )
                condition_input = F.interpolate(
                    condition_input,
                    size=(self.plane_h, self.plane_w),
                    mode="bilinear",
                    align_corners=False,
                )
            if is_main_process() and self.step % 50 == 0:
                print(
                    f"[base-image-condition] mode=shuffle input={tuple(condition_input.shape)}",
                    flush=True,
                )
            return condition_input

        image_h, image_w = map(int, base_images.shape[-2:])
        with self.cnn_feature_backend.image_size_context(
            image_h,
            image_w,
            plane_h=image_h,
            plane_w=image_w,
        ):
            full_features = self.cnn_feature_backend.extract_feature_maps(
                base_images,
                base_images.device,
            )

        if full_features.shape[-2:] != (image_h, image_w):
            raise RuntimeError(
                "NAF base condition must match full image size, got "
                f"{tuple(full_features.shape[-2:])} vs {(image_h, image_w)}"
            )
        naf_condition = F.pixel_unshuffle(full_features, downscale_factor=2)
        # Unlike the semantic MobileNet path, these 12 values retain the exact
        # RGB colors of all four full-resolution pixels corresponding to one
        # frustum-plane location.
        rgb_condition = F.pixel_unshuffle(base_images, downscale_factor=2)
        condition_input = torch.cat(
            [naf_condition, rgb_condition.to(dtype=naf_condition.dtype)],
            dim=1,
        )
        if condition_input.shape[-2:] != (self.plane_h, self.plane_w):
            raise RuntimeError(
                "PixelUnshuffle output must match frustum plane size, got "
                f"{tuple(condition_input.shape[-2:])} vs "
                f"{(self.plane_h, self.plane_w)}"
            )
        if is_main_process() and self.step % 50 == 0:
            print(
                "[base-image-condition] "
                f"naf={tuple(full_features.shape)} "
                f"naf_unshuffle={tuple(naf_condition.shape)} "
                f"rgb_unshuffle={tuple(rgb_condition.shape)} "
                f"concat={tuple(condition_input.shape)}",
                flush=True,
            )
        return condition_input

    def _decode_latent(
        self,
        z,
        *,
        x_ref_image=None,
        x_ref_view_idx=None,
        **kwargs,
    ):
        """Inject the base-image condition immediately before Gaussian output."""
        with torch.set_grad_enabled(torch.is_grad_enabled()):
            if not self.use_base_image_condition:
                decoded = self.training_models["decoder"](z)
            else:
                condition_input = self._build_base_image_condition_input(
                    x_ref_image,
                    x_ref_view_idx,
                )
                condition_delta = self.training_models["base_image_condition"](condition_input)
                decoded = self.training_models["decoder"](
                    z,
                    base_condition_delta=condition_delta,
                )
        return decoded

    def _training_losses_from_sparse(
        self,
        x_all: sp.SparseTensor,
        x_intrinsic,
        x_path,
        x_ref_image=None,
        x_image_intrinsic=None,
        x_c2w=None,
        x_image_size=None,
        x_scene=None,
        x_image_paths=None,
        x_render_mask=None,
        x_gt_pcd=None,
        x_gt_pcd_mask=None,
        x_condition_ref_image=None,
        x_condition_ref_view_idx=None,
    ) -> Tuple[Dict, Dict]:
        """Run sparse reconstruction, compose Gaussians and compute losses.

        Args:
            x_all:
                Encoder input SparseTensor with ``coords [M,4]`` and fused
                voxel features ``[M,Cin]``.
        Returns:
            Loss terms and auxiliary status dictionaries used by BasicTrainer.
        """
        if x_all is None:
            raise RuntimeError("FrustumDepth2VoxelTrainerv2 requires a sparse input")
        self._set_scene_spatial_size(x_ref_image, x_image_size)
        if is_main_process() and self.step % 50 == 0 and x_scene is not None:
            scene = x_scene[0] if isinstance(x_scene, (list, tuple)) else x_scene
            first_image = None
            if isinstance(x_image_paths, (list, tuple)) and len(x_image_paths) > 0:
                first_image = x_image_paths[0]
                if isinstance(first_image, (list, tuple)) and len(first_image) > 0:
                    first_image = first_image[0]
            print(f"[training-scene] scene={scene} first_image={first_image}")
        # (4.1) Sparse voxel encoder: fused voxel input -> posterior latent.
        with torch.set_grad_enabled(torch.is_grad_enabled()):
            z, mean, logvar = self.training_models["encoder"](
                x_all,
                sample_posterior=(
                    self.sample_posterior_training
                    and not bool(getattr(self, "_validation_deterministic", False))
                ),
                return_raw=True,
            )
        self.logger_and_check.require_finite("encoder z", z.feats)
        self.logger_and_check.require_finite("encoder mean", mean)
        self.logger_and_check.require_finite("encoder logvar", logvar)
        # (4.2) Decoder: latent sparse tensor -> Gaussian parameters.
        decoded = self._decode_latent(
            z,
            x_ref_image=x_condition_ref_image,
            x_ref_view_idx=x_condition_ref_view_idx,
        )
        if isinstance(decoded, tuple):
            pred_x, subs_gt, subs = decoded
        else:
            pred_x = decoded
            subs_gt, subs = [], []
        self.logger_and_check.require_finite("decoder gaussian features", pred_x.feats)
        self.logger_and_check.log_scale_factor_stats(pred_x.feats)
        self.logger_and_check.log_position_offset_stats(pred_x.feats)
        for sub_idx, sub in enumerate(subs):
            self.logger_and_check.require_finite(f"decoder subdivision logits {sub_idx}", sub.feats)

        # (4.3) Latent and optional subdivision regularization.
        terms = edict(
            loss=(
                pred_x.feats.reshape(-1)[0] * 0.0
                if pred_x.feats.numel() > 0
                else pred_x.feats.sum() * 0.0
            )
        )
        for sub in subs:
            terms["loss"] = terms["loss"] + (
                sub.feats.reshape(-1)[0] * 0.0 if sub.feats.numel() > 0 else sub.feats.sum() * 0.0
            )
        # ``use_subdivision_loss`` mirrors decoder.pred_subdiv. Subdivision
        # logits are emitted only in training mode, so validation/eval skips
        # their BCE without changing that model-derived setting.
        if self.use_subdivision_loss and self.training_models["decoder"].training:
            if not subs:
                raise RuntimeError(
                    "Subdivision trainer requires decoder pred_subdiv=true, "
                    "but the decoder returned no occupancy logits."
                )
            if len(subs_gt) != len(subs):
                raise RuntimeError(
                    f"Subdivision target/logit level mismatch: {len(subs_gt)} vs {len(subs)}"
                )
            for i, (sub_gt, sub) in enumerate(zip(subs_gt, subs)):
                if sub_gt is None:
                    raise RuntimeError(
                        f"Missing occupancy GT at subdivision level {i}; "
                        "the encoder spatial cache must be retained for GT-forced decoding."
                    )
                pos_weight = (
                    torch.tensor([3.0], device=sub.feats.device) if i == len(subs) - 1 else None
                )
                terms[f"bce_sub{i}"] = F.binary_cross_entropy_with_logits(
                    sub.feats,
                    sub_gt.float(),
                    pos_weight=pos_weight,
                )
                self.logger_and_check.require_finite(f"bce_sub{i}", terms[f"bce_sub{i}"])
                terms["loss"] = terms["loss"] + self.lambda_subdiv * terms[f"bce_sub{i}"]
                if is_main_process() and self.step % 50 == 0:
                    print(
                        f"第{i}层 OCC：pred={(sub.feats > 0).sum().item()} "
                        f"gt={(sub_gt > 0).sum().item()} "
                        f"lambda_subdiv={self.lambda_subdiv}"
                    )

        if self.lambda_kl > 0:
            terms["kl"] = 0.5 * torch.mean(mean.pow(2) + logvar.exp() - logvar - 1)
            self.logger_and_check.require_finite("kl", terms["kl"])
            terms["loss"] = terms["loss"] + self.lambda_kl * terms["kl"]

        # (4.4) Compose Gaussians, render selected views, and supervise them.
        if self.lambda_rgb > 0:
            if x_ref_image is None:
                raise RuntimeError("x_ref_image is required for RGB rendering supervision")
            view_count = (
                x_ref_image.shape[1]
                if torch.is_tensor(x_ref_image) and x_ref_image.dim() == 5
                else 1
            )
            frustum_intrinsics = self.camera_utils.intrinsics_as_tensor(
                x_intrinsic,
                pred_x.shape[0],
                device=pred_x.feats.device,
            )
            intrinsics = self.camera_utils.resolve_image_intrinsics(
                x_intrinsic,
                pred_x.shape[0],
                view_count,
                device=pred_x.feats.device,
                image_intrinsic=x_image_intrinsic,
            )
            image_c2ws = self.camera_utils.view_poses_as_tensor(
                x_c2w,
                pred_x.shape[0],
                view_count,
                device=pred_x.feats.device,
            )
            frustum_c2ws = self.camera_utils.view_poses_as_tensor(
                None,
                pred_x.shape[0],
                1,
                device=pred_x.feats.device,
            )[:, 0]
            rgb_sum = None
            ssim_sum = None
            lpips_sum = None
            high_freq_sum = None
            inverse_depth_sum = None
            metric_rgb_masked_sum = None
            metric_mae_masked_sum = None
            metric_psnr_masked_sum = None
            render_term_count = 0
            collect_render_preview = (
                is_main_process()
                and self.render_preview_interval > 0
                and self.step % self.render_preview_interval == 0
            )
            vis_pred_imgs = []
            vis_ref_imgs = []
            local_render_oom = False
            for j in range(pred_x.shape[0]):
                render_view_indices = torch.arange(
                    view_count, device=pred_x.feats.device, dtype=torch.long
                )
                frustum_intrinsic = frustum_intrinsics[j]
                self.FG_pred.set_scene_plane_geometry(frustum_intrinsic)
                pred_feats_all, final_xyz_all = self._compose_predicted_gaussians(
                    pred_x[j].coords[:, 1:],
                    pred_x[j].feats,
                    batch_idx=j,
                )
                try:
                    self.FG_pred.load_planes2gs(
                        pred_feats_all,
                        final_xyz_all,
                        sh_degree=self.render_sh_degree,
                        scales_are_ndc=self.render_scales_are_ndc,
                    )
                    before_count, keep_count = self.FG_pred.filter_invalid_gaussians_()
                    if keep_count == 0:
                        if is_main_process():
                            print(f"skip render batch={j}: all gaussians invalid ({before_count})")
                        continue
                    if is_main_process() and keep_count < before_count:
                        print(f"filtered invalid gaussians: keep={keep_count}/{before_count}")
                    frustum_w2c = torch.inverse(frustum_c2ws[j])
                    for view_idx_tensor in render_view_indices:
                        view_idx = int(view_idx_tensor.item())
                        intrinsic = intrinsics[j, view_idx]
                        # Reject unusable supervision before invoking the CUDA
                        # rasterizer.  The old post-render check could not
                        # protect the kernel from nearly empty side views.
                        loss_mask = None
                        if x_render_mask is not None:
                            # Independent render targets intentionally remain
                            # in pinned CPU memory during prefetch.  Transfer
                            # only this view; context=target tensors are
                            # already CUDA aliases and this is then a no-op.
                            loss_mask = x_render_mask[j, view_idx].to(
                                device=pred_x.feats.device,
                                non_blocking=True,
                            )
                            if loss_mask.dim() == 2:
                                loss_mask = loss_mask.unsqueeze(0)
                            if tuple(loss_mask.shape[-2:]) != (self.image_h, self.image_w):
                                loss_mask = F.interpolate(
                                    loss_mask[None].float(),
                                    size=(self.image_h, self.image_w),
                                    mode="nearest",
                                )[0]
                            loss_mask = loss_mask > 0.5
                            if (
                                bool(getattr(self, "_validation_deterministic", False))
                                and self.validation_mask_erosion_pixels > 0
                            ):
                                radius = self.validation_mask_erosion_pixels
                                loss_mask = (
                                    -F.max_pool2d(
                                        -loss_mask[None].float(),
                                        kernel_size=2 * radius + 1,
                                        stride=1,
                                        padding=radius,
                                    )[0]
                                    > 0.5
                                )
                            valid_loss_pixels = int(loss_mask.sum().detach().cpu().item())
                            if valid_loss_pixels < self.render_min_loss_mask_pixels:
                                if is_main_process():
                                    print(
                                        f"skip render view batch={j} view={view_idx}: "
                                        f"valid_loss_pixels={valid_loss_pixels} "
                                        f"< render_min_loss_mask_pixels="
                                        f"{self.render_min_loss_mask_pixels}"
                                    )
                                continue
                        # GaussianRender expects focal length normalized by the
                        # actual raster width/height.  ``2*cx``/``2*cy`` is only
                        # equivalent for an exactly centered principal point and
                        # silently changes FoV for real off-centre intrinsics.
                        norm_fx = float((intrinsic[0] / self.image_w).detach().cpu())
                        norm_fy = float((intrinsic[1] / self.image_h).detach().cpu())
                        view_c2frustum = frustum_w2c @ image_c2ws[j, view_idx]
                        view_c2frustum_np = view_c2frustum.detach().cpu().numpy()
                        vp = GaussianRender.construct_viewpoint(
                            norm_fx,
                            norm_fy,
                            R_c2w=view_c2frustum_np[:3, :3],
                            T_c2w=view_c2frustum_np[:3, 3],
                            image_width=self.image_w,
                            image_height=self.image_h,
                        )
                        if not self.logger_and_check.has_enough_projected_gaussians(
                            self.FG_pred.get_xyz,
                            view_c2frustum,
                            intrinsic,
                            image_height=self.image_h,
                            image_width=self.image_w,
                            batch_idx=j,
                            view_idx=view_idx,
                        ):
                            continue
                        colors_precomp = self._render_precomputed_colors(
                            self.FG_pred,
                            vp,
                            batch_idx=j,
                            view_idx=view_idx,
                        )
                        pred = GaussianRender.render(
                            vp,
                            self.FG_pred,
                            colors_precomp=colors_precomp,
                            # Supervision masks must come from the dataset's
                            # geometric render mask (currently generated
                            # online from depth/pose). A mask derived
                            # from the current Gaussian prediction creates a
                            # circular blind spot: missing predictions mask
                            # out the very GT pixels that should correct them.
                        )
                        if self.render_cuda_sync and torch.cuda.is_available():
                            torch.cuda.synchronize(pred_x.feats.device)
                        pred_img = pred["render"]
                        if not torch.is_tensor(x_ref_image) or x_ref_image.ndim != 5:
                            raise RuntimeError(
                                "Unified dataset contract requires x_ref_image "
                                f"[B,V,C,H,W], got {type(x_ref_image).__name__} "
                                f"with shape {getattr(x_ref_image, 'shape', None)}"
                            )
                        ref_img = x_ref_image[j, view_idx].to(
                            device=pred_img.device,
                            dtype=pred_img.dtype,
                            non_blocking=True,
                        )
                        if ref_img.shape != pred_img.shape:
                            raise RuntimeError(
                                "GT/render shape mismatch: "
                                f"x_ref_image[{j},{view_idx}]={tuple(ref_img.shape)} "
                                f"but prediction={tuple(pred_img.shape)}"
                            )

                        radii = pred.get("radii")
                        valid_render = torch.isfinite(pred_img).all()
                        if radii is not None:
                            valid_render = valid_render & (radii > 0).any()
                        if not bool(valid_render.detach().cpu().item()):
                            if is_main_process():
                                visible_count = int((pred["radii"] > 0).sum().detach().cpu().item())
                                print(
                                    f"skip render view batch={j} view={view_idx}: "
                                    f"visible_gaussians={visible_count}, "
                                    f"pred_max={float(pred_img.detach().max().cpu())}"
                                )
                            continue

                        if loss_mask is not None:
                            if is_main_process() and self.step % 50 == 0 and j == 0:
                                print(
                                    "[render-supervision-mask] "
                                    f"source=dataset view={view_idx} "
                                    f"coverage={float(loss_mask.float().mean().detach().cpu()):.4f}"
                                )
                        if loss_mask is not None:
                            if loss_mask.dim() == 2:
                                loss_mask = loss_mask.unsqueeze(0)
                            loss_mask = loss_mask.detach()
                        depth_weight = self.loss_engine._gaussian_inverse_depth_weight(
                            pred.get("depth"),
                            loss_mask,
                            pred_img,
                        )
                        inverse_depth_i = None
                        if (
                            self.loss_engine._inverse_depth_loss_weight() > 0
                            and x_gt_pcd is not None
                            and x_gt_pcd_mask is not None
                            and pred.get("depth") is not None
                        ):
                            gt_inverse_depth, gt_depth_mask = (
                                self.loss_engine._gt_inverse_depth_from_pointmap(
                                    x_gt_pcd[j, view_idx],
                                    x_gt_pcd_mask[j, view_idx],
                                    image_c2ws[j, view_idx],
                                    output_size=pred_img.shape[-2:],
                                )
                            )
                            if loss_mask is not None:
                                gt_depth_mask = gt_depth_mask & loss_mask.bool()
                            pred_inverse_depth = pred["depth"]
                            if pred_inverse_depth.ndim == 2:
                                pred_inverse_depth = pred_inverse_depth.unsqueeze(0)
                            elif pred_inverse_depth.ndim == 3 and pred_inverse_depth.shape[0] != 1:
                                pred_inverse_depth = pred_inverse_depth[:1]
                            if tuple(pred_inverse_depth.shape[-2:]) != tuple(pred_img.shape[-2:]):
                                pred_inverse_depth = F.interpolate(
                                    pred_inverse_depth.unsqueeze(0).float(),
                                    size=pred_img.shape[-2:],
                                    mode="nearest",
                                )[0]
                            # A renderer hole is inverse depth zero. Keep it in
                            # the L1 target instead of masking it out, otherwise
                            # missing foreground geometry receives no penalty.
                            pred_inverse_depth = torch.nan_to_num(
                                pred_inverse_depth.float(),
                                nan=0.0,
                                posinf=0.0,
                                neginf=0.0,
                            )
                            if bool(gt_depth_mask.any()):
                                inverse_depth_i = (
                                    (pred_inverse_depth - gt_inverse_depth)
                                    .abs()[gt_depth_mask]
                                    .mean()
                                )
                        if is_main_process() and self.step % 50 == 0 and j == 0 and view_idx == 0:
                            region = depth_weight > 0
                            inv_depth_debug = pred.get("depth")
                            if inv_depth_debug is not None:
                                inv_depth_debug = inv_depth_debug.detach()
                                if inv_depth_debug.ndim == 2:
                                    inv_depth_debug = inv_depth_debug.unsqueeze(0)
                                if inv_depth_debug.shape[-2:] != region.shape[-2:]:
                                    inv_depth_debug = F.interpolate(
                                        inv_depth_debug[None].float(),
                                        size=region.shape[-2:],
                                        mode="nearest",
                                    )[0]
                                holes = region & (
                                    (~torch.isfinite(inv_depth_debug))
                                    | (inv_depth_debug <= self.render_inverse_depth_eps)
                                )
                                hole_ratio = float(holes.sum().float() / region.sum().clamp_min(1))
                            else:
                                hole_ratio = 1.0
                            valid_weights = depth_weight[region]
                            print(
                                "[render-depth-weight] "
                                "source=gaussian_inverse_depth "
                                f"hole_ratio={hole_ratio:.4f} "
                                f"mean={float(valid_weights.mean()):.4f} "
                                f"min={float(valid_weights.min()):.4f} "
                                f"max={float(valid_weights.max()):.4f}",
                                flush=True,
                            )
                        if loss_mask is None:
                            loss_pred_img, loss_ref_img = pred_img, ref_img
                        else:
                            # Apply the geometric/base-frustum mask to BOTH
                            # sides. In particular, the Gaussian render itself
                            # is zero outside the valid supervision frustum;
                            # masking only the GT would still penalize or show
                            # unrelated rendered background/floater content.
                            (
                                loss_pred_img,
                                loss_ref_img,
                                loss_mask,
                            ) = self.loss_engine.mask_render_pair(
                                pred_img,
                                ref_img,
                                loss_mask,
                            )
                            # Replace the local renderer result as well so all
                            # downstream consumers (losses and preview) observe
                            # the same explicitly masked Gaussian image.
                            pred["render"] = loss_pred_img
                        # Depth weighting applies only to pixelwise RGB and
                        # high-frequency losses. SSIM/LPIPS below intentionally
                        # keep their original unweighted image semantics.
                        rgb_denom = depth_weight.sum().clamp_min(1.0) * loss_pred_img.shape[0]
                        rgb_i = (
                            (loss_pred_img - loss_ref_img).pow(2) * depth_weight
                        ).sum() / rgb_denom
                        if bool(getattr(self, "_validation_collect_masked_metrics", False)):
                            if loss_mask is None:
                                metric_mask = torch.ones(
                                    (1, *pred_img.shape[-2:]),
                                    device=pred_img.device,
                                    dtype=pred_img.dtype,
                                )
                            else:
                                metric_mask = (loss_mask.detach() > 0.5).to(
                                    device=pred_img.device,
                                    dtype=pred_img.dtype,
                                )
                                if metric_mask.ndim == 2:
                                    metric_mask = metric_mask.unsqueeze(0)
                            metric_denom = metric_mask.sum().clamp_min(1.0) * pred_img.shape[0]
                            metric_diff = pred_img - ref_img
                            metric_rgb_masked_i = (
                                metric_diff.pow(2) * metric_mask
                            ).sum() / metric_denom
                            metric_mae_masked_i = (
                                metric_diff.abs() * metric_mask
                            ).sum() / metric_denom
                            metric_psnr_masked_i = -10.0 * torch.log10(
                                metric_rgb_masked_i.clamp_min(1e-12)
                            )
                        if collect_render_preview and j == 0:
                            # Preview exactly what is supervised. Previously
                            # this stored the unmasked raw render even though
                            # the loss used a masked local tensor, which made
                            # frustum-exterior Gaussians appear in output PNGs.
                            vis_pred_imgs.append(loss_pred_img.detach())
                            vis_ref_imgs.append(loss_ref_img.detach())
                        ssim_i = 1 - ssim(loss_pred_img, loss_ref_img)
                        lpips_i = lpips(loss_pred_img.unsqueeze(0), loss_ref_img.unsqueeze(0))
                        high_freq_i = None
                        if self.lambda_high_freq > 0:
                            high_freq_i = self.loss_engine._high_frequency_gradient_loss(
                                pred_img,
                                ref_img,
                                loss_mask,
                                pixel_weight=depth_weight,
                            )
                        finite_losses = [rgb_i, ssim_i, lpips_i]
                        if high_freq_i is not None:
                            finite_losses.append(high_freq_i)
                        if inverse_depth_i is not None:
                            finite_losses.append(inverse_depth_i)
                        if not all(
                            bool(torch.isfinite(loss).all().detach().cpu().item())
                            for loss in finite_losses
                        ):
                            if is_main_process():
                                print(
                                    f"skip render view batch={j} view={view_idx}: "
                                    f"non-finite losses rgb={rgb_i.detach()} "
                                    f"ssim={ssim_i.detach()} lpips={lpips_i.detach()} "
                                    f"high_freq={None if high_freq_i is None else high_freq_i.detach()}"
                                )
                            continue
                        if bool(getattr(self, "_validation_collect_masked_metrics", False)):
                            metric_rgb_masked_sum = (
                                metric_rgb_masked_i
                                if metric_rgb_masked_sum is None
                                else metric_rgb_masked_sum + metric_rgb_masked_i
                            )
                            metric_mae_masked_sum = (
                                metric_mae_masked_i
                                if metric_mae_masked_sum is None
                                else metric_mae_masked_sum + metric_mae_masked_i
                            )
                            metric_psnr_masked_sum = (
                                metric_psnr_masked_i
                                if metric_psnr_masked_sum is None
                                else metric_psnr_masked_sum + metric_psnr_masked_i
                            )
                        rgb_sum = rgb_i if rgb_sum is None else rgb_sum + rgb_i
                        ssim_sum = ssim_i if ssim_sum is None else ssim_sum + ssim_i
                        lpips_sum = lpips_i if lpips_sum is None else lpips_sum + lpips_i
                        if high_freq_i is not None:
                            high_freq_sum = (
                                high_freq_i
                                if high_freq_sum is None
                                else high_freq_sum + high_freq_i
                            )
                        if inverse_depth_i is not None:
                            inverse_depth_sum = (
                                inverse_depth_i
                                if inverse_depth_sum is None
                                else inverse_depth_sum + inverse_depth_i
                            )
                        render_term_count += 1
                except RuntimeError as e:
                    if isinstance(e, torch.OutOfMemoryError) or "out of memory" in str(e).lower():
                        local_render_oom = True
                        self._clear_fg_model(self.FG_pred, device=pred_x.feats.device)
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        break
                    else:
                        raise
            skip_render_batch = (
                self.logger_and_check.should_skip_for_render_oom(
                    local_render_oom,
                    pred_x.feats.device,
                    sample_paths=x_path,
                )
                if torch.is_grad_enabled()
                else local_render_oom
            )
            if skip_render_batch:
                # Return only a zero-valued path through the already executed
                # network.  Leaving partial render losses in ``terms`` would
                # retain their large graphs and reproduce the OOM in backward.
                self._clear_fg_model(self.FG_pred, device=pred_x.feats.device)
                return {"loss": pred_x.feats.sum() * 0.0}, {
                    "_skip_optimizer_step": True,
                    "skipped_render_oom": 1,
                }
            preview_due = (
                self.render_preview_interval > 0
                and self.step % self.render_preview_interval == 0
                and len(vis_pred_imgs) > 0
            )
            save_rolling_preview = preview_due and is_main_process()
            save_scene_preview = preview_due and self.render_preview_save_per_scene
            if save_rolling_preview or save_scene_preview:
                # Preview construction is pure logging.  Move each detached
                # image to CPU before stacking so ``make_grid`` does not clone
                # a large CUDA tensor while the training graph is still alive.
                imgs = torch.stack([image.float().cpu() for image in vis_pred_imgs + vis_ref_imgs])
                grid = vutils.make_grid(imgs, nrow=len(vis_pred_imgs), normalize=True)
                if save_rolling_preview:
                    self.validator._save_render_preview(grid)
                    scene_tag = (
                        self.validator._render_preview_scene_tag(x_scene)
                        if self.render_preview_save_dataset_tag
                        else None
                    )
                    if scene_tag:
                        self.validator._save_render_preview(grid, suffix=scene_tag)
                if save_scene_preview:
                    self.validator._save_scene_render_preview(grid, x_path)
            if render_term_count > 0:
                # Every valid target contributes equally to the render loss.
                terms["rgb"] = rgb_sum / render_term_count
                terms["ssim"] = ssim_sum / render_term_count
                terms["lpips"] = lpips_sum / render_term_count
                if high_freq_sum is not None:
                    terms["high_freq"] = high_freq_sum / render_term_count
                if inverse_depth_sum is not None:
                    terms["inverse_depth"] = inverse_depth_sum / render_term_count
                if bool(getattr(self, "_validation_collect_masked_metrics", False)):
                    if metric_rgb_masked_sum is not None:
                        terms["metric_rgb_masked"] = metric_rgb_masked_sum / render_term_count
                        terms["metric_mae_masked"] = metric_mae_masked_sum / render_term_count
                        terms["metric_psnr_masked"] = metric_psnr_masked_sum / render_term_count
                        # SSIM is stored as a loss (1 - SSIM), whereas LPIPS is
                        # already a distance metric.  Publish explicit metric
                        # names so TensorBoard does not require interpretation.
                        terms["metric_ssim_masked"] = 1.0 - ssim_sum / render_term_count
                        terms["metric_lpips_masked"] = lpips_sum / render_term_count
                        metric_step = int(self.step) + 1
                        if (
                            self.training_collect_masked_metrics
                            and not bool(getattr(self, "_validation_deterministic", False))
                            and is_main_process()
                            and metric_step % int(self.i_log) == 0
                        ):
                            metric_record = {
                                "step": metric_step,
                                "psnr": float(terms["metric_psnr_masked"].detach().cpu()),
                                "ssim": float(terms["metric_ssim_masked"].detach().cpu()),
                                "lpips": float(terms["metric_lpips_masked"].detach().cpu()),
                            }
                            for metric_name in ("psnr", "ssim", "lpips"):
                                self.writer.add_scalar(
                                    f"overfit/{metric_name}",
                                    metric_record[metric_name],
                                    metric_step,
                                )
                            self.writer.flush()
                            with open(
                                os.path.join(self.output_dir, "overfit_metrics.jsonl"),
                                "a",
                                encoding="utf-8",
                            ) as metric_file:
                                metric_file.write(json.dumps(metric_record) + "\n")
                terms["loss"] = (
                    terms["loss"]
                    + self.lambda_rgb * terms["rgb"]
                    + self.lambda_ssim * terms["ssim"]
                    + self.lambda_lpips * terms["lpips"]
                )
                if high_freq_sum is not None:
                    terms["loss"] = terms["loss"] + self.lambda_high_freq * terms["high_freq"]
                inverse_depth_weight = self.loss_engine._inverse_depth_loss_weight()
                if inverse_depth_sum is not None:
                    terms["inverse_depth_weight"] = pred_x.feats.new_tensor(inverse_depth_weight)
                    terms["loss"] = terms["loss"] + inverse_depth_weight * terms["inverse_depth"]
                if is_main_process():
                    print(
                        "render loss:",
                        self.lambda_rgb * terms["rgb"].item(),
                        self.lambda_ssim * terms["ssim"].item(),
                        self.lambda_lpips * terms["lpips"].item(),
                        (
                            self.lambda_high_freq * terms["high_freq"].item()
                            if high_freq_sum is not None
                            else 0.0
                        ),
                        (
                            inverse_depth_weight * terms["inverse_depth"].item()
                            if inverse_depth_sum is not None
                            else 0.0
                        ),
                        f"inverse_depth_weight={inverse_depth_weight:.6f}",
                        f"views={render_term_count}",
                    )

        # (4.5) Optional validation export, finite check, and status result.
        validation_ply_path = getattr(self, "_validation_ply_path", None)
        if validation_ply_path and is_main_process():
            os.makedirs(os.path.dirname(validation_ply_path), exist_ok=True)
            before_count, keep_count = self.FG_pred.filter_invalid_gaussians_()
            if keep_count <= 0:
                raise RuntimeError(
                    f"Cannot save validation Gaussian PLY: all {before_count} Gaussians are invalid"
                )
            self.FG_pred.save_ply(validation_ply_path)

        self._clear_fg_model(self.FG_pred, device=pred_x.feats.device)

        if torch.is_tensor(terms["loss"]) and not torch.isfinite(terms["loss"]):
            debug_terms = {}
            for key, value in terms.items():
                if torch.is_tensor(value):
                    debug_terms[key] = value.detach()
                else:
                    debug_terms[key] = value
            raise RuntimeError(f"Non-finite training loss detected: {debug_terms}")

        status = {}
        return terms, status

    def training_losses(
        self,
        pcd,
        frustum_mask,
        x=None,
        pcd_conf=None,
        x_intrinsic=None,
        x_path=None,
        x_ref_image=None,
        x_image_intrinsic=None,
        x_c2w=None,
        x_image_size=None,
        x_ref_view_idx=None,
        x_multiview_feature=None,
        **kwargs,
    ):
        """Build voxels from Dataset context and supervise all Dataset targets."""
        self._apply_feature_backbone_freeze_schedule()
        if self.reuse_cnn_feature_maps:
            self._cnn_feature_map_cache = {}
            self._cnn_feature_cache_hits = 0
            self._cnn_feature_cache_misses = 0
        else:
            self._cnn_feature_map_cache = None

        try:
            if x_image_intrinsic is None:
                raise RuntimeError("Dataset context requires x_image_intrinsic")
            target_ref_image = kwargs.get("x_target_ref_image")
            target_image_intrinsic = kwargs.get("x_target_image_intrinsic")
            target_c2w = kwargs.get("x_target_c2w")
            if not all(
                torch.is_tensor(value)
                for value in (
                    target_ref_image,
                    target_image_intrinsic,
                    target_c2w,
                )
            ):
                raise RuntimeError("Dataset must provide target RGB, intrinsics and poses")
            target_equals_context = kwargs.get("x_target_equals_context", False)
            if torch.is_tensor(target_equals_context):
                target_equals_context = bool(target_equals_context.bool().all().item())
            elif isinstance(target_equals_context, (list, tuple)):
                target_equals_context = all(bool(value) for value in target_equals_context)
            else:
                target_equals_context = bool(target_equals_context)

            # Dataset has already selected all context and target views.
            x_intrinsic = self._resolve_current_plane_intrinsic(
                x_intrinsic,
                x_image_intrinsic,
                x_ref_image,
                x_ref_view_idx,
                x_image_size,
            )
            sparse_input = self._build_sparse_input(
                pcd=pcd,
                frustum_mask=frustum_mask,
                pcd_conf=pcd_conf,
                x_intrinsic=x_intrinsic,
                x_ref_image=x_ref_image,
                x_image_intrinsic=x_image_intrinsic,
                x_c2w=x_c2w,
                x_image_size=x_image_size,
                x_ref_view_idx=x_ref_view_idx,
                x_multiview_feature=x_multiview_feature,
            )
            # The decoder's sparse MLP activation grows directly with the
            # active voxel count.  Make one synchronized decision before the
            # encoder so an outlier scene cannot OOM just one DDP rank.
            if torch.is_grad_enabled():
                skip_step, active_counts = self.logger_and_check.should_skip_for_active_voxel_limit(
                    sparse_input,
                    self.max_active_voxels,
                    sample_paths=x_path,
                )
                if skip_step:
                    # Keep a zero-valued autograd path through feature/voxel
                    # DDP modules that already ran.  Backward must complete
                    # their reducer state even though no optimizer step occurs.
                    return {"loss": sparse_input.feats.sum() * 0.0}, {
                        "_skip_optimizer_step": True,
                        "active_voxels": int(sparse_input.feats.shape[0]),
                        "max_active_voxels_in_world": max(active_counts),
                        "skipped_active_voxel_limit": 1,
                    }
            return self._training_losses_from_sparse(
                sparse_input,
                x_intrinsic=x_intrinsic,
                x_path=x_path,
                x_ref_image=target_ref_image,
                x_image_intrinsic=target_image_intrinsic,
                x_c2w=target_c2w,
                x_image_size=x_image_size,
                x_scene=kwargs.get("x_scene", kwargs.get("x_dataset_type")),
                x_image_paths=kwargs.get("x_target_image_paths"),
                x_render_mask=kwargs.get("x_target_render_mask"),
                x_gt_pcd=pcd if target_equals_context else None,
                x_gt_pcd_mask=frustum_mask if target_equals_context else None,
                # Decoder conditioning belongs to the reconstruction context,
                # never to independently sampled render targets.
                x_condition_ref_image=x_ref_image,
                x_condition_ref_view_idx=x_ref_view_idx,
            )
        finally:
            if self.reuse_cnn_feature_maps and is_main_process() and self.step % 50 == 0:
                print(
                    "[cnn-feature-cache] "
                    f"hits={self._cnn_feature_cache_hits} "
                    f"misses={self._cnn_feature_cache_misses}",
                    flush=True,
                )
            if self._cnn_feature_map_cache is not None:
                self._cnn_feature_map_cache.clear()
            self._cnn_feature_map_cache = None

    def _build_sparse_input(
        self,
        *,
        pcd,
        frustum_mask,
        pcd_conf,
        x_ref_image,
        x_intrinsic,
        x_c2w,
        x_ref_view_idx,
        x_image_intrinsic,
        x_image_size,
        x_multiview_feature=None,
    ):
        """Build the sparse voxel feature tensor consumed by encoder/decoder.

        Training flow at this level is deliberately explicit:

            RGB-D batch -> observations -> voxel features -> SparseTensor
              -> encoder -> decoder -> Gaussian rendering and losses

        The concrete feature construction mode is selected by
        ``self.voxel_feature_mode``:
        ``sampler`` and ``shuffle`` use depth-point source pixels.
        """
        if x_image_intrinsic is None:
            raise RuntimeError("x_image_intrinsic is required for V2 sparse input construction")
        self._set_scene_spatial_size(x_ref_image, x_image_size)
        if x_c2w is None or x_ref_view_idx is None:
            raise RuntimeError(
                "x_c2w and x_ref_view_idx are required so feature/render views "
                "include the base image"
            )
        if torch.is_tensor(x_c2w):
            if x_c2w.dim() != 4:
                raise RuntimeError(f"x_c2w must be [B,V,4,4], got {tuple(x_c2w.shape)}")
            identity = torch.eye(4, dtype=x_c2w.dtype, device=x_c2w.device)
            for batch_idx, ref_value in enumerate(x_ref_view_idx.reshape(-1)):
                ref_idx = int(ref_value.detach().cpu())
                if not 0 <= ref_idx < x_c2w.shape[1]:
                    raise RuntimeError(
                        f"x_ref_view_idx={ref_idx} outside view_count={x_c2w.shape[1]}"
                    )
                if not torch.allclose(x_c2w[batch_idx, ref_idx], identity, atol=1e-4, rtol=0.0):
                    max_error = float(
                        (x_c2w[batch_idx, ref_idx] - identity).abs().max().detach().cpu()
                    )
                    raise RuntimeError(
                        "Reference/base view pose must be identity, but "
                        f"batch={batch_idx} view={ref_idx} max_err={max_error}"
                    )
        plane_intrinsics = self.camera_utils.intrinsics_as_tensor(
            x_intrinsic,
            x_ref_image.shape[0],
            device=pcd.device,
        )
        observations = self.point_sampler(
            pcd=pcd.float(),
            frustum_mask=frustum_mask.bool(),
            pcd_conf=pcd_conf.float(),
            voxel_coords=None,
            images=x_ref_image,
            c2ws=x_c2w,
            plane_intrinsics=plane_intrinsics,
            ref_view_indices=x_ref_view_idx.reshape(-1),
            feature_view_indices=torch.arange(
                x_ref_image.shape[1], device=pcd.device, dtype=torch.long
            )[None].expand(x_ref_image.shape[0], -1),
            image_intrinsics=x_image_intrinsic,
            multiview_feature_maps=x_multiview_feature,
        )
        context_fusion = self.training_models.get(
            "context_feature_residual",
            self.models.get("context_feature_residual", None),
        )
        if (observations.multiview_features is None) != (context_fusion is None):
            raise RuntimeError(
                "x_multiview_feature and models.context_feature_residual must "
                "either both be provided or both be absent"
            )
        if context_fusion is not None and self.use_voxel_level_dino_fusion:
            raise RuntimeError(
                "context_feature_residual belongs to point-level visual fusion; "
                "voxel-level DINO fusion is not supported with this feature"
            )
        if self.use_voxel_mean_base_color:
            if observations.source_rgb is None:
                raise RuntimeError("voxel mean base color requires source RGB observations")
            voxel_rgb = aggregate_voxel_observations(
                observations,
                observations.source_rgb.float(),
                average=True,
            )
            voxel_offset = aggregate_voxel_observations(
                observations,
                observations.point_ndc_offset.float(),
                average=True,
                weights=observations.confidence.float().clamp_min(0.0),
            )
            voxel_args = self.point_sampler._voxel_args()
            plane_tables = []
            for batch_idx in range(x_intrinsic.shape[0]):
                plane_tables.append(
                    build_planes_depth(
                        voxel_args,
                        observations.coords.device,
                        x_intrinsic[batch_idx],
                    )
                )
            plane_depths = torch.stack(plane_tables, dim=0)
            plane_sizes = torch.empty_like(plane_depths)
            plane_sizes[:, 0] = plane_depths[:, 1] - plane_depths[:, 0]
            plane_sizes[:, -1] = plane_depths[:, -1] - plane_depths[:, -2]
            plane_sizes[:, 1:-1] = 0.5 * (plane_depths[:, 2:] - plane_depths[:, :-2])
            voxel_batch = observations.coords[:, 0].long()
            voxel_plane = observations.coords[:, 1].long()
            voxel_z = plane_depths[voxel_batch, voxel_plane]
            voxel_size_z = plane_sizes[voxel_batch, voxel_plane]
            base_dc = (voxel_rgb - 0.5) / 0.28209479177387814
            voxel_condition = torch.cat(
                [
                    base_dc,
                    voxel_z.clamp_min(1e-8).log().unsqueeze(-1),
                    voxel_size_z.clamp_min(1e-8).log().unsqueeze(-1),
                    voxel_offset,
                ],
                dim=-1,
            )
            self._voxel_initialization = SimpleNamespace(
                coords=observations.coords,
                rgb=voxel_rgb,
                offset=voxel_offset,
            )
        if self.use_voxel_level_dino_fusion and observations.dino_features is not None:
            voxel_features = self._aggregate_voxel_level_dino_features(observations)
            return sp.SparseTensor(voxel_features.float(), observations.coords)
        point_features = self._build_point_visual_features(observations)
        voxel_features = self._aggregate_point_features(
            observations,
            point_features,
        )
        if self.use_voxel_mean_base_color:
            conditioner = self.training_models.get(
                "voxel_condition", self.models.get("voxel_condition", None)
            )
            if conditioner is None:
                raise RuntimeError("use_voxel_mean_base_color=true requires models.voxel_condition")
            voxel_features = conditioner(voxel_features, voxel_condition)
        sparse = sp.SparseTensor(voxel_features.float(), observations.coords)
        return sparse

    #
    def _aggregate_voxel_level_dino_features(self, obs):
        """Fuse CNN and DINO after each stream has been aggregated per voxel.

        Purpose:
            Implement the existing voxel-level DINO mode without hiding it in
            the regular point-fusion path. CNN observations (plus configured
            extras) and DINO observations are independently reduced from
            ``[P,C]`` to ``[M,C]``; the gated CNN/DINO module then merges the
            two voxel tensors.

        Args:
            obs:
                Raw observations with ``cnn_features [P,Ccnn]``,
                ``dino_features [P,Cdino]``, ``owner/rank [P]`` and
                ``coords [M,4]``.

        Returns:
            Tensor ``[M,Cvoxel]`` aligned with ``obs.coords``.
        """
        cnn_input = (
            obs.cnn_features
            if obs.extra_features is None
            else torch.cat(
                [obs.cnn_features, obs.extra_features.to(obs.cnn_features.dtype)],
                dim=-1,
            )
        )
        voxel_cnn = aggregate_voxel_observations(
            obs,
            cnn_input,
            fusion=self.training_models.get("point_fusion", self.models.get("point_fusion", None)),
            fusion_name="point_fusion",
            average=self.use_average_voxel_feature,
        )
        voxel_dino = aggregate_voxel_observations(
            obs,
            obs.dino_features,
            fusion=self.training_models.get(
                "point_fusion_dino", self.models.get("point_fusion_dino", None)
            ),
            fusion_name="point_fusion_dino",
            average=self.use_average_voxel_feature,
        )
        fusion = self.training_models.get(
            "cnn_dino_fusion", self.models.get("cnn_dino_fusion", None)
        )
        if fusion is None:
            raise RuntimeError("Voxel-level DINO fusion requires models.cnn_dino_fusion")
        fusion_module = fusion.module if hasattr(fusion, "module") else fusion
        self.logger_and_check.check_cnn_dino_fusion_channels(fusion_module, voxel_cnn, voxel_dino)
        self.logger_and_check.log_cnn_dino_fusion_stats(
            fusion_module,
            voxel_cnn,
            voxel_dino,
            tag="cnn_dino_fusion_voxel",
        )
        return fusion(voxel_cnn, voxel_dino)

    def _build_point_visual_features(self, obs):
        """Build the flat feature vector attached to every retained observation.

        Purpose:
            Apply the optional point-level CNN/DINO gate and concatenate the
            configured auxiliary observation channels.  This function does not
            group points by voxel, run the configured multi-view fusion, or construct a SparseTensor.

        Args:
            obs:
                Raw output from ``DepthPointVoxelFeatureSampler`` or
                ``DepthPointVoxelShuffleFeatureSampler``. ``cnn_features`` has shape
                ``[P,Ccnn]``; ``dino_features`` and ``extra_features`` are
                either flat tensors with the same leading ``P`` or ``None``.
        Returns:
            Tensor ``[P,Cpoint]`` containing one feature vector per retained
            point/observation.  ``P`` is not the voxel count; ownership remains
            described by ``obs.owner`` and ``obs.rank``.
        """
        if obs.dino_features is not None:
            fusion = self.training_models.get(
                "cnn_dino_fusion", self.models.get("cnn_dino_fusion", None)
            )
            if fusion is None:
                raise RuntimeError("use_dino_point_feature=true requires models.cnn_dino_fusion")
            fusion_module = fusion.module if hasattr(fusion, "module") else fusion
            self.logger_and_check.check_cnn_dino_fusion_channels(
                fusion_module,
                obs.cnn_features,
                obs.dino_features,
            )
            self.logger_and_check.log_cnn_dino_fusion_stats(
                fusion_module,
                obs.cnn_features,
                obs.dino_features,
                tag="cnn_dino_fusion_point",
            )
            visual_features = fusion(obs.cnn_features, obs.dino_features)
        else:
            visual_features = obs.cnn_features

        context_fusion = self.training_models.get(
            "context_feature_residual",
            self.models.get("context_feature_residual", None),
        )
        if context_fusion is not None:
            visual_features = context_fusion(
                visual_features,
                obs.multiview_features,
            )

        point_features = (
            visual_features
            if obs.extra_features is None
            else torch.cat(
                [visual_features, obs.extra_features.to(visual_features.dtype)],
                dim=-1,
            )
        )
        return point_features

    def _aggregate_point_features(self, obs, point_features):
        """Aggregate flat point observations into one feature per active voxel.

        Purpose:
            Make multi-view feature fusion explicit in the trainer. ``owner`` and ``rank``
            first arrange the flat observations into a padded
            ``[M,Pmax,Cpoint]`` tensor plus ``[M,Pmax]`` validity mask.  The
            configured fusion module then reduces its point
            dimension and returns one encoder input feature for every voxel.

        Args:
            obs:
                Raw observation container. ``coords`` is ``[M,4]`` in
                ``[batch,plane,row,col]`` order, ``owner/rank`` are ``[P]``,
                and ``max_points_per_voxel`` is ``Pmax``.
            point_features:
                Tensor ``[P,Cpoint]`` returned by
                :meth:`_build_point_visual_features`.
        Returns:
            Tensor ``[M,Cvoxel]`` aligned row-for-row with ``obs.coords``.
            SparseTensor construction intentionally remains visible at the
            caller so the main data flow reads observations -> voxel fusion ->
            SparseTensor -> encoder -> decoder.
        """
        fusion = self.training_models.get("point_fusion", self.models.get("point_fusion", None))
        if self.use_average_voxel_feature:
            mean_features = aggregate_voxel_observations(
                obs,
                point_features,
                average=True,
            )
            return fusion(mean_features)
        return aggregate_voxel_observations(
            obs,
            point_features,
            fusion=fusion,
            fusion_name="point_fusion",
            average=False,
        )

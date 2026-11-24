"""Independent high-resolution Gaussian refinement trainer.

The trainer intentionally inherits only :class:`BasicTrainer`.  Network A is
frozen and supplies its final decoder feature for every occupied frustum
voxel.  A separate high-resolution image branch samples the *same retained
depth points*, aggregates them back to those voxels, refines the frozen
feature, and predicts one replacement Gaussian per voxel.

Main data flow::

    dataset batch
      -> frozen Network-A point observations and sparse input
      -> frozen encoder + decoder.forward_features()       [N, 192]
      -> high-res local/context maps sampled at source points
      -> point fusion [T, 192] -> owner scatter mean        [N, 192]
      -> HighResolutionVoxelRefiner                         [N, 192]
      -> copied trainable Gaussian head                     [N, 59]
      -> FG_Composer -> high-resolution render -> masked loss

No method or runtime state is inherited from either V2 main trainer or the
Gaussian split trainer.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import traceback
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from gsplat import rasterization as gsplat_rasterization
from torchvision.utils import save_image

from ...datasets.frustumGS.frustum_depth2voxel_dataset_test import (
    FrustumDepth2Voxel2KTestDataset,
)
from ...datasets.frustumGS.frustum_depth2voxel_dataset_basic import (
    erode_render_masks,
)
from ...models.multiviewfusion import scatter_mean_by_owner
from ...modules import sparse as sp
from ...representations.frustumgs import FGModel, FG_Composer
from ...representations.frustumgs.voxel_geometry import build_planes_depth
from ...utils.data_utils import recursive_to_device
from ...utils.loss_utils import lpips, ssim
from ..basic import BasicTrainer
from ..camera_utils import CameraUtils
from ..utils import model_params_to_master_params
from .construct_featured_voxel import (
    DepthPointVoxelFeatureSampler,
    FrustumDinoFeatureBackend,
    FrustumMobileNetFeatureBackend,
    HighResolutionFeatureBackend,
    SourcePointFeatureSampler,
    filter_observations_by_voxel_mask,
)
from .checker_utils import LoggerAndCheck
from .loss_utils import LossEngine


class Gaussian2KValidator:
    """在两个固定DL3DV协议上周期验证独立高分辨率Trainer。"""

    def __init__(
        self,
        trainer,
        *,
        protocols,
        scene_count,
        seed,
        mask_erosion_pixels,
        border_crop_pixels,
        save_previews,
    ):
        self.trainer = trainer
        self.interval = int(trainer.validation_interval)
        self.scene_count = int(scene_count)
        self.seed = int(seed)
        self.mask_erosion_pixels = int(mask_erosion_pixels)
        self.border_crop_pixels = int(border_crop_pixels)
        self.save_previews = bool(save_previews)
        self.suites = {}
        if not trainer.is_master or self.interval <= 0:
            return
        preprocess_args = self._clone_preprocess_args(trainer.dataset)
        for suite_name, protocol_path in dict(protocols or {}).items():
            dataset = FrustumDepth2Voxel2KTestDataset(
                protocol_path,
                preprocess_args=preprocess_args,
                strict=True,
            )
            count = min(self.scene_count, len(dataset))
            rng = random.Random(f"{self.seed}:{suite_name}")
            indices = sorted(rng.sample(range(len(dataset)), count))
            self.suites[str(suite_name)] = (dataset, indices)
        selection_path = Path(trainer.output_dir) / "highres_validation_scenes.json"
        selection_path.write_text(
            json.dumps(
                {
                    name: [dataset.evaluation_records[index].scene_id for index in indices]
                    for name, (dataset, indices) in self.suites.items()
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

    @staticmethod
    def _clone_preprocess_args(dataset):
        preprocessor = dataset.preprocessors["dl3dv_selected_2k"]
        resplat_args = dict(dataset.resplat_depth_args)
        resplat_args["num_views"] = dataset.resplat_depth_num_views
        return {
            "max_image_side": dataset.max_image_side,
            "image_2k_max_side": dataset.image_2k_max_side,
            "plane_downsample": dataset.plane_downsample,
            "center_crop_size": dataset.center_crop_size,
            "depth_downsample": dataset.depth_downsample,
            "depth_edge_rtol": dataset.depth_edge_rtol,
            "min_image_short_side": 0,
            "estimate_loads": False,
            "resplat_depth_args": resplat_args,
            "resplat_depth_edge_rtol": dataset.resplat_depth_edge_rtol,
            "resplat_depth_edge_normal_degrees": (
                dataset.resplat_depth_edge_normal_degrees
            ),
            "resplat_depth_edge_kernel_size": dataset.resplat_depth_edge_kernel_size,
            "resplat_depth_edge_canny_low": dataset.resplat_depth_edge_canny_low,
            "resplat_depth_edge_canny_high": dataset.resplat_depth_edge_canny_high,
            "resplat_depth_edge_canny_dilation_pixels": (
                dataset.resplat_depth_edge_canny_dilation_pixels
            ),
            "render_mask_erosion_pixels": 0,
            "scene_scale_ratio": dataset.scene_scale_ratio,
            "dataset_preprocess_args": {
                "dl3dv_selected_2k": {
                    "image_2k_allow_images4_fallback": (
                        preprocessor.image_2k_allow_images4_fallback
                    ),
                    "target_equals_context": False,
                }
            },
        }

    @staticmethod
    def _single_string(value):
        while isinstance(value, (list, tuple)) and len(value) == 1:
            value = value[0]
        return str(value)

    @staticmethod
    def _frame_names(value):
        if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(
            value[0], (list, tuple)
        ):
            value = value[0]
        return [str(name) for name in value]

    def _metric_mask(self, mask, height, width):
        mask = erode_render_masks(mask.bool(), self.mask_erosion_pixels)
        if self.border_crop_pixels:
            border = self.border_crop_pixels
            if 2 * border >= height or 2 * border >= width:
                raise RuntimeError(
                    f"validation border {border} is invalid for {height}x{width}"
                )
            border_mask = torch.zeros_like(mask)
            border_mask[..., border : height - border, border : width - border] = True
            mask = mask & border_mask
        return mask

    def _render_split(
        self,
        *,
        split,
        images,
        intrinsics,
        c2ws,
        masks,
        frame_names,
        frustum_w2c,
        scene_id,
        preview_dir,
    ):
        trainer = self.trainer
        view_count = int(images.shape[1])
        height, width = map(int, images.shape[-2:])
        intrinsics = trainer.camera_utils.view_intrinsics_as_tensor(
            intrinsics, 1, view_count, device=trainer.device
        )[0]
        c2ws = trainer.camera_utils.view_poses_as_tensor(
            c2ws, 1, view_count, device=trainer.device
        )[0]
        records = []
        for view_idx in range(view_count):
            prediction = trainer._render_highres_view(
                frustum_w2c @ c2ws[view_idx],
                intrinsics[view_idx],
                height,
                width,
            ).image.float()
            reference = trainer.loss_engine.prepare_highres_reference(
                images[0, view_idx], prediction
            ).float()
            mask = self._metric_mask(masks[0, view_idx], height, width).to(
                device=prediction.device
            )
            valid_pixels = int(mask.sum().item())
            if valid_pixels == 0:
                continue
            masked_prediction, masked_reference, metric_mask = (
                trainer.loss_engine.mask_render_pair(
                    prediction, reference, mask
                )
            )
            mse = (
                (prediction - reference).square() * metric_mask
            ).sum() / (metric_mask.sum() * prediction.shape[0]).clamp_min(1.0)
            border = self.border_crop_pixels
            if border:
                compared_prediction = masked_prediction[
                    :, border : height - border, border : width - border
                ]
                compared_reference = masked_reference[
                    :, border : height - border, border : width - border
                ]
            else:
                compared_prediction = masked_prediction
                compared_reference = masked_reference
            record = {
                "scene_id": scene_id,
                "split": split,
                "frame_name": frame_names[view_idx],
                "mask_pixels": valid_pixels,
                "mse": float(mse.cpu()),
                "psnr": float((-10.0 * torch.log10(mse.clamp_min(1e-12))).cpu()),
                "ssim": float(
                    ssim(compared_prediction[None], compared_reference[None]).cpu()
                ),
                "lpips": float(
                    lpips(compared_prediction[None], compared_reference[None]).cpu()
                ),
            }
            records.append(record)
            if self.save_previews and view_idx == 0:
                error = (
                    (prediction - reference).abs() * metric_mask * 4.0
                ).clamp(0.0, 1.0)
                preview_dir.mkdir(parents=True, exist_ok=True)
                save_image(
                    torch.cat([masked_reference, masked_prediction, error], dim=-1).cpu(),
                    preview_dir / f"{scene_id}_{split}.png",
                )
        return records

    @staticmethod
    def _aggregate(records):
        by_scene = defaultdict(list)
        for record in records:
            by_scene[record["scene_id"]].append(record)
        scenes = []
        for scene_id, rows in by_scene.items():
            pixels = sum(row["mask_pixels"] for row in rows)
            if pixels <= 0:
                continue
            mse = sum(row["mse"] * row["mask_pixels"] for row in rows) / pixels
            scenes.append(
                {
                    "scene_id": scene_id,
                    "psnr": -10.0 * math.log10(max(mse, 1e-12)),
                    "ssim": sum(
                        row["ssim"] * row["mask_pixels"] for row in rows
                    ) / pixels,
                    "lpips": sum(
                        row["lpips"] * row["mask_pixels"] for row in rows
                    ) / pixels,
                }
            )
        return {
            "scene_count": len(scenes),
            **{
                metric: (
                    None
                    if not scenes
                    else sum(scene[metric] for scene in scenes) / len(scenes)
                )
                for metric in ("psnr", "ssim", "lpips")
            },
        }

    @staticmethod
    def _clear_gaussians(model, device):
        model._xyz = torch.empty((0, 3), device=device)
        model._features_dc = torch.empty((0, 1, 3), device=device)
        model._features_rest = torch.empty((0, 15, 3), device=device)
        model._opacity = torch.empty((0, 1), device=device)
        model._scaling = torch.empty((0, 3), device=device)
        model._rotation = torch.empty((0, 4), device=device)
        model._covariance_precomp = None

    @torch.no_grad()
    def _run_suite(self, suite_name, dataset, indices, step_root):
        trainer = self.trainer
        # Validation and training must share one ReSplat model on rank 0.
        dataset.resplat_depth_provider = trainer.dataset._get_resplat_depth_provider()
        suite_root = step_root / suite_name
        records = []
        for index in indices:
            item = dataset[index]
            batch = dataset.collate_fn([item], split_size=None)
            batch = batch[0] if isinstance(batch, list) else batch
            batch = recursive_to_device(batch, trainer.device)
            scene_id = self._single_string(batch["x_scene_id"])
            prediction = trainer._forward_refined_gaussians(batch)
            features, coords = trainer._compose_scene_gaussians(prediction, 0)
            trainer.fg_model.load_planes2gs(
                features,
                coords,
                sh_degree=3,
                scales_are_ndc=trainer.render_scales_are_ndc,
            )
            _, valid = trainer.fg_model.filter_invalid_gaussians_()
            if valid == 0:
                raise RuntimeError(f"validation scene has no Gaussian: {scene_id}")
            base_idx = int(batch["x_ref_view_idx"].reshape(-1)[0].item())
            frustum_w2c = torch.linalg.inv(batch["x_c2w"][0, base_idx])
            records.extend(
                self._render_split(
                    split="source",
                    images=batch["x_2k_ref_image"],
                    intrinsics=batch["x_2k_image_intrinsic"],
                    c2ws=batch["x_c2w"],
                    masks=batch["x_source_evaluation_mask"],
                    frame_names=self._frame_names(batch["x_source_frame_names"]),
                    frustum_w2c=frustum_w2c,
                    scene_id=scene_id,
                    preview_dir=suite_root / "previews",
                )
            )
            records.extend(
                self._render_split(
                    split="target",
                    images=batch["x_2k_target_ref_image"],
                    intrinsics=batch["x_2k_target_image_intrinsic"],
                    c2ws=batch["x_target_c2w"],
                    masks=batch["x_target_evaluation_mask"],
                    frame_names=self._frame_names(batch["x_target_frame_names"]),
                    frustum_w2c=frustum_w2c,
                    scene_id=scene_id,
                    preview_dir=suite_root / "previews",
                )
            )
            self._clear_gaussians(trainer.fg_model, trainer.device)
        suite_root.mkdir(parents=True, exist_ok=True)
        with (suite_root / "per_frame.jsonl").open("w", encoding="utf-8") as file:
            for record in records:
                file.write(json.dumps(record, sort_keys=True) + "\n")
        summary = {
            "step": trainer.step,
            "protocol": str(dataset.protocol_path),
            "mask_erosion_pixels": self.mask_erosion_pixels,
            "border_crop_pixels": self.border_crop_pixels,
            "all": self._aggregate(records),
            "source": self._aggregate(
                [record for record in records if record["split"] == "source"]
            ),
            "target": self._aggregate(
                [record for record in records if record["split"] == "target"]
            ),
        }
        (suite_root / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
        )
        for split in ("all", "source", "target"):
            for metric in ("psnr", "ssim", "lpips"):
                value = summary[split][metric]
                if value is not None:
                    trainer.writer.add_scalar(
                        f"validation/{suite_name}/{split}/{metric}",
                        value,
                        trainer.step,
                    )
        trainer.writer.flush()
        print(
            f"[highres-validation:{suite_name}] step={trainer.step} "
            f"scenes={summary['all']['scene_count']} "
            f"PSNR={summary['all']['psnr']:.4f} "
            f"SSIM={summary['all']['ssim']:.4f} "
            f"LPIPS={summary['all']['lpips']:.4f}",
            flush=True,
        )

    def maybe_run(self):
        trainer = self.trainer
        if self.interval <= 0 or trainer.step <= 0 or trainer.step % self.interval:
            return
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
        if trainer.is_master:
            wrapped_models = trainer.training_models
            modes = {name: model.training for name, model in trainer.models.items()}
            training_sample_interval = trainer.i_sample
            trainer.training_models = trainer.models
            trainer.i_sample = 0
            for model in trainer.models.values():
                model.eval()
            try:
                step_root = (
                    Path(trainer.output_dir)
                    / "highres_validation"
                    / f"step_{trainer.step:07d}"
                )
                for suite_name, (dataset, indices) in self.suites.items():
                    self._run_suite(suite_name, dataset, indices, step_root)
            except Exception:
                print("[highres-validation] failed; training will continue", flush=True)
                traceback.print_exc()
            finally:
                trainer.training_models = wrapped_models
                trainer.i_sample = training_sample_interval
                for name, model in trainer.models.items():
                    model.train(modes[name])
                torch.cuda.empty_cache()
        if dist.is_available() and dist.is_initialized():
            dist.barrier()


class Gaussian2KRefinerTrainer(BasicTrainer):
    """Freeze Network A and train a high-resolution voxel residual branch.

    Required frozen Network-A model keys:
        ``cnn_feature``, ``dino_feature``, ``cnn_dino_fusion``,
        ``point_fusion``, ``voxel_condition``,
        ``encoder``, ``decoder``.

    ``context_feature_residual`` is required only when
    ``use_multiview_feature=True``.

    Required high-resolution model keys:
        ``highres_local_feature`` (trainable 64-D local CNN),
        ``highres_context_feature`` (frozen 80-D MobileNet context),
        ``highres_point_fusion`` (64+80 -> 192),
        ``highres_voxel_refiner`` (192-D sparse residual adapter), and
        ``highres_gaussian_head`` (trainable 192 -> 59 * H head).
    """

    _NETWORK_A_KEYS = (
        "cnn_feature",
        "dino_feature",
        "cnn_dino_fusion",
        "point_fusion",
        "voxel_condition",
        "encoder",
        "decoder",
    )
    _HIGHRES_KEYS = (
        "highres_local_feature",
        "highres_context_feature",
        "highres_point_fusion",
        "highres_voxel_refiner",
        "highres_gaussian_head",
    )
    _TRAINABLE_KEYS = (
        "highres_local_feature",
        "highres_point_fusion",
        "highres_voxel_refiner",
        "highres_gaussian_head",
    )
    _SNAPSHOT_VIDEO_FPS = 24

    def __init__(
        self,
        models,
        dataset,
        *,
        first_level_scale,
        num_plane,
        first_level_num_plane,
        far_scale,
        delta_M=0,
        near_scale=1.0,
        plane_sampling_mode="hybrid_uniform_disparity",
        frustum_plane_resolution="full",
        voxel_center_offset=0.0,
        pointfusion_max_points_per_voxel=10,
        point_conf_threshold=0.0,
        use_multiview_feature=True,
        highres_view_chunk_size=1,
        highres_use_confidence_weight=False,
        network_a_min_opacity=0.0,
        render_mse_weight=1.0,
        render_lpips_weight=0.05,
        render_ssim_weight=0.0,
        render_high_freq_weight=0.0,
        high_freq_edge_boost=4.0,
        high_freq_edge_threshold=0.05,
        render_preview_views=3,
        render_scales_are_ndc=True,
        render_preview_interval=50,
        render_preview_long_side=960,
        render_preview_filename="highres_output.png",
        gaussian_head_lr_scale=0.25,
        pixel_coverage=1.0,
        axial_scale_ratio=1.0,
        axial_scale_mode="lateral_geomean",
        axial_scale_first_interval_ratio=0.2,
        min_scale_resize=0.0,
        max_scale_resize=12.0,
        scale_factor_mode="bounded_sigmoid",
        position_offset_range=1.0,
        opacity_mode="layered_base_delta",
        validation_interval=0,
        validation_protocols=None,
        validation_scene_count=6,
        validation_seed=0,
        validation_mask_erosion_pixels=60,
        validation_border_crop_pixels=30,
        validation_save_previews=True,
        **kwargs,
    ):
        self.use_multiview_feature = bool(use_multiview_feature)
        required = set(self._NETWORK_A_KEYS) | set(self._HIGHRES_KEYS)
        if self.use_multiview_feature:
            required.add("context_feature_residual")
        missing = sorted(required - set(models))
        if missing:
            raise RuntimeError(
                "Gaussian2KRefinerTrainer missing models: "
                f"{missing}"
            )

        # Freeze first, before BasicTrainer constructs DDP and optimizer state.
        for model in models.values():
            model.requires_grad_(False)
            model.eval()
        for name in self._TRAINABLE_KEYS:
            models[name].requires_grad_(True)
            models[name].train()
        models["highres_context_feature"].eval()

        self.num_plane = int(num_plane)
        self.first_level_num_plane = int(first_level_num_plane)
        self.first_level_scale = float(first_level_scale)
        self.far_scale = float(far_scale)
        self.delta_M = int(delta_M)
        self.near_scale = float(near_scale)
        self.plane_sampling_mode = str(plane_sampling_mode).lower()
        self.frustum_plane_resolution = str(frustum_plane_resolution).lower()
        if self.frustum_plane_resolution not in {"quarter", "half", "full"}:
            raise ValueError(
                "frustum_plane_resolution must be quarter, half or full"
            )
        self.voxel_center_offset = float(voxel_center_offset)
        self.pointfusion_max_points_per_voxel = int(
            pointfusion_max_points_per_voxel
        )
        self.point_conf_threshold = float(point_conf_threshold)
        # Keep the frozen Network-A point protocol identical to its training
        # configuration: RGB(3), view direction(3), local offset(3), confidence(1).
        self.use_plucker_ray = False
        self.plucker_include_input = True
        self.plucker_num_freqs = 0
        self.use_view_dir_feature = False
        self.view_dir_include_input = True
        self.view_dir_num_freqs = 0
        self.highres_view_chunk_size = int(highres_view_chunk_size)
        self.highres_use_confidence_weight = bool(
            highres_use_confidence_weight
        )
        self.network_a_min_opacity = float(network_a_min_opacity)
        if not 0.0 <= self.network_a_min_opacity < 1.0:
            raise ValueError("network_a_min_opacity must be in [0,1)")
        self.render_mse_weight = float(render_mse_weight)
        self.render_lpips_weight = float(render_lpips_weight)
        self.render_ssim_weight = float(render_ssim_weight)
        self.render_high_freq_weight = float(render_high_freq_weight)
        self.high_freq_edge_boost = float(high_freq_edge_boost)
        self.high_freq_edge_threshold = float(high_freq_edge_threshold)
        self.render_preview_views = int(render_preview_views)
        self.render_scales_are_ndc = bool(render_scales_are_ndc)
        self.render_preview_interval = int(render_preview_interval)
        self.render_preview_long_side = int(render_preview_long_side)
        self.render_preview_filename = str(render_preview_filename)
        self.gaussian_head_lr_scale = float(gaussian_head_lr_scale)
        self.validation_interval = int(validation_interval)
        if min(
            self.render_mse_weight,
            self.render_lpips_weight,
            self.render_ssim_weight,
            self.render_high_freq_weight,
            self.high_freq_edge_boost,
        ) < 0:
            raise ValueError("render loss weights must be non-negative")
        if self.high_freq_edge_threshold <= 0:
            raise ValueError("high_freq_edge_threshold must be positive")
        if self.render_preview_views <= 0:
            raise ValueError("render_preview_views must be positive")
        if not 0 < self.gaussian_head_lr_scale <= 1:
            raise ValueError("gaussian_head_lr_scale must be in (0, 1]")
        self.plane_h = self.plane_w = None
        self.image_h = self.image_w = None
        self._last_preview = None
        self._last_model_a_preview = None
        self._last_resolution_comparison = None
        self._last_child_preview = None
        self._pending_snapshot_video = None

        # Copy the frozen decoder head only when the new head has no explicit
        # checkpoint.  This also covers loading an old experiment directory
        # that predates the new model key.
        load_dir = kwargs.get("load_dir")
        load_step = kwargs.get("step")
        finetune_ckpt = kwargs.get("finetune_ckpt") or {}
        configured_head = models["highres_gaussian_head"]
        preserve_head_initialization = (
            getattr(configured_head, "initialization_mode", "network_a")
            == "960p_residual"
        )
        resume_head = (
            load_dir is not None
            and load_step is not None
            and os.path.isfile(
                os.path.join(
                    load_dir,
                    "ckpts",
                    f"highres_gaussian_head_step{int(load_step):07d}.pt",
                )
            )
        )
        self._copy_head_after_load = not (
            resume_head
            or "highres_gaussian_head" in finetune_ckpt
            or preserve_head_initialization
            or getattr(models["highres_gaussian_head"], "_loaded_from_checkpoint", False)
        )

        super().__init__(models, dataset, **kwargs)
        if not self.inference_only and self._copy_head_after_load:
            self._initialize_gaussian_head_from_network_a()

        # Utilities below contain no trainable state.
        self.cnn_feature_backend = FrustumMobileNetFeatureBackend(
            plane_w=None,
            plane_h=None,
            image_w=None,
            image_h=None,
            dino_input_w=1,
            dino_input_h=1,
            dino_patch_size=1,
            dino_upsample_to_plane=False,
            dino_amp=True,
            dino_feature_dtype="float16",
            feature_model=self.models["cnn_feature"],
            train_feature_model=False,
        )
        self.dino_feature_backend = FrustumDinoFeatureBackend(
            plane_w=None,
            plane_h=None,
            image_w=None,
            image_h=None,
            dino_input_w=14,
            dino_input_h=14,
            dino_patch_size=14,
            dino_upsample_to_plane=False,
            dino_amp=True,
            dino_feature_dtype="float16",
            feature_model=self.models["dino_feature"],
            train_feature_model=False,
        )
        self.use_dino_point_feature = True
        self.dino_point_upsample_to_plane = False
        self.point_sampler = DepthPointVoxelFeatureSampler(
            self,
            max_points_per_voxel=self.pointfusion_max_points_per_voxel,
            point_conf_threshold=self.point_conf_threshold,
        )

        local_backend = HighResolutionFeatureBackend(
            self.training_models["highres_local_feature"],
            view_chunk_size=self.highres_view_chunk_size,
            amp=True,
            feature_dtype="float16",
            normalization="zero_one",
            train_feature_model=True,
            expected_feature_channels=64,
        )
        context_backend = HighResolutionFeatureBackend(
            self.models["highres_context_feature"],
            view_chunk_size=self.highres_view_chunk_size,
            amp=True,
            feature_dtype="float16",
            normalization="imagenet",
            train_feature_model=False,
            expected_feature_channels=80,
        )
        self.highres_backends = (local_backend, context_backend)
        self.highres_sampler = SourcePointFeatureSampler(
            local_backend=local_backend,
            context_backend=context_backend,
        )

        self.fg_model = FGModel(
            K_frustum_x=0,
            K_frustum_y=0,
            plane_w=None,
            plane_h=None,
            num_plane=self.num_plane,
            first_level_num_plane=self.first_level_num_plane,
            first_level_scale=self.first_level_scale,
            delta_M=self.delta_M,
            far_scale=self.far_scale,
            plane_sampling_mode=self.plane_sampling_mode,
            pixel_coverage=float(pixel_coverage),
            axial_scale_ratio=float(axial_scale_ratio),
            axial_scale_mode=str(axial_scale_mode),
            axial_scale_first_interval_ratio=float(
                axial_scale_first_interval_ratio
            ),
            min_scale_resize=float(min_scale_resize),
            max_scale_resize=float(max_scale_resize),
            scale_factor_mode=str(scale_factor_mode),
            position_offset_range=float(position_offset_range),
            opacity_mode=str(opacity_mode),
        )
        self.composer = FG_Composer(self.fg_model)
        self.camera_utils = CameraUtils(
            plane_w=None,
            plane_h=None,
            image_w=None,
            image_h=None,
        )
        self.loss_engine = LossEngine(self)
        self.logger_and_check = LoggerAndCheck(self)
        self.validator = None
        if not self.inference_only:
            self.validator = Gaussian2KValidator(
                self,
                protocols=validation_protocols,
                scene_count=validation_scene_count,
                seed=validation_seed,
                mask_erosion_pixels=validation_mask_erosion_pixels,
                border_crop_pixels=validation_border_crop_pixels,
                save_previews=validation_save_previews,
            )

    def maybe_run_validation(self):
        """每隔固定 step 在固定的 high-resolution scene 子集上验证。"""
        if self.validator is not None:
            self.validator.maybe_run()

    @staticmethod
    def _module(model):
        """去掉 DDP 包装，访问模型本体公开的结构接口。"""
        while hasattr(model, "module"):
            model = model.module
        return model

    def init_models_and_more(self, **kwargs):
        """Use BasicTrainer state and apply an exact head update multiplier.

        ``inflat_all`` stores all trainable parameters in one flat FP32 tensor,
        so it cannot express a native optimizer parameter group.  Optimizer
        pre/post hooks scale the head's *actual update* instead; for AdamW this
        is exactly equivalent to using ``base_lr * gaussian_head_lr_scale``.
        AMP/non-mixed modes use the same mechanism, keeping checkpoint group
        layout identical to BasicTrainer.
        """
        super().init_models_and_more(**kwargs)
        self._install_gaussian_head_update_scale()

    def _install_gaussian_head_update_scale(self):
        """令 copied Gaussian head 的实际 optimizer 更新量缩放为 0.25。"""
        if self.gaussian_head_lr_scale == 1.0:
            return
        head_ids = {
            id(parameter)
            for parameter in self.models["highres_gaussian_head"].parameters()
            if parameter.requires_grad
        }
        if self.mix_precision_mode == "inflat_all":
            slices = []
            offset = 0
            for parameter in self.model_params:
                end = offset + parameter.numel()
                if id(parameter) in head_ids:
                    slices.append(slice(offset, end))
                offset = end

            def before_step(optimizer, args, kw):
                flat = self.master_params[0]
                self._head_before_step = [
                    flat.data[part].clone() for part in slices
                ]

            def after_step(optimizer, args, kw):
                flat = self.master_params[0]
                for part, previous in zip(slices, self._head_before_step):
                    flat.data[part].copy_(
                        previous
                        + self.gaussian_head_lr_scale
                        * (flat.data[part] - previous)
                    )
                self._head_before_step = None
        else:
            head_params = [
                parameter
                for parameter in self.model_params
                if id(parameter) in head_ids
            ]

            def before_step(optimizer, args, kw):
                self._head_before_step = [
                    parameter.data.clone() for parameter in head_params
                ]

            def after_step(optimizer, args, kw):
                for parameter, previous in zip(
                    head_params, self._head_before_step
                ):
                    parameter.data.copy_(
                        previous
                        + self.gaussian_head_lr_scale
                        * (parameter.data - previous)
                    )
                self._head_before_step = None

        self._head_lr_pre_hook = self.optimizer.register_step_pre_hook(
            before_step
        )
        self._head_lr_post_hook = self.optimizer.register_step_post_hook(
            after_step
        )

    @torch.no_grad()
    def _initialize_gaussian_head_from_network_a(self):
        """在 Network-A ckpt 加载后复制其 Gaussian output layer。"""
        decoder = self._module(self.models["decoder"])
        head = self._module(self.models["highres_gaussian_head"])
        if not hasattr(decoder, "output_layer"):
            raise RuntimeError("Network-A decoder has no output_layer to copy")
        head.initialize_from(decoder.output_layer)
        if dist.is_initialized():
            for parameter in head.parameters():
                dist.broadcast(parameter, src=0)
        if self.mix_precision_mode == "inflat_all":
            model_params_to_master_params(self.model_params, self.master_params)
        for ema_params in getattr(self, "ema_params", []):
            if self.mix_precision_mode == "inflat_all":
                model_params_to_master_params(self.model_params, ema_params)
            else:
                for source, target in zip(self.model_params, ema_params):
                    target.data.copy_(source.data)
        if self.is_master:
            print(
                "Initialized highres_gaussian_head from frozen decoder "
                f"(effective LR scale={self.gaussian_head_lr_scale:g}).",
                flush=True,
            )

    def _set_scene_spatial_size(self, lowres_images, highres_images):
        """由真实 batch 同步 low-res plane 与 high-res feature 尺寸。"""
        if lowres_images.ndim != 5 or highres_images.ndim != 5:
            raise RuntimeError("low/high-resolution images must be [B,V,C,H,W]")
        self.image_h, self.image_w = map(int, lowres_images.shape[-2:])
        divisor = {"quarter": 4, "half": 2, "full": 1}[
            self.frustum_plane_resolution
        ]
        if self.image_h % divisor or self.image_w % divisor:
            raise RuntimeError(
                f"image {self.image_h}x{self.image_w} is not divisible by {divisor}"
            )
        self.plane_h = self.image_h // divisor
        self.plane_w = self.image_w // divisor
        self.fg_model.configure_spatial_size(
            plane_h=self.plane_h, plane_w=self.plane_w
        )
        self.composer.configure_spatial_size(
            plane_h=self.plane_h, plane_w=self.plane_w
        )
        self.camera_utils.configure_spatial_size(
            plane_h=self.plane_h,
            plane_w=self.plane_w,
            image_h=self.image_h,
            image_w=self.image_w,
        )
        for backend in (self.cnn_feature_backend, self.dino_feature_backend):
            backend.sync_sizes(
                plane_h=self.plane_h,
                plane_w=self.plane_w,
                image_h=self.image_h,
                image_w=self.image_w,
            )
        high_h, high_w = map(int, highres_images.shape[-2:])
        for backend in self.highres_backends:
            backend.sync_sizes(
                plane_h=self.plane_h,
                plane_w=self.plane_w,
                image_h=high_h,
                image_w=high_w,
            )

    def _plane_intrinsics(self, image_intrinsics, ref_view_indices):
        """将每个场景 base image 的内参缩放到 frustum plane。"""
        batch_size = image_intrinsics.shape[0]
        refs = ref_view_indices.reshape(-1).long()
        if refs.numel() != batch_size:
            raise RuntimeError("one base-view index is required per batch item")
        base = image_intrinsics[
            torch.arange(batch_size, device=image_intrinsics.device), refs
        ].clone()
        base[:, (0, 2)] *= float(self.plane_w) / float(self.image_w)
        base[:, (1, 3)] *= float(self.plane_h) / float(self.image_h)
        return base

    def _voxel_geometry_args(self):
        """显式整理 voxelization 与 plane-depth 共用的几何参数。"""
        return SimpleNamespace(
            plane_h=self.plane_h,
            plane_w=self.plane_w,
            num_plane=self.num_plane,
            near_scale=self.near_scale,
            far_scale=self.far_scale,
            first_level_scale=self.first_level_scale,
            first_level_num_plane=self.first_level_num_plane,
            delta_M=self.delta_M,
            plane_sampling_mode=self.plane_sampling_mode,
            voxel_center_offset=self.voxel_center_offset,
        )

    def _build_network_a_input(self, batch, plane_intrinsics):
        """按主线既有协议构造冻结 Network A 的 sparse voxel 输入。"""
        images = batch["x_ref_image"]
        view_indices = torch.arange(
            images.shape[1], device=images.device, dtype=torch.long
        )[None].expand(images.shape[0], -1)
        observations = self.point_sampler(
            pcd=batch["pcd"].float(),
            frustum_mask=batch["frustum_mask"].bool(),
            pcd_conf=batch["pcd_conf"].float(),
            voxel_coords=None,
            images=images,
            c2ws=batch["x_c2w"],
            plane_intrinsics=plane_intrinsics,
            ref_view_indices=batch["x_ref_view_idx"].reshape(-1),
            feature_view_indices=view_indices,
            image_intrinsics=batch["x_image_intrinsic"],
            multiview_feature_maps=(
                batch["x_multiview_feature"]
                if self.use_multiview_feature
                else None
            ),
        )
        visual = self.models["cnn_dino_fusion"](
            observations.cnn_features, observations.dino_features
        )
        if self.use_multiview_feature:
            visual = self.models["context_feature_residual"](
                visual, observations.multiview_features
            )
        point_features = torch.cat(
            [visual, observations.extra_features.to(visual.dtype)], dim=-1
        )
        if point_features.shape[-1] != 202:
            raise RuntimeError(
                "Network-A point input must be visual(192)+extra(10)=202, "
                f"got {point_features.shape[-1]}"
            )
        point_mean, _ = scatter_mean_by_owner(
            point_features, observations.owner, observations.voxel_count
        )
        voxel_features = self.models["point_fusion"](point_mean)

        voxel_rgb, _ = scatter_mean_by_owner(
            observations.source_rgb.float(),
            observations.owner,
            observations.voxel_count,
        )
        voxel_offset, _ = scatter_mean_by_owner(
            observations.point_ndc_offset.float(),
            observations.owner,
            observations.voxel_count,
            weights=observations.confidence.float().clamp_min(0),
        )
        args = self._voxel_geometry_args()
        plane_depths = torch.stack(
            [
                build_planes_depth(args, observations.coords.device, intrinsic)
                for intrinsic in plane_intrinsics
            ]
        )
        plane_sizes = torch.empty_like(plane_depths)
        plane_sizes[:, 0] = plane_depths[:, 1] - plane_depths[:, 0]
        plane_sizes[:, -1] = plane_depths[:, -1] - plane_depths[:, -2]
        plane_sizes[:, 1:-1] = 0.5 * (
            plane_depths[:, 2:] - plane_depths[:, :-2]
        )
        batch_ids = observations.coords[:, 0].long()
        planes = observations.coords[:, 1].long()
        condition = torch.cat(
            [
                (voxel_rgb - 0.5) / 0.28209479177387814,
                plane_depths[batch_ids, planes].clamp_min(1e-8).log()[:, None],
                plane_sizes[batch_ids, planes].clamp_min(1e-8).log()[:, None],
                voxel_offset,
            ],
            dim=-1,
        )
        voxel_features = self.models["voxel_condition"](
            voxel_features, condition
        )
        sparse_input = sp.SparseTensor(
            voxel_features.float(), observations.coords
        )
        initialization = SimpleNamespace(rgb=voxel_rgb, offset=voxel_offset)
        return sparse_input, observations, initialization

    def _forward_refined_gaussians(self, batch):
        """执行冻结 Network A 与可训练 high-resolution refinement 主链。"""
        self._set_scene_spatial_size(
            batch["x_ref_image"], batch["x_2k_ref_image"]
        )
        plane_intrinsics = self._plane_intrinsics(
            batch["x_image_intrinsic"], batch["x_ref_view_idx"]
        )

        # Network A is a strict frozen boundary.  Only its final decoder
        # feature, sparse coordinates and explicit DC/offset initialization
        # cross into the trainable high-resolution branch.
        with torch.no_grad():
            sparse_input, observations, initialization = (
                self._build_network_a_input(batch, plane_intrinsics)
            )
            latent, _, _ = self.models["encoder"](
                sparse_input, sample_posterior=False, return_raw=True
            )
            decoder_features = self._module(
                self.models["decoder"]
            ).forward_features(latent)
            if decoder_features.feats.shape[-1] != 192:
                raise RuntimeError(
                    "Network-A final decoder feature must be [N,192], got "
                    f"{tuple(decoder_features.feats.shape)}"
                )
            if not torch.equal(decoder_features.coords, observations.coords):
                raise RuntimeError(
                    "Network A changed sparse row order; high-resolution owner "
                    "indices would no longer align"
                )
            decoder_features = decoder_features.replace(
                decoder_features.feats.detach()
            )
            network_a_raw_all = self._module(
                self.models["decoder"]
            ).predict_gaussians(decoder_features)
            network_a_opacity = self.composer.opacity_from_raw(
                network_a_raw_all.feats,
                num_heads=1,
                channels_per_head=14,
            ).squeeze(1)
            voxel_count_before = int(network_a_opacity.numel())
            if self.network_a_min_opacity > 0.0:
                keep_voxel = network_a_opacity >= self.network_a_min_opacity
                voxel_count_after = int(keep_voxel.sum().item())
                if voxel_count_after == 0:
                    raise RuntimeError("Network-A opacity filter removed every voxel")
            else:
                # 阈值为零表示严格关闭过滤：不根据 opacity（包括 NaN）删除
                # 任何 voxel，也不执行 observation/feature 的重建索引。
                keep_voxel = None
                voxel_count_after = voxel_count_before

            snapshot_due = self.i_sample > 0 and (
                (int(self.step) + 1 - self.sample_step_offset)
                % self.i_sample
                == 0
            )
            # Snapshot 仍保留未经裁剪的 Model-A 输出，作为真实低分辨率基线。
            network_a_raw = network_a_raw_all if snapshot_due else None
            network_a_initialization = initialization if snapshot_due else None

            if keep_voxel is not None:
                observations = filter_observations_by_voxel_mask(
                    observations, keep_voxel
                )
                decoder_features = sp.SparseTensor(
                    decoder_features.feats[keep_voxel],
                    decoder_features.coords[keep_voxel],
                )
                initialization = SimpleNamespace(
                    rgb=initialization.rgb[keep_voxel],
                    offset=initialization.offset[keep_voxel],
                )

        highres_observations = self.highres_sampler(
            images=batch["x_2k_ref_image"],
            observations=observations,
        )
        highres_points = self.training_models["highres_point_fusion"](
            highres_observations.local_features,
            highres_observations.context_features,
        )
        weights = (
            highres_observations.confidence.float().clamp_min(0)
            if self.highres_use_confidence_weight
            else None
        )
        highres_voxels, visible = scatter_mean_by_owner(
            highres_points,
            highres_observations.owner,
            highres_observations.voxel_count,
            weights=weights,
        )
        if not bool(visible.all()):
            raise RuntimeError(
                "A Network-A voxel has no retained high-resolution observation"
            )
        refined = self.training_models["highres_voxel_refiner"](
            decoder_features, highres_voxels
        )
        raw = self.training_models["highres_gaussian_head"](refined)
        if raw.feats.shape[-1] % 59 != 0 or not torch.equal(
            raw.coords, observations.coords
        ):
            raise RuntimeError(
                "refined Gaussian output must stay row-aligned and use "
                "59 channels per Gaussian"
            )
        child_stats = self._two_gaussian_difference_stats(raw.feats)
        return SimpleNamespace(
            raw=raw,
            network_a_raw=network_a_raw,
            network_a_initialization=network_a_initialization,
            initialization=initialization,
            plane_intrinsics=plane_intrinsics,
            child_stats=child_stats,
            opacity_filter=SimpleNamespace(
                before=voxel_count_before,
                after=voxel_count_after,
                removed=voxel_count_before - voxel_count_after,
                removed_ratio=(voxel_count_before - voxel_count_after)
                / float(voxel_count_before),
                mean=float(network_a_opacity.mean().item()),
            ),
        )

    def _compose_scene_gaussians(
        self,
        prediction,
        batch_idx,
        raw_gaussians=None,
        initialization=None,
        head_index=None,
    ):
        """加入 base DC/offset，并把每个 voxel 的 H 组参数组合成 Gaussian。"""
        raw_gaussians = prediction.raw if raw_gaussians is None else raw_gaussians
        initialization = (
            prediction.initialization
            if initialization is None
            else initialization
        )
        chosen = raw_gaussians.coords[:, 0].long() == batch_idx
        raw = raw_gaussians.feats[chosen]
        if raw.shape[-1] % 59:
            raise RuntimeError(
                f"Invalid SH-3 Gaussian width {raw.shape[-1]} (expected 59 * H)"
            )
        num_heads = raw.shape[-1] // 59
        rgb = initialization.rgb[chosen].to(raw.dtype)
        base_channels = num_heads * 14
        base = raw[:, :base_channels].reshape(-1, num_heads, 14)
        # 每个 child 都以同一个 voxel mean RGB 为 DC 初始化，再学习独立残差。
        base = torch.cat(
            [
                base[:, :, :3]
                + (rgb[:, None, :] - 0.5) / 0.28209479177387814,
                base[:, :, 3:],
            ],
            dim=-1,
        )
        raw = torch.cat(
            [
                base.reshape(-1, base_channels),
                raw[:, base_channels:],
            ],
            dim=-1,
        )
        self.fg_model.set_scene_plane_geometry(
            prediction.plane_intrinsics[batch_idx]
        )
        features, coords = self.composer.compose_multi_gaussian_feats(
            raw_gaussians.coords[chosen, 1:],
            raw,
            num_heads=num_heads,
            channels_per_head=14,
            sh_degree=3,
            base_offsets=initialization.offset[chosen],
        )
        if head_index is not None:
            head_index = int(head_index)
            if not 0 <= head_index < num_heads:
                raise ValueError(
                    f"head_index={head_index} outside [0,{num_heads})"
                )
            count = raw.shape[0]
            part = slice(head_index * count, (head_index + 1) * count)
            features, coords = features[part], coords[part]
        finite = torch.isfinite(features).all(dim=1) & torch.isfinite(
            coords
        ).all(dim=1)
        if not bool(finite.any()):
            raise RuntimeError("No finite refined Gaussian is available")
        return features[finite], coords[finite]

    @torch.no_grad()
    def _two_gaussian_difference_stats(self, raw):
        """统计两个 child 在可解释 Gaussian 参数空间中的分化程度。"""
        if raw.shape[-1] != 118:
            return {}
        base = raw[:, :28].float().reshape(-1, 2, 14)
        sh = raw[:, 28:].float().reshape(-1, 2, 45)

        position0 = self.composer._xyz_activation(base[:, 0, 11:14])
        position1 = self.composer._xyz_activation(base[:, 1, 11:14])
        position = torch.linalg.vector_norm(position0 - position1, dim=-1)

        unit_scale = torch.ones_like(base[:, :, 4:7])
        scale = self.composer._scale_activation(
            unit_scale,
            base[:, :, 4:7],
            float(self.composer.min_scale_resize),
            float(self.composer.max_scale_resize),
        ).clamp_min(1e-8).log()
        scale_l1 = (scale[:, 0] - scale[:, 1]).abs().mean(dim=-1)

        rotation = F.normalize(base[:, :, 7:11], dim=-1, eps=1e-8)
        rotation_cos = (rotation[:, 0] * rotation[:, 1]).sum(-1).abs()
        rotation_degrees = 2.0 * torch.acos(
            rotation_cos.clamp(0.0, 1.0)
        ) * (180.0 / math.pi)
        opacity = self.composer.opacity_from_raw(
            raw.float(), num_heads=2, channels_per_head=14
        )

        sample = position
        if sample.numel() > 200000:
            stride = math.ceil(sample.numel() / 200000)
            sample = sample[::stride]
        return {
            "child_position_distance_mean": float(position.mean().item()),
            "child_position_distance_p90": float(
                torch.quantile(sample, 0.9).item()
            ),
            "child_log_scale_l1_mean": float(scale_l1.mean().item()),
            "child_rotation_degrees_mean": float(
                rotation_degrees.mean().item()
            ),
            "child_opacity_l1_mean": float(
                (opacity[:, 0] - opacity[:, 1]).abs().mean().item()
            ),
            "child_dc_l1_mean": float(
                (base[:, 0, :3] - base[:, 1, :3]).abs().mean().item()
            ),
            "child_sh_l1_mean": float(
                (sh[:, 0] - sh[:, 1]).abs().mean().item()
            ),
        }

    @staticmethod
    def _unpack_covariance(covariance):
        """把对称 covariance 的 6 个独立元素还原为 3x3 矩阵。"""
        matrix = covariance.new_zeros((covariance.shape[0], 3, 3))
        matrix[:, 0, 0] = covariance[:, 0]
        matrix[:, 0, 1] = matrix[:, 1, 0] = covariance[:, 1]
        matrix[:, 0, 2] = matrix[:, 2, 0] = covariance[:, 2]
        matrix[:, 1, 1] = covariance[:, 3]
        matrix[:, 1, 2] = matrix[:, 2, 1] = covariance[:, 4]
        matrix[:, 2, 2] = covariance[:, 5]
        return matrix

    def _render_highres_view(self, c2frustum, intrinsic, height, width):
        """用完整 fx/fy/cx/cy 在目标高分辨率调用 gsplat。"""
        covariance = self.fg_model.get_covariance_precomp
        if covariance is None:
            covars = None
            quaternions = self.fg_model.get_rotation
            scales = self.fg_model.get_scaling
        else:
            covars = self._unpack_covariance(covariance)
            quaternions = scales = None
        fx, fy, cx, cy = intrinsic.float()
        camera_matrix = torch.eye(
            3, device=intrinsic.device, dtype=torch.float32
        )
        camera_matrix[0, 0], camera_matrix[1, 1] = fx, fy
        camera_matrix[0, 2], camera_matrix[1, 2] = cx, cy
        image, alpha, info = gsplat_rasterization(
            means=self.fg_model.get_xyz,
            quats=quaternions,
            scales=scales,
            opacities=self.fg_model.get_opacity.squeeze(-1),
            colors=self.fg_model.get_features,
            viewmats=torch.linalg.inv(c2frustum.float()).unsqueeze(0),
            Ks=camera_matrix.unsqueeze(0),
            width=int(width),
            height=int(height),
            near_plane=0.01,
            far_plane=500.0,
            radius_clip=0.1,
            sh_degree=int(self.fg_model.active_sh_degree),
            packed=False,
            backgrounds=self.fg_model.get_xyz.new_zeros((1, 3)),
            rasterize_mode="classic",
            covars=covars,
        )
        return SimpleNamespace(
            image=image[0].permute(2, 0, 1).clamp(0.0, 1.0),
            alpha=alpha[0, ..., 0],
            projected=(info["radii"][0].reshape(-1) > 0).sum(),
        )

    @torch.no_grad()
    def _save_snapshot_video(self):
        """用本次snapshot已经生成的Gaussian渲染一段高分辨率轨迹视频。"""
        scene = self._pending_snapshot_video
        self._pending_snapshot_video = None
        if scene is None or not self.is_master:
            return
        cameras, _ = CameraUtils.spiral_cameras(
            scene.c2ws,
            scene.base_index,
        )
        output_dir = Path(self.output_dir) / "samples" / f"step{self.step:07d}"
        output_dir.mkdir(parents=True, exist_ok=True)
        output_path = output_dir / f"spiral_{scene.tag}_step{self.step:07d}.mp4"
        temporary = output_path.with_suffix(".tmp.mp4")
        command = [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
            "-pixel_format", "rgb24", "-video_size",
            f"{scene.width}x{scene.height}", "-framerate",
            str(self._SNAPSHOT_VIDEO_FPS), "-i", "-", "-an", "-c:v",
            "libx264", "-preset", "medium", "-crf", "14", "-pix_fmt",
            "yuv420p", str(temporary),
        ]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        try:
            for camera in cameras:
                frame = self._render_highres_view(
                    camera,
                    scene.intrinsic,
                    scene.height,
                    scene.width,
                ).image
                pixels = (
                    frame.mul(255).byte().permute(1, 2, 0).contiguous().cpu()
                )
                encoder.stdin.write(pixels.numpy().tobytes())
        finally:
            if encoder.stdin is not None:
                encoder.stdin.close()
            return_code = encoder.wait()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg failed with exit code {return_code}")
        temporary.replace(output_path)

    def _masked_preview_pair(self, reference, prediction, mask):
        """用同一张几何 mask 生成某一分辨率的 GT/预测预览。"""
        if mask is None:
            resized_mask = torch.ones_like(prediction[:1], dtype=torch.bool)
        else:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            resized_mask = F.interpolate(
                mask[None].float(),
                size=prediction.shape[-2:],
                mode="nearest",
            )[0] > 0.5
        masked_prediction, masked_reference, resized_mask = (
            self.loss_engine.mask_render_pair(
                prediction,
                reference,
                resized_mask,
            )
        )
        return (
            masked_reference.detach(),
            masked_prediction.detach(),
            resized_mask.detach(),
        )

    def training_losses(self, **batch):
        """渲染 Dataset 选定的全部 target views，并平均 masked loss。"""
        required = (
            "pcd",
            "frustum_mask",
            "pcd_conf",
            "x_ref_image",
            "x_2k_ref_image",
            "x_image_intrinsic",
            "x_c2w",
            "x_ref_view_idx",
            "x_2k_target_ref_image",
            "x_2k_target_image_intrinsic",
            "x_target_c2w",
        )
        missing = [name for name in required if batch.get(name) is None]
        if missing:
            raise RuntimeError(f"High-resolution trainer missing batch keys: {missing}")

        target_images = batch["x_2k_target_ref_image"]
        if target_images.ndim != 5:
            raise RuntimeError("high-resolution targets must be [B,V,3,H,W]")
        target_masks = batch.get("x_2k_target_render_mask")
        local_empty = target_masks is not None and not bool(
            (target_masks > 0).any()
        )
        if self.logger_and_check.should_skip_for_empty_supervision(
            local_empty,
            target_images.device,
            sample_paths=batch.get("x_path"),
        ):
            return {"loss": target_images.new_zeros((), dtype=torch.float32)}, {
                "_skip_optimizer_step": True,
                "skipped_empty_supervision": 1,
            }
        prediction = self._forward_refined_gaussians(batch)
        batch_size, view_count = target_images.shape[:2]
        height, width = map(int, target_images.shape[-2:])
        context_c2w = self.camera_utils.view_poses_as_tensor(
            batch["x_c2w"],
            batch_size,
            batch["x_c2w"].shape[1],
            device=target_images.device,
        )
        target_c2w = self.camera_utils.view_poses_as_tensor(
            batch["x_target_c2w"],
            batch_size,
            view_count,
            device=target_images.device,
        )
        target_intrinsics = self.camera_utils.view_intrinsics_as_tensor(
            batch["x_2k_target_image_intrinsic"],
            batch_size,
            view_count,
            device=target_images.device,
        )
        ref_indices = batch["x_ref_view_idx"].reshape(batch_size, -1)
        total = prediction.raw.feats.new_zeros(())
        mse_total = total.clone()
        ssim_total = total.clone()
        lpips_total = total.clone()
        high_freq_total = total.clone()
        rendered_views = 0
        projected_total = 0
        previews = []
        model_a_previews = []
        child_preview = None
        snapshot_video_scene = None
        for batch_idx in range(batch_size):
            features, coords = self._compose_scene_gaussians(
                prediction, batch_idx
            )
            self.fg_model.load_planes2gs(
                features,
                coords,
                sh_degree=3,
                scales_are_ndc=self.render_scales_are_ndc,
            )
            base_idx = int(ref_indices[batch_idx, 0].item())
            frustum_w2c = torch.linalg.inv(context_c2w[batch_idx, base_idx])
            if (
                self.is_master
                and prediction.network_a_raw is not None
                and batch_idx == 0
            ):
                context_count = context_c2w.shape[1]
                context_intrinsics = self.camera_utils.view_intrinsics_as_tensor(
                    batch["x_2k_image_intrinsic"],
                    batch_size,
                    context_count,
                    device=target_images.device,
                )
                scene_path = batch.get("x_path", "scene")
                while isinstance(scene_path, (list, tuple)):
                    scene_path = scene_path[0]
                snapshot_video_scene = SimpleNamespace(
                    features=features.detach(),
                    coords=coords.detach(),
                    c2ws=context_c2w[batch_idx].detach(),
                    base_index=base_idx,
                    intrinsic=context_intrinsics[batch_idx, base_idx].detach(),
                    height=height,
                    width=width,
                    tag=Path(str(scene_path)).name,
                )
            # 训练视图已经由 Dataset Preprocessor 完整选定。Trainer 不再从
            # target 中二次截取，避免读取了高分辨率图像却不参与监督。
            for view_idx in range(view_count):
                mask = (
                    None
                    if target_masks is None
                    else target_masks[batch_idx, view_idx]
                )
                if mask is not None and not bool((mask > 0).any()):
                    continue
                c2frustum = frustum_w2c @ target_c2w[batch_idx, view_idx]
                render = self._render_highres_view(
                    c2frustum,
                    target_intrinsics[batch_idx, view_idx],
                    height,
                    width,
                )
                terms = self.loss_engine.highres_render_loss(
                    render.image,
                    target_images[batch_idx, view_idx],
                    mask,
                    mse_weight=self.render_mse_weight,
                    lpips_weight=self.render_lpips_weight,
                    ssim_weight=self.render_ssim_weight,
                    high_freq_weight=self.render_high_freq_weight,
                    return_components=True,
                )
                total = total + terms["loss"]
                mse_total = mse_total + terms["mse"]
                ssim_total = ssim_total + terms["ssim"]
                lpips_total = lpips_total + terms["lpips"]
                high_freq_total = high_freq_total + terms["high_freq"]
                rendered_views += 1
                projected_total += int(render.projected.detach().item())
            if (
                batch_idx == 0
                and (
                    prediction.network_a_raw is not None
                    or (
                        self.render_preview_interval > 0
                        and (int(self.step) + 1)
                        % self.render_preview_interval
                        == 0
                    )
                )
            ):
                preview_count = min(self.render_preview_views, view_count)
                preview_indices = [
                    round(index * (view_count - 1) / max(preview_count - 1, 1))
                    for index in range(preview_count)
                ]
                with torch.no_grad():
                    for view_idx in preview_indices:
                        c2frustum = (
                            frustum_w2c @ target_c2w[batch_idx, view_idx]
                        )
                        preview_render = self._render_highres_view(
                            c2frustum,
                            target_intrinsics[batch_idx, view_idx],
                            height,
                            width,
                        )
                        reference = self.loss_engine.prepare_highres_reference(
                            target_images[batch_idx, view_idx],
                            preview_render.image,
                        )
                        preview_mask = (
                            None
                            if target_masks is None
                            else target_masks[batch_idx, view_idx]
                        )
                        preview_pair = self._masked_preview_pair(
                            reference,
                            preview_render.image,
                            preview_mask,
                        )
                        previews.append(preview_pair)
                        if (
                            child_preview is None
                            and prediction.raw.feats.shape[-1] == 118
                        ):
                            child_predictions = []
                            for head_index in range(2):
                                child_features, child_coords = (
                                    self._compose_scene_gaussians(
                                        prediction,
                                        batch_idx,
                                        head_index=head_index,
                                    )
                                )
                                self.fg_model.load_planes2gs(
                                    child_features,
                                    child_coords,
                                    sh_degree=3,
                                    scales_are_ndc=self.render_scales_are_ndc,
                                )
                                child_render = self._render_highres_view(
                                    c2frustum,
                                    target_intrinsics[batch_idx, view_idx],
                                    height,
                                    width,
                                )
                                child_predictions.append(
                                    self._masked_preview_pair(
                                        reference,
                                        child_render.image,
                                        preview_mask,
                                    )[1]
                                )
                            child_preview = (
                                preview_pair[0],
                                preview_pair[1],
                                child_predictions[0],
                                child_predictions[1],
                                preview_pair[2],
                            )
                            # 单 child 诊断临时替换了 FGModel，恢复完整双头场景。
                            self.fg_model.load_planes2gs(
                                features,
                                coords,
                                sh_degree=3,
                                scales_are_ndc=self.render_scales_are_ndc,
                            )
                if prediction.network_a_raw is not None:
                    lowres_images = batch["x_target_ref_image"]
                    lowres_intrinsics = self.camera_utils.view_intrinsics_as_tensor(
                        batch["x_target_image_intrinsic"],
                        batch_size,
                        view_count,
                        device=target_images.device,
                    )
                    low_height, low_width = map(int, lowres_images.shape[-2:])
                    model_a_features, model_a_coords = (
                        self._compose_scene_gaussians(
                            prediction,
                            batch_idx,
                            prediction.network_a_raw,
                            prediction.network_a_initialization,
                        )
                    )
                    self.fg_model.load_planes2gs(
                        model_a_features,
                        model_a_coords,
                        sh_degree=3,
                        scales_are_ndc=self.render_scales_are_ndc,
                    )
                    with torch.no_grad():
                        for view_idx in preview_indices:
                            c2frustum = (
                                frustum_w2c @ target_c2w[batch_idx, view_idx]
                            )
                            model_a_render = self._render_highres_view(
                                c2frustum,
                                lowres_intrinsics[batch_idx, view_idx],
                                low_height,
                                low_width,
                            )
                            reference = self.loss_engine.prepare_highres_reference(
                                lowres_images[batch_idx, view_idx],
                                model_a_render.image,
                            )
                            model_a_previews.append(
                                self._masked_preview_pair(
                                    reference,
                                    model_a_render.image,
                                    None
                                    if target_masks is None
                                    else target_masks[batch_idx, view_idx],
                                )
                            )
        if snapshot_video_scene is not None:
            self.fg_model.load_planes2gs(
                snapshot_video_scene.features,
                snapshot_video_scene.coords,
                sh_degree=3,
                scales_are_ndc=self.render_scales_are_ndc,
            )
            self._pending_snapshot_video = snapshot_video_scene
        if self.logger_and_check.should_skip_for_empty_supervision(
            rendered_views == 0,
            prediction.raw.feats.device,
            sample_paths=batch.get("x_path"),
        ):
            self._clear_gaussians(prediction.raw.feats.device)
            return {"loss": prediction.raw.feats.sum() * 0.0}, {
                "_skip_optimizer_step": True,
                "skipped_empty_supervision": 1,
            }
        divisor = float(rendered_views)
        self._save_render_preview(
            previews, force=prediction.network_a_raw is not None
        )
        self._save_child_render_preview(child_preview)
        self._save_model_a_preview(model_a_previews, previews)
        return {
            "loss": total / divisor,
            "highres_render": total / divisor,
            "highres_mse": mse_total / divisor,
            "highres_ssim": ssim_total / divisor,
            "highres_lpips": lpips_total / divisor,
            "highres_high_freq": high_freq_total / divisor,
        }, {
            "voxels": prediction.raw.feats.shape[0],
            "gaussians": (
                prediction.raw.feats.shape[0]
                * (prediction.raw.feats.shape[-1] // 59)
            ),
            "render_views": rendered_views,
            "projected_gaussians_mean": projected_total / divisor,
            "gaussian_head_lr_scale": self.gaussian_head_lr_scale,
            "network_a_voxels_before_filter": prediction.opacity_filter.before,
            "network_a_voxels_after_filter": prediction.opacity_filter.after,
            "network_a_voxels_removed": prediction.opacity_filter.removed,
            "network_a_voxel_removed_ratio": prediction.opacity_filter.removed_ratio,
            "network_a_opacity_mean": prediction.opacity_filter.mean,
            **prediction.child_stats,
        }

    @torch.no_grad()
    def _save_render_preview(self, previews, force=False):
        """保存三个 GT/预测对，并为第一视图单独保存误差图。"""
        if not previews:
            return
        comparisons = [
            torch.cat([reference, predicted], dim=-1)
            for reference, predicted, _ in previews
        ]
        panel = torch.cat(comparisons, dim=-2)
        if max(panel.shape[-2:]) > self.render_preview_long_side:
            scale = self.render_preview_long_side / max(panel.shape[-2:])
            panel = F.interpolate(
                panel[None],
                scale_factor=scale,
                mode="bilinear",
                align_corners=False,
            )[0]
        self._last_preview = panel.detach()
        if (
            not self.is_master
            or (
                not force
                and (
                    self.render_preview_interval <= 0
                    or (int(self.step) + 1) % self.render_preview_interval
                )
            )
        ):
            return
        stem, extension = os.path.splitext(self.render_preview_filename)
        extension = extension or ".png"
        for index, comparison in enumerate(comparisons):
            suffix = "" if index == 0 else f"_view{index + 1:02d}"
            path = os.path.join(
                self.output_dir, f"{stem}{suffix}{extension}"
            )
            save_image(comparison.float().cpu(), path)
        reference, predicted, mask = previews[0]
        error = (
            (predicted - reference).abs().mul(mask).mul(4.0).clamp(0.0, 1.0)
        )
        save_image(
            error.float().cpu(),
            os.path.join(self.output_dir, f"{stem}_loss{extension}"),
        )

    @torch.no_grad()
    def _save_child_render_preview(self, preview):
        """保存双头合成、两个单独 child 及二者差异的同视角诊断图。"""
        if preview is None:
            return
        reference, combined, child0, child1, mask = preview
        difference = (child0 - child1).abs().mul(mask).mul(4.0).clamp(0.0, 1.0)
        panel = torch.cat(
            [reference, combined, child0, child1, difference], dim=-1
        )
        if max(panel.shape[-2:]) > self.render_preview_long_side:
            scale = self.render_preview_long_side / max(panel.shape[-2:])
            panel = F.interpolate(
                panel[None],
                scale_factor=scale,
                mode="bilinear",
                align_corners=False,
            )[0]
        self._last_child_preview = panel.detach()
        if not self.is_master:
            return
        stem, extension = os.path.splitext(self.render_preview_filename)
        extension = extension or ".png"
        outputs = {
            f"{stem}_children{extension}": panel,
            f"{stem}_child0{extension}": child0,
            f"{stem}_child1{extension}": child1,
            f"{stem}_child_difference{extension}": difference,
        }
        for filename, image in outputs.items():
            save_image(
                image.float().cpu(), os.path.join(self.output_dir, filename)
            )

    @torch.no_grad()
    def _save_model_a_preview(self, model_a_previews, highres_previews):
        """在 snapshot 时保存同视角的 Network-A 原生分辨率对照。"""
        if not model_a_previews:
            return
        comparisons = [
            torch.cat([reference, predicted], dim=-1)
            for reference, predicted, _ in model_a_previews
        ]
        model_a_panel = torch.cat(comparisons, dim=-2)
        scale = min(
            1.0,
            self.render_preview_long_side / max(model_a_panel.shape[-2:]),
        )
        self._last_model_a_preview = F.interpolate(
            model_a_panel[None],
            scale_factor=scale,
            mode="bilinear",
            align_corners=False,
        )[0].detach()

        _, highres_predicted, highres_mask = highres_previews[0]
        model_a_predicted = F.interpolate(
            model_a_previews[0][1][None],
            size=highres_predicted.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0] * highres_mask
        resolution_comparison = torch.cat(
            [highres_predicted, model_a_predicted],
            dim=-1,
        )
        self._last_resolution_comparison = resolution_comparison.detach()
        if not self.is_master:
            return
        for index, comparison in enumerate(comparisons):
            suffix = "" if index == 0 else f"_view{index + 1:02d}"
            save_image(
                comparison.float().cpu(),
                os.path.join(self.output_dir, f"model_a_output{suffix}.png"),
            )
        save_image(
            resolution_comparison.float().cpu(),
            os.path.join(self.output_dir, "resolution_comparison.png"),
        )

    @torch.no_grad()
    def run_snapshot(self, num_samples, batch_size=1, verbose=False, **kwargs):
        """复用最近一次训练预览，避免 snapshot 再跑一遍冻结 Network A。"""
        self._save_snapshot_video()
        count = max(1, int(num_samples))
        samples = {}
        for name, value in (
            ("highres_render", self._last_preview),
            ("model_a_render", self._last_model_a_preview),
            ("resolution_comparison", self._last_resolution_comparison),
            ("child_render", self._last_child_preview),
        ):
            if value is not None:
                samples[name] = {
                    "value": value[None].expand(count, -1, -1, -1).contiguous(),
                    "type": "image",
                }
        return samples

"""Evaluation Dataset consuming normalized records from a test preprocessor."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from .dataset_preprocess_test import (
    BENCHMARK_SOURCE_GROUP_NAMES,
    BENCHMARK_TARGET_GROUP_NAMES,
    BenchmarkPreprocessor,
)
from .frustum_depth2voxel_dataset_basic import (
    FrustumDepth2VoxelDatasetBasic,
    FrustumDepth2Voxel2KDatasetBasic,
    FrustumDepth2Voxel4KDatasetBasic,
)
from .dataset_utils import pixel_intrinsic


class FrustumDepth2VoxelTestDataset(FrustumDepth2VoxelDatasetBasic):
    """Build evaluation tensors from the common test-preprocessor contract.

    A supplied preprocessor owns its input path, strictness and parsing policy.
    It returns normalized scene records/selections and scoring-mask metadata;
    the Dataset does not need to know the original input-file format.
    """

    DATASET_BASIC = FrustumDepth2VoxelDatasetBasic
    BENCHMARK_DATASET_TYPE = "dl3dv"
    EVALUATION_IMAGE_KEY = "x_ref_image"

    def __init__(
        self,
        protocol_path: str | Path | None = None,
        *,
        preprocess_args: Mapping[str, Any] | None = None,
        preprocessor: Any | None = None,
        strict: bool = True,
        pose_scale_policy: str | None = None,
    ):
        if preprocessor is None:
            if protocol_path is None:
                raise ValueError("Provide a protocol_path or a preprocessor")
            preprocessor = BenchmarkPreprocessor(
                protocol_path,
                dataset_type=self.BENCHMARK_DATASET_TYPE,
                strict=strict,
                pose_scale_policy=pose_scale_policy,
            )
        elif pose_scale_policy is not None and pose_scale_policy != preprocessor.pose_scale_policy:
            raise ValueError(
                "Configure pose_scale_policy when constructing the supplied preprocessor"
            )
        self.test_preprocessor = preprocessor
        self.DATASET_TYPE = preprocessor.dataset_type
        self.DATASET_TYPES = (self.DATASET_TYPE,)
        self.protocol_path = self.test_preprocessor.protocol_path
        self.strict_protocol = self.test_preprocessor.strict
        geometry_args, self.ignored_preprocess_args = self.test_preprocessor.prepare_dataset_args(
            preprocess_args
        )
        self.DATASET_BASIC.__init__(
            self, **self.test_preprocessor.dataset_init_kwargs(), **geometry_args
        )
        depth_source = self.preprocessors[self.DATASET_TYPE].view_depth_source
        if depth_source not in {"resplat", "pi3x", "da3"}:
            raise RuntimeError(
                f"Formal test Dataset requires an online depth provider, got {depth_source!r}"
            )
        self.evaluation_records = self.test_preprocessor.build_records(self.instances)
        print(
            f"[{type(self).__name__}] protocol={self.protocol_path}, scenes={len(self)}, strict={self.strict_protocol}",
            flush=True,
        )

    def _build_preprocessor(self, name, **kwargs):
        self.test_preprocessor.configure(**kwargs)
        return self.test_preprocessor

    def __len__(self):
        return len(self.evaluation_records)

    @staticmethod
    def _group_mask(frame_names, groups, group_names):
        return torch.tensor(
            [[name in set(groups.get(group, ())) for name in frame_names] for group in group_names],
            dtype=torch.bool,
        )

    @staticmethod
    def _context_evaluation_masks(item, output_size):
        """Use the validity masks produced by this sample's online MVS pass."""
        masks = item.get("x_render_mask")
        if masks is None:
            raise RuntimeError("Formal benchmark requires online MVS context masks")
        if tuple(masks.shape[-2:]) != tuple(output_size):
            masks = F.interpolate(masks.float(), size=tuple(output_size), mode="nearest").bool()
        return masks

    def _load_target_evaluation_masks(self, record, output_size):
        """Read the exact target-mask files supplied by the scene record."""
        if not record.target_frame_names:
            return torch.empty((0, 1, *map(int, output_size)), dtype=torch.bool)
        masks = []
        expected_size = self.test_preprocessor.target_mask_size
        for path in record.target_mask_paths:
            with Image.open(path) as image:
                array = np.asarray(image.convert("L"), dtype=np.uint8) >= 128
            if expected_size is not None and array.shape != expected_size:
                raise RuntimeError(f"Expected final mask shape {expected_size}: {path}")
            masks.append(torch.from_numpy(np.ascontiguousarray(array))[None])
        stacked = torch.stack(masks).bool()
        if tuple(stacked.shape[-2:]) != tuple(output_size):
            raise RuntimeError(
                f"Final target mask {tuple(stacked.shape[-2:])} does not match evaluation RGB {tuple(output_size)}: {record.scene_id}"
            )
        return stacked

    def __getitem__(self, index):
        record = self.evaluation_records[int(index)]
        item = self.read_instance(
            {"type": record.dataset_type, "path": record.manifest_path.parent}
        )
        output_size = tuple(map(int, item[self.EVALUATION_IMAGE_KEY].shape[-2:]))
        item["x_source_evaluation_mask"] = self._context_evaluation_masks(item, output_size)
        item["x_target_evaluation_mask"] = self._load_target_evaluation_masks(record, output_size)
        source_base_mask = torch.tensor(
            [name == record.base_frame_name for name in record.context_frame_names],
            dtype=torch.bool,
        )
        target_mask = self._group_mask(
            record.target_frame_names,
            record.groups["target_only"],
            BENCHMARK_TARGET_GROUP_NAMES,
        )
        item.update(
            {
                "x_scene_id": record.scene_id,
                "x_original_scene_id": record.original_scene_id,
                "x_benchmark_manifest_path": str(record.manifest_path),
                "x_evaluation_protocol_path": str(self.protocol_path),
                "x_base_frame_name": record.base_frame_name,
                "x_source_frame_names": list(record.context_frame_names),
                "x_target_frame_names": list(record.target_frame_names),
                "x_source_yaw_degrees": torch.tensor(
                    record.context_yaw_degrees, dtype=torch.float32
                ),
                "x_target_yaw_degrees": torch.tensor(
                    record.target_yaw_degrees, dtype=torch.float32
                ),
                "x_source_is_base": source_base_mask,
                "x_target_is_base": torch.zeros(len(record.target_frame_names), dtype=torch.bool),
                "x_source_group_mask": self._group_mask(
                    record.context_frame_names,
                    record.groups["source"],
                    BENCHMARK_SOURCE_GROUP_NAMES,
                ),
                "x_target_only_group_mask": target_mask,
                "x_target_with_base_source_group_mask": source_base_mask.unsqueeze(0)
                .expand(len(BENCHMARK_TARGET_GROUP_NAMES), -1)
                .clone(),
                "x_target_with_base_target_group_mask": target_mask.clone(),
            }
        )
        return item

    def __str__(self):
        depth_source = self.preprocessors[self.DATASET_TYPE].view_depth_source
        return f"{type(self).__name__}(protocol={self.protocol_path}, scenes={len(self)}, depth_source={depth_source}, max_image_side={self.max_image_side})"


class FrustumDepth2Voxel2KTestDataset(
    FrustumDepth2VoxelTestDataset, FrustumDepth2Voxel2KDatasetBasic
):
    """DL3DV/NVS evaluation: crop native RGB, then build aligned 2K levels."""

    DATASET_BASIC = FrustumDepth2Voxel2KDatasetBasic
    BENCHMARK_DATASET_TYPE = "dl3dv_selected_2k"
    EVALUATION_IMAGE_KEY = "x_2k_ref_image"

    def _load_rgb_pyramid(self, frame, image_h, image_w, max_scale):
        with Image.open(frame["image_path"]) as source:
            source = source.convert("RGB")
            source_w, source_h = source.size
            ratio = image_w / image_h
            if source_w / source_h >= ratio:
                crop_h = source_h
                crop_w = max(1, round(source_h * ratio))
            else:
                crop_w = source_w
                crop_h = max(1, round(source_w / ratio))
            left = (source_w - crop_w) // 2
            top = (source_h - crop_h) // 2
            cropped = source.crop((left, top, left + crop_w, top + crop_h))
            high = cropped.resize(
                (max_scale * image_w, max_scale * image_h), Image.Resampling.LANCZOS
            )
        original = np.asarray(
            frame.get("_rgb_normalized_intrinsic", frame["normalized_intrinsic"]),
            dtype=np.float32,
        )
        normalized = np.asarray(
            [
                original[0] * source_w / crop_w,
                original[1] * source_h / crop_h,
                (original[2] * source_w - left) / crop_w,
                (original[3] * source_h - top) / crop_h,
            ],
            dtype=np.float32,
        )
        frame["normalized_intrinsic"] = normalized
        levels = []
        for scale in (1, 2, 4) if max_scale == 4 else (1, 2):
            image = (
                high
                if scale == max_scale
                else high.resize((scale * image_w, scale * image_h), Image.Resampling.LANCZOS)
            )
            array = np.array(image, dtype=np.uint8, copy=True)
            tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
            if scale == 1:
                tensor = tensor.float().div_(255.0)
            intrinsic = torch.from_numpy(
                pixel_intrinsic(normalized, scale * image_h, scale * image_w)
            )
            levels.extend((tensor, intrinsic))
        return tuple(levels)

    def _load_image_pair(self, frame, *, image_h, image_w, **geometry):
        return self._load_rgb_pyramid(frame, image_h, image_w, max_scale=2)


class FrustumDepth2Voxel4KTestDataset(
    FrustumDepth2Voxel2KTestDataset, FrustumDepth2Voxel4KDatasetBasic
):
    """Use the same native crop and derive 2K/960P from the 4K image."""

    DATASET_BASIC = FrustumDepth2Voxel4KDatasetBasic
    BENCHMARK_DATASET_TYPE = "dl3dv_selected_4k"
    EVALUATION_IMAGE_KEY = "x_4k_ref_image"

    def _load_image_pyramid(self, frame, *, image_h, image_w, **geometry):
        return self._load_rgb_pyramid(frame, image_h, image_w, max_scale=4)


__all__ = [
    "FrustumDepth2VoxelTestDataset",
    "FrustumDepth2Voxel2KTestDataset",
    "FrustumDepth2Voxel4KTestDataset",
]

"""Evaluation Dataset consuming normalized records from a test preprocessor."""

from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping
import numpy as np
import torch
from PIL import Image
from .manifest import (
    ManifestPreprocessor,
)
from .rgbd import (
    FrustumDepth2VoxelDatasetBasic,
    FrustumDepth2Voxel2KDatasetBasic,
    FrustumDepth2Voxel4KDatasetBasic,
)
from .dataset_utils import pixel_intrinsic


class FrustumSceneDataset(FrustumDepth2VoxelDatasetBasic):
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
            preprocessor = ManifestPreprocessor(
                protocol_path,
                dataset_type=self.BENCHMARK_DATASET_TYPE,
                strict=strict,
                pose_scale_policy=pose_scale_policy,
            )
        elif pose_scale_policy is not None and pose_scale_policy != preprocessor.pose_scale_policy:
            raise ValueError(
                "Configure pose_scale_policy when constructing the supplied preprocessor"
            )
        self.manifest_preprocessor = preprocessor
        self.DATASET_TYPE = preprocessor.dataset_type
        self.DATASET_TYPES = (self.DATASET_TYPE,)
        self.protocol_path = self.manifest_preprocessor.protocol_path
        self.strict_protocol = self.manifest_preprocessor.strict
        geometry_args, self.ignored_preprocess_args = self.manifest_preprocessor.prepare_dataset_args(
            preprocess_args
        )
        self.DATASET_BASIC.__init__(
            self, **self.manifest_preprocessor.dataset_init_kwargs(), **geometry_args
        )
        depth_source = self.preprocessors[self.DATASET_TYPE].view_depth_source
        if depth_source not in {"resplat", "pi3x", "da3"}:
            raise RuntimeError(
                f"Formal test Dataset requires an online depth provider, got {depth_source!r}"
            )
        self.evaluation_records = self.manifest_preprocessor.build_records(self.instances)
        print(
            f"[{type(self).__name__}] protocol={self.protocol_path}, scenes={len(self)}, strict={self.strict_protocol}",
            flush=True,
        )

    def _build_preprocessor(self, name, **kwargs):
        self.manifest_preprocessor.configure(**kwargs)
        return self.manifest_preprocessor

    def __len__(self):
        return len(self.evaluation_records)





    def __str__(self):
        depth_source = self.preprocessors[self.DATASET_TYPE].view_depth_source
        return f"{type(self).__name__}(protocol={self.protocol_path}, scenes={len(self)}, depth_source={depth_source}, max_image_side={self.max_image_side})"


class Frustum2KSceneDataset(
    FrustumSceneDataset, FrustumDepth2Voxel2KDatasetBasic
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


class Frustum4KSceneDataset(
    Frustum2KSceneDataset, FrustumDepth2Voxel4KDatasetBasic
):
    """Use the same native crop and derive 2K/960P from the 4K image."""

    DATASET_BASIC = FrustumDepth2Voxel4KDatasetBasic
    BENCHMARK_DATASET_TYPE = "dl3dv_selected_4k"
    EVALUATION_IMAGE_KEY = "x_4k_ref_image"

    def _load_image_pyramid(self, frame, *, image_h, image_w, **geometry):
        return self._load_rgb_pyramid(frame, image_h, image_w, max_scale=4)


__all__ = [
    "FrustumSceneDataset",
    "Frustum2KSceneDataset",
    "Frustum4KSceneDataset",
]

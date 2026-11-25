"""Context-only RGB-D preparation for 4K inference."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import importlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .dataset_utils import build_dense_world_points, build_online_render_masks, pixel_intrinsic


def _intrinsic_matrix(values):
    fx, fy, cx, cy = np.asarray(values, dtype=np.float32)
    return np.asarray([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)


def _crop_intrinsic(values, source_h, source_w, crop_h, crop_w, top, left):
    fx, fy, cx, cy = np.asarray(values, dtype=np.float32)
    return np.asarray(
        [
            fx * source_w / crop_w,
            fy * source_h / crop_h,
            (cx * source_w - left) / crop_w,
            (cy * source_h - top) / crop_h,
        ],
        dtype=np.float32,
    )


def _pixel_scale(intrinsic, scale):
    return intrinsic * intrinsic.new_tensor([scale, scale, scale, scale])


class FrustumDepth2Voxel4KDatasetBasic:
    """Build aligned 960P/2K/4K images, online depth and frustum points."""

    DATASET_TYPE = "dl3dv_selected_4k"
    DATASET_TYPES = (DATASET_TYPE,)

    def __init__(
        self,
        roots=(),
        *,
        dataset_types=(DATASET_TYPE,),
        max_image_side=960,
        image_2k_max_side=1920,
        image_4k_max_side=3840,
        include_4k=True,
        plane_downsample=1,
        center_crop_size=(512, 960),
        image_mode="crop",
        scene_scale_ratio=10.0,
        dataset_preprocess_args=None,
        unimatch_depth_args=None,
        pi3x_depth_args=None,
        da3_depth_args=None,
        allow_empty_instances=True,
        **unused,
    ):
        del roots, allow_empty_instances, unused
        if tuple(dataset_types) != self.DATASET_TYPES:
            raise ValueError(f"Expected dataset_types={self.DATASET_TYPES}, got {dataset_types}")
        self.max_image_side = int(max_image_side)
        self.image_2k_max_side = int(image_2k_max_side)
        self.image_4k_max_side = int(image_4k_max_side)
        self.include_4k = bool(include_4k)
        self.plane_downsample = float(plane_downsample)
        self.center_crop_size = tuple(map(int, center_crop_size))
        if image_mode not in {"crop", "resize"}:
            raise ValueError(f"Unsupported image mode: {image_mode}")
        self.image_mode = image_mode
        self.scene_scale_ratio = float(scene_scale_ratio)
        if self.image_2k_max_side != 2 * self.max_image_side:
            raise ValueError("2K long side must be twice the low-resolution long side")
        if self.image_4k_max_side != 4 * self.max_image_side:
            raise ValueError("4K long side must be four times the low-resolution long side")
        if self.plane_downsample <= 0 or self.scene_scale_ratio <= 1:
            raise ValueError("Invalid frustum geometry configuration")

        source = dict((dataset_preprocess_args or {}).get(self.DATASET_TYPE, {}))
        depth_source = source.pop("depth_source", "unimatch")
        if depth_source not in {"unimatch", "pi3x", "da3"}:
            raise ValueError(f"Unsupported depth model: {depth_source}")
        self.depth_source = depth_source
        self.unimatch_depth_args = dict(unimatch_depth_args or {})
        self.pi3x_depth_args = dict(pi3x_depth_args or {})
        self.da3_depth_args = dict(da3_depth_args or {})
        self._depth_provider = None

    def _get_depth_provider(self):
        if self._depth_provider is not None:
            return self._depth_provider
        module_name, class_name, options = {
            "unimatch": (
                ".thirdparty.unimatch_depth_provider",
                "UniMatchDepthProvider",
                self.unimatch_depth_args,
            ),
            "pi3x": (
                ".thirdparty.pi3x_depth_provider",
                "Pi3XDepthProvider",
                self.pi3x_depth_args,
            ),
            "da3": (
                ".thirdparty.da3_depth_provider",
                "DA3DepthProvider",
                self.da3_depth_args,
            ),
        }[self.depth_source]
        provider_type = getattr(importlib.import_module(module_name, __package__), class_name)
        self._depth_provider = provider_type(num_views=5, **options)
        return self._depth_provider

    @staticmethod
    def _resize_to_long_side(height, width, long_side):
        scale = float(long_side) / max(height, width)
        target_h = max(2, int(round(height * scale)))
        target_w = max(2, int(round(width * scale)))
        return target_h - target_h % 2, target_w - target_w % 2

    def _image_geometry(self, path):
        if self.image_mode == "resize":
            crop_h, crop_w = self.center_crop_size
            return crop_h, crop_w, crop_h, crop_w, 0, 0
        with Image.open(path) as image:
            source_w, source_h = image.size
        resized_h, resized_w = self._resize_to_long_side(
            source_h, source_w, self.max_image_side
        )
        crop_h, crop_w = self.center_crop_size
        if resized_h < crop_h or resized_w < crop_w:
            scale = max(crop_h / resized_h, crop_w / resized_w)
            resized_h = int(round(resized_h * scale))
            resized_w = int(round(resized_w * scale))
        return resized_h, resized_w, crop_h, crop_w, (resized_h - crop_h) // 2, (
            resized_w - crop_w
        ) // 2

    def _load_image_pyramid(self, frame, geometry):
        resized_h, resized_w, crop_h, crop_w, crop_top, crop_left = geometry
        path = frame["image_4k_path"]
        with Image.open(path) as source:
            source_w, source_h = source.size
            factor = 4 if self.include_4k else 2
            if self.image_mode == "resize":
                full_h, full_w = factor * crop_h, factor * crop_w
            else:
                full_h, full_w = self._resize_to_long_side(
                    source_h, source_w,
                    self.image_4k_max_side if self.include_4k else self.image_2k_max_side,
                )
            top = int(round(crop_top * full_h / resized_h))
            left = int(round(crop_left * full_w / resized_w))
            bottom = int(round((crop_top + crop_h) * full_h / resized_h))
            right = int(round((crop_left + crop_w) * full_w / resized_w))
            image = source.convert("RGB")
            if image.size != (full_w, full_h):
                image = image.resize((full_w, full_h), Image.Resampling.LANCZOS)
            image = image.crop((left, top, right, bottom)).resize(
                (factor * crop_w, factor * crop_h), Image.Resampling.LANCZOS
            )
            image_4k = np.array(image, dtype=np.uint8, copy=True) if self.include_4k else None
            image_2k = np.array(
                image.resize((2 * crop_w, 2 * crop_h), Image.Resampling.LANCZOS),
                dtype=np.uint8,
                copy=True,
            )
            image_low = np.array(
                image.resize((crop_w, crop_h), Image.Resampling.LANCZOS),
                dtype=np.float32,
                copy=True,
            ) / 255.0

        normalized = _crop_intrinsic(
            frame["normalized_intrinsic"],
            resized_h,
            resized_w,
            crop_h,
            crop_w,
            crop_top,
            crop_left,
        )
        frame["normalized_intrinsic"] = normalized
        low_k = torch.from_numpy(pixel_intrinsic(normalized, crop_h, crop_w))
        return (
            torch.from_numpy(image_low).permute(2, 0, 1).contiguous(),
            low_k,
            torch.from_numpy(image_2k).permute(2, 0, 1).contiguous(),
            _pixel_scale(low_k, 2),
            torch.from_numpy(image_4k).permute(2, 0, 1).contiguous() if self.include_4k else None,
            _pixel_scale(low_k, 4),
        )

    def _load_images(self, frames, geometry):
        with ThreadPoolExecutor(max_workers=min(len(frames), 8)) as pool:
            levels = list(pool.map(lambda frame: self._load_image_pyramid(frame, geometry), frames))
        pyramid = {
            "low": torch.stack([item[0] for item in levels]),
            "low_k": torch.stack([item[1] for item in levels]).float(),
            "2k": torch.stack([item[2] for item in levels]),
            "2k_k": torch.stack([item[3] for item in levels]).float(),
        }
        if self.include_4k:
            pyramid["4k"] = torch.stack([item[4] for item in levels])
            pyramid["4k_k"] = torch.stack([item[5] for item in levels]).float()
        return pyramid

    def _estimate_depth(self, images, frames, base_index):
        provider = self._get_depth_provider()
        intrinsics = np.stack(
            [_intrinsic_matrix(frame["normalized_intrinsic"]) for frame in frames]
        )
        prepared, intrinsics = provider.prepare_inputs(images.float(), intrinsics)
        height, width = prepared.shape[-2:]
        for frame, intrinsic in zip(frames, intrinsics):
            frame["normalized_intrinsic"] = np.asarray(
                [intrinsic[0, 0], intrinsic[1, 1], intrinsic[0, 2], intrinsic[1, 2]],
                dtype=np.float32,
            )
        c2w = np.stack([frame["c2w"] for frame in frames])
        if self.depth_source == "unimatch":
            result = provider(prepared, intrinsics, c2w)
            depth = result["depth"]
            confidence = result["confidence"]
            multiview_feature = result["multiview_feature"]
            pose_scale = 1.0
        else:
            depth, confidence, info = provider(
                prepared, intrinsics, c2w, base_index=base_index, inputs_prepared=True
            )
            multiview_feature = None
            pose_scale = (
                float(info.get("gt_translation_scale_to_pi3x", 1.0))
                if self.depth_source == "pi3x" and provider.scale_gt_pose_to_pi3x
                else 1.0
            )
        depth = np.ascontiguousarray(depth, dtype=np.float32)
        confidence = np.ascontiguousarray(confidence, dtype=np.float32)
        depth_k = np.stack(
            [pixel_intrinsic(frame["normalized_intrinsic"], *depth.shape[-2:]) for frame in frames]
        )
        image_k = torch.stack(
            [
                torch.from_numpy(pixel_intrinsic(frame["normalized_intrinsic"], height, width))
                for frame in frames
            ]
        ).float()
        return prepared, image_k, depth, confidence, depth_k, multiview_feature, pose_scale

    def read_instance(self, instance, *, prepared_selection, **unused):
        del unused
        frames = prepared_selection["context_frames"]
        base_index = int(prepared_selection["context_base_idx"])
        base_w2c = np.linalg.inv(frames[base_index]["c2w"]).astype(np.float32)
        for frame in frames:
            frame["c2w"] = (base_w2c @ frame["c2w"]).astype(np.float32)
        frames[base_index]["c2w"] = np.eye(4, dtype=np.float32)

        geometry = self._image_geometry(frames[base_index]["image_path"])
        pyramid = self._load_images(frames, geometry)
        (
            low_images,
            image_intrinsics,
            depths,
            confidence,
            depth_intrinsics,
            multiview_feature,
            pose_scale,
        ) = self._estimate_depth(pyramid["low"], frames, base_index)
        if pose_scale != 1.0:
            for frame in frames:
                frame["c2w"][:3, 3] *= np.float32(pose_scale)

        c2w = np.stack([frame["c2w"] for frame in frames])
        points, frustum_mask = build_dense_world_points(
            depths,
            depth_intrinsics,
            c2w,
            frames[base_index]["normalized_intrinsic"],
        )
        render_masks = build_online_render_masks(
            frustum_mask, image_h=low_images.shape[-2], image_w=low_images.shape[-1]
        )
        valid_confidence = np.isfinite(confidence) & (confidence > 0)
        frustum_mask &= valid_confidence[..., None]
        points[~frustum_mask[..., 0]] = 0
        base_depth = depths[base_index]
        base_valid = np.isfinite(base_depth) & (base_depth > 0) & valid_confidence[base_index]
        if not np.any(base_valid):
            raise RuntimeError(f"No valid base-view depth for {instance['path']}")
        scene_scale = 1.0 / max(float(base_depth[base_valid].min()), 1e-12)
        points *= np.float32(scene_scale)
        for frame in frames:
            frame["c2w"][:3, 3] *= np.float32(scene_scale)

        image_h, image_w = low_images.shape[-2:]
        plane_h = max(1, int(image_h / self.plane_downsample))
        plane_w = max(1, int(image_w / self.plane_downsample))
        plane_intrinsic = pixel_intrinsic(
            frames[base_index]["normalized_intrinsic"], plane_h, plane_w
        )
        pyramid["2k_k"] = _pixel_scale(image_intrinsics, 2)
        result = {
            "x_ref_image": low_images.float(),
            "x_intrinsic": torch.from_numpy(plane_intrinsic).float(),
            "x_image_intrinsic": image_intrinsics,
            "x_2k_ref_image": pyramid["2k"],
            "x_2k_image_intrinsic": pyramid["2k_k"],
            "x_c2w": torch.from_numpy(np.stack([frame["c2w"] for frame in frames])).float(),
            "x_ref_view_idx": torch.tensor(base_index, dtype=torch.long),
            "pcd": torch.from_numpy(points).float(),
            "frustum_mask": torch.from_numpy(frustum_mask).bool(),
            "pcd_conf": torch.from_numpy(confidence[..., None]).float(),
            "x_render_mask": render_masks,
            "x_2k_render_mask": F.interpolate(
                render_masks.float(), scale_factor=2, mode="nearest"
            ).bool(),
            "x_image_paths": [str(frame["image_path"]) for frame in frames],
            "x_scene_scale": torch.tensor(scene_scale, dtype=torch.float32),
        }
        if self.include_4k:
            result.update(
                x_4k_ref_image=pyramid["4k"],
                x_4k_image_intrinsic=_pixel_scale(image_intrinsics, 4),
                x_4k_render_mask=F.interpolate(
                    render_masks.float(), scale_factor=4, mode="nearest"
                ).bool(),
            )
        if multiview_feature is not None:
            result["x_multiview_feature"] = multiview_feature
        return result

    @staticmethod
    def collate_fn(batch):
        if len(batch) != 1:
            raise ValueError("Inference supports one scene per batch")
        result = {}
        for key, value in batch[0].items():
            result[key] = value[None] if torch.is_tensor(value) else [value]
        return result


__all__ = ["FrustumDepth2Voxel4KDatasetBasic"]

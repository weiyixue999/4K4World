"""Context-only RGB-D preparation for 4K inference."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import importlib
import math
import time

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ...utils.frustum_extent import expansion_factor, frustum_padding

from .dataset_utils import (
    build_dense_world_points, build_online_render_masks,
    normalize_spherical_pose_scale, pixel_intrinsic,
)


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
    """Build aligned image levels, online depth and frustum points."""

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
        image_mode="resize",
        expand_FoV=1.0,
        folded_frustum=False,
        voxel_plane_divisor=1,
        depth_long_side=960,
        pose_orbit_radius=4.5,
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
        self.expand_FoV = expansion_factor(expand_FoV)
        self.folded_frustum = bool(folded_frustum)
        if self.folded_frustum and self.expand_FoV != 1.0:
            raise ValueError("folded_frustum and expand_FoV cannot be combined")
        self.voxel_plane_divisor = int(voxel_plane_divisor)
        if self.voxel_plane_divisor not in (1, 2, 4):
            raise ValueError("voxel_plane_divisor must be 1, 2 or 4")
        self.depth_long_side = int(depth_long_side)
        if self.depth_long_side < 32:
            raise ValueError("depth_long_side must be at least 32")
        self.scene_scale_ratio = float(scene_scale_ratio)
        self.pose_orbit_radius = None if pose_orbit_radius is None else float(pose_orbit_radius)
        if self.pose_orbit_radius is not None and self.pose_orbit_radius <= 0:
            raise ValueError("pose_orbit_radius must be positive or null")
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
        self._depth_provider = provider_type(**options)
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

    def _load_image_pyramid(self, frame, geometry, source=None):
        _, _, crop_h, crop_w, _, _ = geometry
        path = frame["image_4k_path"]
        with Image.open(path) if source is None else nullcontext(source) as source:
            source_w, source_h = source.size
            factor = 4 if self.include_4k else 2
            normalized = frame["normalized_intrinsic"].copy()
            image = source.convert("RGB")
            if self.image_mode == "crop":
                ratio = crop_w / crop_h
                if source_w / source_h >= ratio:
                    raw_w, raw_h = round(source_h * ratio), source_h
                else:
                    raw_w, raw_h = source_w, round(source_w / ratio)
                left, top = (source_w - raw_w) // 2, (source_h - raw_h) // 2
                image = image.crop((left, top, left + raw_w, top + raw_h))
                normalized = _crop_intrinsic(
                    normalized, source_h, source_w, raw_h, raw_w, top, left
                )
            if self.image_mode == "resize":
                image = image.resize(
                    (factor * crop_w, factor * crop_h), Image.Resampling.LANCZOS
                )
            # Crop levels each use the same native crop, avoiding repeated interpolation.
            image_4k = np.array(
                image.resize((4 * crop_w, 4 * crop_h), Image.Resampling.LANCZOS),
                dtype=np.uint8, copy=True,
            ) if self.include_4k else None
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

    @contextmanager
    def cache_scene_inputs(self):
        """Reuse images and UniMatch depth within one multi-base reconstruction."""
        self._image_cache = {}
        self._depth_cache = {}
        try:
            yield
        finally:
            self._image_cache = None
            self._depth_cache = None

    def _load_images(self, frames, base_index):
        cache = getattr(self, "_image_cache", None)
        if cache is None:
            return self._load_images_uncached(frames, base_index)
        with Image.open(frames[base_index]["image_4k_path"]) as image:
            scale = self.depth_long_side / max(image.size)
            canvas = tuple(max(32, math.ceil(n * scale / 32 - 1e-8) * 32) for n in image.size)
        key = (tuple(str(f["image_4k_path"]) for f in frames), canvas)
        if key not in cache:
            loaded = self._load_images_uncached(frames, base_index)
            cache[key] = loaded, [f["normalized_intrinsic"].copy() for f in frames]
        loaded, intrinsics = cache[key]
        for frame, intrinsic in zip(frames, intrinsics):
            frame["normalized_intrinsic"] = intrinsic.copy()
        pyramid, native = loaded
        return dict(pyramid), native

    def _load_images_uncached(self, frames, base_index):
        """Crop: estimate aligned depth. Resize: retain native-aspect depth."""
        if self.image_mode == "resize":
            with Image.open(frames[base_index]["image_4k_path"]) as base:
                scale = self.depth_long_side / max(base.size)
                depth_w = max(32, math.ceil(base.width * scale / 32 - 1e-8) * 32)
                depth_h = max(32, math.ceil(base.height * scale / 32 - 1e-8) * 32)

        def load(frame):
            geometry = self._image_geometry(frame["image_4k_path"])
            rh, rw, ch, cw, top, left = geometry
            normalized = frame["normalized_intrinsic"].copy()
            with Image.open(frame["image_4k_path"]) as source:
                source = source.convert("RGB")
                if self.image_mode == "crop":
                    levels = self._load_image_pyramid(frame, geometry, source)
                    intrinsic = _intrinsic_matrix(frame["normalized_intrinsic"])
                    valid = torch.ones((1, ch, cw), dtype=torch.bool)
                    theta = torch.eye(2, 3)
                    return levels, levels[0], intrinsic, valid, theta
                scale = min(depth_w / source.width, depth_h / source.height)
                width = max(1, round(source.width * scale))
                height = max(1, round(source.height * scale))
                pad_x, pad_y = (depth_w - width) // 2, (depth_h - height) // 2
                canvas = Image.new("RGB", (depth_w, depth_h))
                canvas.paste(source.resize((width, height), Image.Resampling.LANCZOS), (pad_x, pad_y))
                native = torch.from_numpy(np.array(canvas, copy=True)).permute(2, 0, 1).float() / 255
                levels = self._load_image_pyramid(frame, geometry, source)
            native_k = normalized * ([width / depth_w, height / depth_h] * 2)
            native_k[2:] += [pad_x / depth_w, pad_y / depth_h]
            valid = torch.zeros((1, depth_h, depth_w), dtype=torch.bool)
            valid[:, pad_y : pad_y + height, pad_x : pad_x + width] = True
            # Map reconstruction normalized coordinates into the native depth canvas.
            theta = torch.tensor([
                [cw / rw * width / depth_w, 0,
                 ((2 * left + cw) / rw * width + 2 * pad_x) / depth_w - 1],
                [0, ch / rh * height / depth_h,
                 ((2 * top + ch) / rh * height + 2 * pad_y) / depth_h - 1],
            ], dtype=torch.float32)
            return levels, native, _intrinsic_matrix(native_k), valid, theta

        with ThreadPoolExecutor(max_workers=min(len(frames), 8)) as pool:
            loaded = list(pool.map(load, frames))
        levels = [item[0] for item in loaded]
        pyramid = {
            "low": torch.stack([item[0] for item in levels]),
            "low_k": torch.stack([item[1] for item in levels]).float(),
            "2k": torch.stack([item[2] for item in levels]),
            "2k_k": torch.stack([item[3] for item in levels]).float(),
        }
        if self.include_4k:
            pyramid["4k"] = torch.stack([item[4] for item in levels])
            pyramid["4k_k"] = torch.stack([item[5] for item in levels]).float()
        return pyramid, (
            torch.stack([item[1] for item in loaded]),
            np.stack([item[2] for item in loaded]),
            torch.stack([item[3] for item in loaded]),
            torch.stack([item[4] for item in loaded]),
        )

    def _estimate_depth(self, images, intrinsics, frames, base_index):
        provider = self._get_depth_provider()
        provider.num_views = len(frames)
        c2w = np.stack([frame["c2w"] for frame in frames])
        if self.depth_source == "unimatch":
            provider.input_height, provider.input_width = images.shape[-2:]
            result = provider(images, intrinsics, c2w)
            depth = result["depth"]
            confidence = result["confidence"]
            multiview_feature = result["multiview_feature"]
            pose_scale = 1.0
        else:
            depth, confidence, info = provider(
                images, intrinsics, c2w, base_index=base_index, inputs_prepared=True
            )
            multiview_feature = None
            pose_scale = (
                float(info.get("gt_translation_scale_to_pi3x", 1.0))
                if self.depth_source == "pi3x" and provider.scale_gt_pose_to_pi3x
                else 1.0
            )
        return depth, confidence, multiview_feature, pose_scale

    def _scene_depth(self, images, intrinsics, frames, base_index, pose_scale):
        cache = getattr(self, "_depth_cache", None)
        if cache is None or self.depth_source != "unimatch":
            return self._estimate_depth(images, intrinsics, frames, base_index)
        key = (tuple(str(f["image_4k_path"]) for f in frames),
               tuple(images.shape), intrinsics.tobytes())
        if key not in cache:
            cache[key] = self._estimate_depth(images, intrinsics, frames, base_index), pose_scale
        result, reference_scale = cache[key]
        depth, confidence, features, depth_pose_scale = result
        # All bases share the same physical depths. Only their length unit changes.
        ratio = np.float32(pose_scale / reference_scale)
        return depth * ratio, confidence, features, depth_pose_scale

    @staticmethod
    def _warp_depth(depth, confidence, multiview, valid_canvas, theta, size):
        """Apply the RGB transform without mixing invalid/padded depth into valid pixels."""
        depth = torch.as_tensor(np.ascontiguousarray(depth), dtype=torch.float32)[:, None]
        confidence = torch.as_tensor(np.ascontiguousarray(confidence), dtype=torch.float32)[:, None]
        valid = torch.isfinite(depth) & (depth > 0) & torch.isfinite(confidence)
        valid &= F.interpolate(valid_canvas.float(), size=depth.shape[-2:], mode="nearest") > .5
        grid = F.affine_grid(theta, [len(depth), 1, *size], align_corners=False)
        def sample(value, mode="bilinear"):
            return F.grid_sample(value, grid, mode=mode, padding_mode="border", align_corners=False)
        weight = sample(valid.float())
        keep = (sample(valid.float(), "nearest") > .5) & (weight > 1e-8)
        warped = sample(torch.where(valid, depth, 0)) / weight.clamp_min(1e-8)
        depth = torch.where(keep, warped, -1)[:, 0].numpy()
        confidence = torch.where(keep, sample(torch.where(valid, confidence, 0)), 0)[:, 0].numpy()
        if multiview is not None:
            feature_size = tuple(
                max(1, round(target * feature / native))
                for target, feature, native in zip(size, multiview.shape[-2:], valid_canvas.shape[-2:])
            )
            grid = F.affine_grid(theta, [len(depth), multiview.shape[1], *feature_size], align_corners=False)
            multiview = sample(multiview.float()).to(multiview.dtype)
        return depth, confidence, multiview

    def read_instance(self, instance, *, prepared_selection, **unused):
        del unused
        frames = prepared_selection["context_frames"]
        base_index = int(prepared_selection["context_base_idx"])
        base_w2c = np.linalg.inv(frames[base_index]["c2w"]).astype(np.float32)
        for frame in frames:
            frame["c2w"] = (base_w2c @ frame["c2w"]).astype(np.float32)
        frames[base_index]["c2w"] = np.eye(4, dtype=np.float32)
        pose_scale = (
            normalize_spherical_pose_scale(frames, self.pose_orbit_radius)
            if self.pose_orbit_radius is not None else 1.0
        )

        pyramid, (native, native_k, valid_canvas, theta) = self._load_images(frames, base_index)
        start = time.perf_counter()
        print(
            f"[2/4] Depth estimation: start ({self.depth_source}, "
            f"{len(frames)} views, {native.shape[-1]}x{native.shape[-2]})",
            flush=True,
        )
        depths, confidence, multiview_feature, depth_pose_scale = self._scene_depth(
            native, native_k, frames, base_index, pose_scale
        )
        print(f"[2/4] Depth estimation: done ({time.perf_counter() - start:.2f}s)", flush=True)
        low_images, image_intrinsics = pyramid["low"], pyramid["low_k"]
        if self.image_mode == "resize":
            depths, confidence, multiview_feature = self._warp_depth(
                depths, confidence, multiview_feature, valid_canvas, theta, low_images.shape[-2:]
            )
        depth_intrinsics = image_intrinsics.numpy()
        if depth_pose_scale != 1.0:
            for frame in frames:
                frame["c2w"][:3, 3] *= np.float32(depth_pose_scale)

        c2w = np.stack([frame["c2w"] for frame in frames])
        base_h, base_w = (int(n) // self.voxel_plane_divisor for n in low_images.shape[-2:])
        top, left = frustum_padding(base_h, base_w, self.expand_FoV)
        points, frustum_mask = build_dense_world_points(
            depths,
            depth_intrinsics,
            c2w,
            frames[base_index]["normalized_intrinsic"],
            folded_frustum=self.folded_frustum,
            bounds=(-left / base_w, 1 + left / base_w, -top / base_h, 1 + top / base_h),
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
            "x_world_scale": torch.tensor(pose_scale * depth_pose_scale * scene_scale, dtype=torch.float32),
            "x_scene_scale": torch.tensor(scene_scale, dtype=torch.float32),
            "x_pose_scale": torch.tensor(pose_scale, dtype=torch.float32),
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

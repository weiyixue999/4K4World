"""Shared RGB/depth/camera processing for training and fixed-protocol Datasets.

Scene discovery and view selection belong to the concrete Dataset. This module
provides aligned RGB pyramids, online depth, geometry normalization and collation.
"""

from __future__ import annotations
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from fourk4world.utils.data_utils import load_balanced_group_indices
from .dataset_utils import (
    adaptive_depth_size,
    build_dense_world_points,
    build_online_render_masks,
    compute_scene_scale,
    filter_depth_confidence_with_rgb_edges,
    load_resized_image,
    pixel_intrinsic,
    resize_confidence,
    resize_depth,
    target_image_size,
)


def _normalized_intrinsic_matrix(values):
    fx, fy, cx, cy = np.asarray(values, dtype=np.float32)
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)


def _crop_normalized_intrinsic(
    values, *, resized_image_h, resized_image_w, image_h, image_w, crop_top, crop_left
):
    """Convert normalized intrinsics from the resized canvas to its crop."""
    fx, fy, cx, cy = np.asarray(values, dtype=np.float32)
    return np.asarray(
        [
            fx * resized_image_w / image_w,
            fy * resized_image_h / image_h,
            (cx * resized_image_w - crop_left) / image_w,
            (cy * resized_image_h - crop_top) / image_h,
        ],
        dtype=np.float32,
    )


def _load_aligned_disk_mask(
    frame,
    *,
    path_key,
    mask_name,
    resized_image_h,
    resized_image_w,
    image_h,
    image_w,
    crop_top,
    crop_left,
):
    """Load one binary mask with exactly the same geometry as RGB."""
    path = frame.get(path_key)
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(
            f"Dataset {mask_name} is required but missing for {frame['image_path']}: {path}"
        )
    with Image.open(path) as image:
        mask = image.convert("L")
        if bool(frame.get("rotate_clockwise", False)):
            mask = mask.transpose(Image.Transpose.ROTATE_270)
        if mask.size != (resized_image_w, resized_image_h):
            mask = mask.resize((resized_image_w, resized_image_h), Image.Resampling.NEAREST)
        array = np.asarray(mask, dtype=np.uint8)
    if (image_h, image_w) != (resized_image_h, resized_image_w):
        array = array[crop_top : crop_top + image_h, crop_left : crop_left + image_w]
    return torch.from_numpy(np.ascontiguousarray(array >= 128))[None]


def _load_disk_render_mask(frame, **geometry):
    return _load_aligned_disk_mask(
        frame, path_key="render_mask_path", mask_name="render mask", **geometry
    )


def erode_render_masks(masks: torch.Tensor, pixels: int) -> torch.Tensor:
    """Erode boolean render masks after their final resize/crop geometry.

    The function accepts ``[..., 1, H, W]`` so the same implementation serves
    context masks, target masks, ordinary datasets and the 2K/4K
    dataset. PyTorch min-pooling is expressed through negated max-pooling;
    padding preserves valid masks that touch an image border, matching formal
    evaluation's mask-erosion convention.
    """
    pixels = int(pixels)
    if pixels < 0:
        raise ValueError("render_mask_erosion_pixels must be non-negative")
    masks = masks.bool()
    if pixels == 0:
        return masks
    if masks.ndim < 3 or masks.shape[-3] != 1:
        raise ValueError(f"render masks must have shape [...,1,H,W], got {tuple(masks.shape)}")
    original_shape = masks.shape
    flat = masks.reshape(-1, 1, *masks.shape[-2:]).float()
    kernel_size = 2 * pixels + 1
    eroded = -F.max_pool2d(-flat, kernel_size=(1, kernel_size), stride=1, padding=(0, pixels))
    eroded = -F.max_pool2d(-eroded, kernel_size=(kernel_size, 1), stride=1, padding=(pixels, 0))
    return (eroded > 0.5).reshape(original_shape)


class FrustumDepth2VoxelDatasetBasic:
    """Common geometry and tensor construction, without training discovery."""

    DATASET_TYPES = ()

    def __init__(
        self,
        roots,
        *,
        dataset_types=("blendedmvs", "tartanair"),
        root_dataset_types=None,
        max_image_side=960,
        plane_downsample=2,
        center_crop_size=None,
        depth_downsample=None,
        depth_edge_rtol=0.05,
        min_image_short_side=0,
        estimate_loads=True,
        scene_path_contains=None,
        exclude_scene_paths=None,
        max_scenes=0,
        dataset_preprocess_args=None,
        scene_scale_ratio=15.0,
        resplat_depth_args=None,
        resplat_depth_edge_rtol=None,
        resplat_depth_edge_normal_degrees=30.0,
        resplat_depth_edge_kernel_size=3,
        resplat_depth_edge_canny_low=50,
        resplat_depth_edge_canny_high=150,
        resplat_depth_edge_canny_dilation_pixels=1,
        pi3x_depth_args=None,
        da3_depth_args=None,
        profile_io_timing=False,
        extra_scene_paths=None,
        extra_scene_dataset_type=None,
        render_mask_erosion_pixels=0,
        allow_empty_instances=False,
    ):
        if isinstance(roots, (str, os.PathLike)):
            roots = [roots]
        self.roots = [Path(root).expanduser().resolve() for root in roots]
        self.dataset_types = tuple((str(name).lower() for name in dataset_types))
        unknown = set(self.dataset_types) - set(self.DATASET_TYPES)
        if unknown:
            raise ValueError(
                f"Unsupported dataset types {sorted(unknown)}; expected {self.DATASET_TYPES}"
            )
        if root_dataset_types is None:
            self.root_dataset_types = None
        else:
            self.root_dataset_types = tuple((str(name).lower() for name in root_dataset_types))
            if len(self.root_dataset_types) != len(self.roots):
                raise ValueError(
                    f"root_dataset_types must have exactly one entry per root: got {len(self.root_dataset_types)} types for {len(self.roots)} roots"
                )
            unknown_root_types = set(self.root_dataset_types) - set(self.DATASET_TYPES)
            if unknown_root_types:
                raise ValueError(
                    f"Unsupported root dataset types {sorted(unknown_root_types)}; expected {self.DATASET_TYPES}"
                )
            disabled = set(self.root_dataset_types) - set(self.dataset_types)
            if disabled:
                raise ValueError(
                    f"root_dataset_types contains types disabled by dataset_types: {sorted(disabled)}"
                )
        self.max_image_side = int(max_image_side)
        self.plane_downsample = float(plane_downsample)
        if self.plane_downsample <= 0:
            raise ValueError("plane_downsample must be > 0")
        self.center_crop_size = (
            None
            if center_crop_size is None
            else (int(center_crop_size[0]), int(center_crop_size[1]))
        )
        self.depth_downsample = None if depth_downsample is None else float(depth_downsample)
        if self.depth_downsample is not None and self.depth_downsample <= 0:
            raise ValueError("depth_downsample must be > 0")
        self.resplat_depth_args = dict(resplat_depth_args or {})
        self.resplat_depth_edge_rtol = (
            None if resplat_depth_edge_rtol is None else float(resplat_depth_edge_rtol)
        )
        self.resplat_depth_edge_normal_degrees = float(resplat_depth_edge_normal_degrees)
        self.resplat_depth_edge_kernel_size = int(resplat_depth_edge_kernel_size)
        self.resplat_depth_edge_canny_low = int(resplat_depth_edge_canny_low)
        self.resplat_depth_edge_canny_high = int(resplat_depth_edge_canny_high)
        self.resplat_depth_edge_canny_dilation_pixels = int(
            resplat_depth_edge_canny_dilation_pixels
        )
        self.pi3x_depth_args = dict(pi3x_depth_args or {})
        self.da3_depth_args = dict(da3_depth_args or {})
        self.profile_io_timing = bool(profile_io_timing)
        self.render_mask_erosion_pixels = int(render_mask_erosion_pixels)
        if self.render_mask_erosion_pixels < 0:
            raise ValueError("render_mask_erosion_pixels must be non-negative")
        if extra_scene_paths is None:
            self.extra_scene_paths = ()
        elif isinstance(extra_scene_paths, (str, os.PathLike)):
            self.extra_scene_paths = (Path(extra_scene_paths).expanduser().resolve(),)
        else:
            self.extra_scene_paths = tuple(
                (Path(path).expanduser().resolve() for path in extra_scene_paths)
            )
        if extra_scene_dataset_type is None:
            if self.extra_scene_paths and len(self.dataset_types) != 1:
                raise ValueError("extra_scene_dataset_type is required with multiple dataset_types")
            self.extra_scene_dataset_type = (
                self.dataset_types[0] if self.extra_scene_paths else None
            )
        else:
            self.extra_scene_dataset_type = str(extra_scene_dataset_type).lower()
            if self.extra_scene_dataset_type not in self.dataset_types:
                raise ValueError("extra_scene_dataset_type must be enabled in dataset_types")
        self.resplat_depth_num_views = int(self.resplat_depth_args.pop("num_views", 8))
        self.pi3x_depth_num_views = int(self.pi3x_depth_args.pop("num_views", 8))
        self.da3_depth_num_views = int(self.da3_depth_args.pop("num_views", 8))
        if self.resplat_depth_num_views != 8:
            raise ValueError(
                "The released ReSplat 8-view depth option requires resplat_depth_args.num_views=8"
            )
        self.resplat_depth_provider = None
        self.pi3x_depth_provider = None
        self.da3_depth_provider = None
        self.scene_scale_ratio = float(scene_scale_ratio)
        if self.scene_scale_ratio <= 1.0:
            raise ValueError("scene_scale_ratio must be > 1")
        custom_preprocess_args = dataset_preprocess_args or {}
        self.preprocessors = {}
        for name in self.dataset_types:
            source_args = dict(custom_preprocess_args.get(name, {}))
            source_depth = str(source_args.pop("depth_source", "dataset")).lower()
            if source_depth not in {"dataset", "resplat", "pi3x", "da3"}:
                raise ValueError(f"Unsupported depth_source={source_depth!r} for dataset {name!r}")
            source_args.update(
                {
                    "view_depth_source": source_depth,
                    "view_online_num_views": {
                        "pi3x": self.pi3x_depth_num_views,
                        "da3": self.da3_depth_num_views,
                    }.get(source_depth, self.resplat_depth_num_views),
                }
            )
            self.preprocessors[name] = self._build_preprocessor(name, **source_args)
        if self.resplat_depth_args.get("return_multiview_feature", False):
            depth_sources = {
                preprocessor.view_depth_source for preprocessor in self.preprocessors.values()
            }
            if "resplat" in depth_sources and depth_sources != {"resplat"}:
                raise ValueError(
                    f"ReSplat multiview features require every enabled dataset to use depth_source=resplat, got {sorted(depth_sources)}"
                )
        self.requires_main_process_loading = any(
            (
                preprocessor.view_depth_source in {"resplat", "pi3x", "da3"}
                for preprocessor in self.preprocessors.values()
            )
        )
        self.depth_edge_rtol = None if depth_edge_rtol is None else float(depth_edge_rtol)
        self.min_image_short_side = int(min_image_short_side)
        if self.min_image_short_side < 0:
            raise ValueError("min_image_short_side must be non-negative")
        self.estimate_loads = bool(estimate_loads)
        if scene_path_contains is None:
            self.scene_path_contains = ()
        elif isinstance(scene_path_contains, str):
            self.scene_path_contains = (scene_path_contains,)
        else:
            self.scene_path_contains = tuple((str(value) for value in scene_path_contains))
        if exclude_scene_paths is None:
            self.exclude_scene_paths = ()
        elif isinstance(exclude_scene_paths, (str, os.PathLike)):
            self.exclude_scene_paths = (str(Path(exclude_scene_paths).expanduser().resolve()),)
        else:
            self.exclude_scene_paths = tuple(
                (str(Path(value).expanduser().resolve()) for value in exclude_scene_paths)
            )
        self._initialize_instances(max_scenes, allow_empty_instances)

    def _build_preprocessor(self, name, **kwargs):
        """The train/test/infer entry point owns its preprocessor factory."""
        raise NotImplementedError

    def _initialize_instances(self, max_scenes, allow_empty_instances):
        """Initialize shared state; each Dataset owns scene discovery."""
        self.instances = []
        self.loads = []

    def _get_resplat_depth_provider(self):
        if self.resplat_depth_provider is None:
            from .thirdparty.resplat_depth_provider import ReSplatDepthProvider

            self.resplat_depth_provider = ReSplatDepthProvider(**self.resplat_depth_args)
        return self.resplat_depth_provider

    def _get_pi3x_depth_provider(self):
        if self.pi3x_depth_provider is None:
            from .thirdparty.pi3x_depth_provider import Pi3XDepthProvider

            self.pi3x_depth_provider = Pi3XDepthProvider(
                num_views=self.pi3x_depth_num_views, **self.pi3x_depth_args
            )
        return self.pi3x_depth_provider

    def _get_da3_depth_provider(self):
        if self.da3_depth_provider is None:
            from .thirdparty.da3_depth_provider import DA3DepthProvider

            self.da3_depth_provider = DA3DepthProvider(
                num_views=self.da3_depth_num_views, **self.da3_depth_args
            )
        return self.da3_depth_provider

    def __len__(self):
        return len(self.instances)

    def _load_context_rgb(
        self,
        frames,
        *,
        resized_image_h,
        resized_image_w,
        image_h,
        image_w,
        crop_top,
        crop_left,
    ):
        """Load context RGB using the historical V2 image transform.

        Subclasses may override this narrow hook to provide additional image
        resolutions. The default path intentionally preserves the original
        ``images_4`` decode, crop and intrinsic arithmetic exactly.
        """
        images = []
        image_intrinsics = []
        for frame in frames:
            source_intrinsic = frame.get("_rgb_normalized_intrinsic", frame["normalized_intrinsic"])
            image, image_k = load_resized_image(
                frame.get("image_bytes", frame["image_path"]),
                source_intrinsic,
                resized_image_h,
                resized_image_w,
                rotate_clockwise=bool(frame.get("rotate_clockwise", False)),
            )
            if self.center_crop_size is not None:
                image = image[
                    :, crop_top : crop_top + image_h, crop_left : crop_left + image_w
                ].contiguous()
                frame["normalized_intrinsic"] = _crop_normalized_intrinsic(
                    source_intrinsic,
                    resized_image_h=resized_image_h,
                    resized_image_w=resized_image_w,
                    image_h=image_h,
                    image_w=image_w,
                    crop_top=crop_top,
                    crop_left=crop_left,
                )
                image_k = pixel_intrinsic(frame["normalized_intrinsic"], image_h, image_w)
            images.append(image)
            image_intrinsics.append(torch.from_numpy(image_k))
        return (images, image_intrinsics, {})

    def _load_target_rgb(
        self,
        frames,
        *,
        resized_image_h,
        resized_image_w,
        image_h,
        image_w,
        crop_top,
        crop_left,
    ):
        """Load targets with exactly the same resize/crop geometry as context."""
        images = []
        normalized_intrinsics = []
        image_intrinsics = []
        for frame in frames:
            source_intrinsic = frame.get("_rgb_normalized_intrinsic", frame["normalized_intrinsic"])
            image, _ = load_resized_image(
                frame.get("image_bytes", frame["image_path"]),
                source_intrinsic,
                resized_image_h,
                resized_image_w,
                rotate_clockwise=bool(frame.get("rotate_clockwise", False)),
            )
            if (image_h, image_w) != (resized_image_h, resized_image_w):
                image = image[
                    :, crop_top : crop_top + image_h, crop_left : crop_left + image_w
                ].contiguous()
            normalized = _crop_normalized_intrinsic(
                source_intrinsic,
                resized_image_h=resized_image_h,
                resized_image_w=resized_image_w,
                image_h=image_h,
                image_w=image_w,
                crop_top=crop_top,
                crop_left=crop_left,
            )
            frame["normalized_intrinsic"] = normalized
            images.append(image)
            normalized_intrinsics.append(_normalized_intrinsic_matrix(normalized))
            image_intrinsics.append(torch.from_numpy(pixel_intrinsic(normalized, image_h, image_w)))
        images = torch.stack(images).float()
        normalized_intrinsics = np.stack(normalized_intrinsics)
        return (images, normalized_intrinsics, image_intrinsics, {})

    def read_instance(
        self,
        instance,
        clip_generator=None,
        fixed_context_frame_ids=None,
        fixed_context_image_paths=None,
        fixed_context_source_indices=None,
        fixed_target_frame_ids=None,
        fixed_target_image_paths=None,
        fixed_base_frame_id=None,
        fixed_clip_view_count=None,
        load_targets=True,
        prepared_selection=None,
    ):
        timing_start = time.perf_counter()
        dataset_type = instance["type"]
        preprocessor = self.preprocessors[dataset_type]
        depth_source = preprocessor.view_depth_source
        scene_dir = instance["path"]
        selection = prepared_selection
        if selection is None:
            selection = preprocessor.prepare_views(
                scene_dir,
                generator=clip_generator,
                context_frame_ids=fixed_context_frame_ids,
                context_image_paths=fixed_context_image_paths,
                context_source_indices=fixed_context_source_indices,
                target_frame_ids=fixed_target_frame_ids,
                target_image_paths=fixed_target_image_paths,
                fixed_base_frame_id=fixed_base_frame_id,
                fixed_clip_view_count=fixed_clip_view_count,
                load_targets=load_targets,
            )
        timing_after_view_prepare = time.perf_counter()
        frames = selection["context_frames"]
        base_idx = int(selection["context_base_idx"])
        target_frames = selection["target_frames"]
        view_selection_mode = str(selection.get("view_selection_mode", "legacy"))
        equal_context_target = bool(selection.get("target_equals_context", False))
        load_disk_render_masks = bool(selection.get("load_disk_render_masks", False))
        if equal_context_target and (
            target_frames is None
            or len(target_frames) != len(frames)
            or any((target is not context for target, context in zip(target_frames, frames)))
        ):
            raise RuntimeError(
                "equal view selection requires target_frames to be the same ordered frame objects as context_frames"
            )
        base_w2c = np.linalg.inv(frames[base_idx]["c2w"]).astype(np.float32)
        pose_frames = list(frames)
        if target_frames is not None:
            known = {id(frame) for frame in pose_frames}
            pose_frames.extend((frame for frame in target_frames if id(frame) not in known))
        for frame in pose_frames:
            frame["c2w"] = (base_w2c @ frame["c2w"]).astype(np.float32)
            frame["_rgb_normalized_intrinsic"] = np.asarray(
                frame["normalized_intrinsic"], dtype=np.float32
            ).copy()
        frames[base_idx]["c2w"] = np.eye(4, dtype=np.float32)
        resized_image_h, resized_image_w = target_image_size(
            frames[base_idx].get("image_bytes", frames[base_idx]["image_path"]),
            self.max_image_side,
            rotate_clockwise=bool(frames[base_idx].get("rotate_clockwise", False)),
        )
        if self.center_crop_size is not None and (
            self.center_crop_size[0] > resized_image_h or self.center_crop_size[1] > resized_image_w
        ):
            upscale = max(
                self.center_crop_size[0] / resized_image_h,
                self.center_crop_size[1] / resized_image_w,
            )
            resized_image_h = int(round(resized_image_h * upscale))
            resized_image_w = int(round(resized_image_w * upscale))
        if self.center_crop_size is None:
            image_h, image_w = (resized_image_h, resized_image_w)
            crop_top = crop_left = 0
        else:
            image_h, image_w = self.center_crop_size
            if image_h > resized_image_h or image_w > resized_image_w:
                raise RuntimeError(
                    f"center crop {image_h}x{image_w} exceeds resized image {resized_image_h}x{resized_image_w}"
                )
            crop_top = (resized_image_h - image_h) // 2
            crop_left = (resized_image_w - image_w) // 2
        images, image_intrinsics, context_rgb_extra = self._load_context_rgb(
            frames,
            resized_image_h=resized_image_h,
            resized_image_w=resized_image_w,
            image_h=image_h,
            image_w=image_w,
            crop_top=crop_top,
            crop_left=crop_left,
        )
        c2ws = []
        depths = []
        confidences = []
        depth_intrinsics = []
        depth_hw = None
        multiview_feature = None
        for frame in frames:
            c2ws.append(torch.from_numpy(frame["c2w"]))
        timing_after_context_images = time.perf_counter()
        target_images = None
        target_normalized_intrinsics = None
        target_image_intrinsics = None
        target_render_masks = None
        target_rgb_extra = {}
        load_full_target_pool = target_frames is not None and (not equal_context_target)
        if load_full_target_pool:
            (
                target_images,
                target_normalized_intrinsics,
                target_image_intrinsics,
                target_rgb_extra,
            ) = self._load_target_rgb(
                target_frames,
                resized_image_h=resized_image_h,
                resized_image_w=resized_image_w,
                image_h=image_h,
                image_w=image_w,
                crop_top=crop_top,
                crop_left=crop_left,
            )
        timing_after_target_rgb = time.perf_counter()
        if load_disk_render_masks:
            if target_frames is None:
                raise RuntimeError(f"{view_selection_mode} requires target frames for disk masks")
            target_render_masks = torch.stack(
                [
                    _load_disk_render_mask(
                        frame,
                        resized_image_h=resized_image_h,
                        resized_image_w=resized_image_w,
                        image_h=image_h,
                        image_w=image_w,
                        crop_top=crop_top,
                        crop_left=crop_left,
                    )
                    for frame in target_frames
                ]
            ).bool()
        timing_after_target_images = time.perf_counter()
        if depth_source in {"resplat"}:
            timing_depth_start = time.perf_counter()
            depth_provider = self._get_resplat_depth_provider()
            normalized_intrinsics = np.stack(
                [_normalized_intrinsic_matrix(frame["normalized_intrinsic"]) for frame in frames]
            )
            prepared_images, normalized_intrinsics = depth_provider.prepare_inputs(
                torch.stack(images).float(), normalized_intrinsics
            )
            if target_images is not None:
                target_images, target_normalized_intrinsics = (
                    depth_provider.prepare_supervision_inputs(
                        target_images, target_normalized_intrinsics
                    )
                )
            if target_render_masks is not None:
                target_render_masks = depth_provider.prepare_masks(target_render_masks)
            images = list(prepared_images.unbind(0))
            image_h, image_w = map(int, prepared_images.shape[-2:])
            image_intrinsics = []
            for frame, intrinsic in zip(frames, normalized_intrinsics):
                normalized_values = np.asarray(
                    [
                        intrinsic[0, 0],
                        intrinsic[1, 1],
                        intrinsic[0, 2],
                        intrinsic[1, 2],
                    ],
                    dtype=np.float32,
                )
                frame["normalized_intrinsic"] = normalized_values
                image_intrinsics.append(
                    torch.from_numpy(pixel_intrinsic(normalized_values, image_h, image_w))
                )
            target_image_intrinsics = None
            if target_images is not None:
                target_image_intrinsics = []
                for frame, intrinsic in zip(target_frames, target_normalized_intrinsics):
                    normalized_values = np.asarray(
                        [
                            intrinsic[0, 0],
                            intrinsic[1, 1],
                            intrinsic[0, 2],
                            intrinsic[1, 2],
                        ],
                        dtype=np.float32,
                    )
                    frame["normalized_intrinsic"] = normalized_values
                    target_image_intrinsics.append(
                        torch.from_numpy(pixel_intrinsic(normalized_values, image_h, image_w))
                    )
            timing_after_depth_prepare = time.perf_counter()
            provider_args = {}
            depth_result = depth_provider(
                prepared_images,
                normalized_intrinsics,
                np.stack([frame["c2w"] for frame in frames]),
                **provider_args,
            )
            timing_after_depth_forward = time.perf_counter()
            depth_array = depth_result["depth"]
            confidence_array = depth_result["confidence"]
            multiview_feature = depth_result["multiview_feature"]
            for depth, confidence, frame in zip(depth_array, confidence_array, frames):
                if bool(frame.get("rotate_clockwise", False)):
                    raise RuntimeError(
                        "rotate_clockwise scenes are not supported with online depth"
                    )
                depth_h, depth_w = depth.shape
                depths.append(np.ascontiguousarray(depth, dtype=np.float32))
                confidences.append(np.ascontiguousarray(confidence, dtype=np.float32))
                depth_intrinsics.append(
                    pixel_intrinsic(frame["normalized_intrinsic"], depth_h, depth_w)
                )
            depth_hw = tuple(depths[0].shape)
            if self.resplat_depth_edge_rtol is not None:
                confidence_array = filter_depth_confidence_with_rgb_edges(
                    confidence_array,
                    depth_array,
                    np.stack(depth_intrinsics),
                    torch.stack(images),
                    depth_rtol=self.resplat_depth_edge_rtol,
                    normal_tol_deg=self.resplat_depth_edge_normal_degrees,
                    kernel_size=self.resplat_depth_edge_kernel_size,
                    canny_low=self.resplat_depth_edge_canny_low,
                    canny_high=self.resplat_depth_edge_canny_high,
                    canny_dilation_pixels=self.resplat_depth_edge_canny_dilation_pixels,
                )
            timing_after_depth = time.perf_counter()
        elif depth_source in {"pi3x", "da3"}:
            timing_depth_start = time.perf_counter()
            depth_provider = {
                "pi3x": self._get_pi3x_depth_provider,
                "da3": self._get_da3_depth_provider,
            }[depth_source]()
            normalized_intrinsics = np.stack(
                [_normalized_intrinsic_matrix(frame["normalized_intrinsic"]) for frame in frames]
            )
            prepared_images, normalized_intrinsics = depth_provider.prepare_inputs(
                torch.stack(images).float(), normalized_intrinsics
            )
            if target_images is not None:
                target_images, target_normalized_intrinsics = (
                    depth_provider.prepare_supervision_inputs(
                        target_images, target_normalized_intrinsics
                    )
                )
            images = list(prepared_images.unbind(0))
            image_h, image_w = map(int, prepared_images.shape[-2:])
            image_intrinsics = []
            for frame, intrinsic in zip(frames, normalized_intrinsics):
                normalized_values = np.asarray(
                    [
                        intrinsic[0, 0],
                        intrinsic[1, 1],
                        intrinsic[0, 2],
                        intrinsic[1, 2],
                    ],
                    dtype=np.float32,
                )
                frame["normalized_intrinsic"] = normalized_values
                image_intrinsics.append(
                    torch.from_numpy(pixel_intrinsic(normalized_values, image_h, image_w))
                )
            if target_images is not None:
                target_image_intrinsics = [
                    torch.from_numpy(
                        pixel_intrinsic(
                            np.asarray(
                                [
                                    intrinsic[0, 0],
                                    intrinsic[1, 1],
                                    intrinsic[0, 2],
                                    intrinsic[1, 2],
                                ],
                                dtype=np.float32,
                            ),
                            image_h,
                            image_w,
                        )
                    )
                    for frame, intrinsic in zip(target_frames, target_normalized_intrinsics)
                ]
            depth_array, confidence_array, depth_info = depth_provider(
                prepared_images,
                normalized_intrinsics,
                np.stack([frame["c2w"] for frame in frames]),
                base_index=base_idx,
                inputs_prepared=True,
            )
            if depth_source == "pi3x":
                pose_scale = float(depth_info.get("gt_translation_scale_to_pi3x", 1.0))
                if depth_provider.scale_gt_pose_to_pi3x and pose_scale != 1.0:
                    for frame in pose_frames:
                        frame["c2w"][:3, 3] *= np.float32(pose_scale)
                    c2ws = [torch.from_numpy(frame["c2w"]) for frame in frames]
            for depth, confidence, frame in zip(depth_array, confidence_array, frames):
                if bool(frame.get("rotate_clockwise", False)):
                    raise RuntimeError(
                        f"rotate_clockwise scenes are not supported with depth_source={depth_source}"
                    )
                depth_h, depth_w = depth.shape
                depths.append(np.ascontiguousarray(depth, dtype=np.float32))
                confidences.append(np.ascontiguousarray(confidence, dtype=np.float32))
                depth_intrinsics.append(
                    pixel_intrinsic(frame["normalized_intrinsic"], depth_h, depth_w)
                )
            depth_hw = tuple(depths[0].shape)
            timing_after_depth = time.perf_counter()
        else:
            configured_depth_size = (
                None
                if self.depth_downsample is None
                else (
                    max(1, int(image_h / self.depth_downsample)),
                    max(1, int(image_w / self.depth_downsample)),
                )
            )
            for frame in frames:
                depth = preprocessor.read_depth(
                    frame,
                    target_size=None
                    if self.center_crop_size is not None
                    else configured_depth_size
                    if configured_depth_size is not None
                    else preprocessor.depth_target_size(image_h, image_w),
                )
                if bool(frame.get("rotate_clockwise", False)):
                    depth = np.ascontiguousarray(np.rot90(depth, k=-1))
                if self.center_crop_size is not None:
                    depth_h_native, depth_w_native = depth.shape
                    depth_top = int(round(crop_top * depth_h_native / resized_image_h))
                    depth_left = int(round(crop_left * depth_w_native / resized_image_w))
                    depth_crop_h = int(round(image_h * depth_h_native / resized_image_h))
                    depth_crop_w = int(round(image_w * depth_w_native / resized_image_w))
                    depth = np.ascontiguousarray(
                        depth[
                            depth_top : depth_top + depth_crop_h,
                            depth_left : depth_left + depth_crop_w,
                        ]
                    )
                adaptive_depth_hw = (
                    configured_depth_size
                    if configured_depth_size is not None
                    else adaptive_depth_size(depth.shape, image_h, image_w)
                )
                if tuple(depth.shape) != adaptive_depth_hw:
                    depth = resize_depth(depth, adaptive_depth_hw)
                if depth_hw is None:
                    depth_hw = tuple(depth.shape)
                elif tuple(depth.shape) != depth_hw:
                    depth = resize_depth(depth, depth_hw)
                if "conf_path" in frame or "confidence" in frame:
                    confidence = preprocessor.read_confidence(frame)
                    if bool(frame.get("rotate_clockwise", False)):
                        confidence = np.ascontiguousarray(np.rot90(confidence, k=-1))
                    if tuple(confidence.shape) != tuple(depth.shape):
                        confidence = resize_confidence(confidence, depth.shape)
                else:
                    confidence = np.ones_like(depth, dtype=np.float32)
                depth_h, depth_w = depth.shape
                depth_k = pixel_intrinsic(frame["normalized_intrinsic"], depth_h, depth_w)
                depths.append(depth)
                confidences.append(confidence)
                depth_intrinsics.append(depth_k)
            timing_after_depth = time.perf_counter()
        if depth_source in {"resplat", "pi3x", "da3"} and any(
            (frame.get("depth_foreground_mask_path") is not None for frame in frames)
        ):
            for index, frame in enumerate(frames):
                foreground = _load_aligned_disk_mask(
                    frame,
                    path_key="depth_foreground_mask_path",
                    mask_name="depth foreground mask",
                    resized_image_h=resized_image_h,
                    resized_image_w=resized_image_w,
                    image_h=image_h,
                    image_w=image_w,
                    crop_top=crop_top,
                    crop_left=crop_left,
                )
                if tuple(foreground.shape[-2:]) != tuple(depths[index].shape):
                    foreground = F.interpolate(
                        foreground[None].float(),
                        size=tuple(depths[index].shape),
                        mode="nearest",
                    )[0].bool()
                valid = foreground[0].numpy()
                depths[index][~valid] = -1.0
                confidences[index][~valid] = 0.0
        confidence_array = np.stack(confidences)
        if depth_source == "dataset":
            confidence_array = preprocessor.refine_confidence(
                confidence_array,
                np.stack(depths),
                np.stack(depth_intrinsics),
                np.stack([frame["c2w"] for frame in frames]),
                self.depth_edge_rtol,
            )
        pcd, frustum_mask = build_dense_world_points(
            depths,
            depth_intrinsics,
            [frame["c2w"] for frame in frames],
            frames[base_idx]["normalized_intrinsic"],
        )
        geometric_frustum_mask = frustum_mask.copy()
        online_render_masks = build_online_render_masks(
            geometric_frustum_mask, image_h=image_h, image_w=image_w
        )
        timing_after_point_geometry = time.perf_counter()
        confidence_valid = np.isfinite(confidence_array) & (confidence_array > 0.0)
        frustum_mask &= confidence_valid[..., None]
        pcd[~frustum_mask[..., 0]] = 0.0
        valid_z = pcd[..., 2][frustum_mask[..., 0]]
        if valid_z.size == 0:
            raise RuntimeError(f"No valid point remains in the base frustum for {scene_dir}")
        if dataset_type in {
            "bedlam",
            "dl3dv",
            "dl3dv_selected",
            "dl3dv_selected_2k",
            "dl3dv_selected_4k",
            "dl3dv_selected2",
            "dtu_2k",
        }:
            base_depth = np.asarray(depths[base_idx], dtype=np.float64)
            base_valid = (
                np.isfinite(base_depth)
                & (base_depth > 0.0)
                & np.asarray(confidence_valid[base_idx], dtype=bool)
            )
            if not np.any(base_valid):
                raise RuntimeError(f"No valid base-image depth remains for scene {scene_dir}")
            scene_scale = 1.0 / max(float(base_depth[base_valid].min()), 1e-12)
        else:
            scene_scale, _ = compute_scene_scale(valid_z, self.scene_scale_ratio)
        pcd *= np.float32(scene_scale)
        for frame in pose_frames:
            frame["c2w"][:3, 3] *= np.float32(scene_scale)
        c2ws = [torch.from_numpy(frame["c2w"]) for frame in frames]
        plane_h = max(1, int(image_h / self.plane_downsample))
        plane_w = max(1, int(image_w / self.plane_downsample))
        plane_intrinsic = pixel_intrinsic(
            frames[base_idx]["normalized_intrinsic"], plane_h, plane_w
        )
        pcd_tensor = torch.from_numpy(pcd)
        mask_tensor = torch.from_numpy(frustum_mask)
        timing_before_mask_erode = time.perf_counter()
        online_render_masks = erode_render_masks(
            online_render_masks, self.render_mask_erosion_pixels
        )
        if target_render_masks is not None:
            target_render_masks = erode_render_masks(
                target_render_masks, self.render_mask_erosion_pixels
            )
        timing_after_mask_erode = time.perf_counter()
        result = {
            "x_ref_image": torch.stack(images).float(),
            "x_intrinsic": torch.from_numpy(plane_intrinsic).float(),
            "x_image_intrinsic": torch.stack(image_intrinsics).float(),
            "x_c2w": torch.stack(c2ws).float(),
            "x_ref_view_idx": torch.tensor(base_idx, dtype=torch.long),
            "pcd": pcd_tensor.float(),
            "frustum_mask": mask_tensor.bool(),
            "pcd_conf": torch.from_numpy(confidence_array[..., None]).float(),
            "x_render_mask": online_render_masks,
            "x_dataset_type": frames[0].get("source_dataset_type", dataset_type),
            "x_path": str(frames[0].get("source_path", scene_dir)),
            "x_image_paths": [str(frame["image_path"]) for frame in frames],
            "x_view_selection_mode": view_selection_mode,
            "x_scene_scale": torch.tensor(scene_scale, dtype=torch.float32),
        }
        result.update(context_rgb_extra)
        if multiview_feature is not None:
            result["x_multiview_feature"] = multiview_feature
        if equal_context_target:
            result.update(
                {
                    "x_target_ref_image": result["x_ref_image"],
                    "x_target_image_intrinsic": result["x_image_intrinsic"],
                    "x_target_c2w": result["x_c2w"],
                    "x_target_image_paths": result["x_image_paths"],
                    "x_target_render_mask": target_render_masks
                    if target_render_masks is not None
                    else result["x_render_mask"],
                    "x_target_equals_context": True,
                }
            )
        if target_images is not None:
            has_targets = bool(target_frames)
            result.update(
                {
                    "x_target_ref_image": target_images.float(),
                    "x_target_image_intrinsic": torch.stack(target_image_intrinsics).float()
                    if has_targets
                    else torch.empty((0, 4), dtype=torch.float32),
                    "x_target_c2w": torch.stack(
                        [torch.from_numpy(frame["c2w"]) for frame in target_frames]
                    ).float()
                    if has_targets
                    else torch.empty((0, 4, 4), dtype=torch.float32),
                    "x_target_image_paths": [str(frame["image_path"]) for frame in target_frames],
                    "x_target_equals_context": False,
                }
            )
            result.update(target_rgb_extra)
            if target_render_masks is not None:
                result["x_target_render_mask"] = target_render_masks
        if self.profile_io_timing:
            timing_end = time.perf_counter()
            depth_start = (
                timing_depth_start
                if depth_source in {"resplat", "pi3x", "da3"}
                else timing_after_target_images
            )
            rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
            fields = [
                f"rank={rank}",
                f"scene={Path(scene_dir).name}",
                f"view_prepare={timing_after_view_prepare - timing_start:.4f}s",
                f"context_rgb_io_decode={timing_after_context_images - timing_after_view_prepare:.4f}s",
                f"target_rgb_io_decode={timing_after_target_rgb - timing_after_context_images:.4f}s",
                f"target_mask_io_decode={timing_after_target_images - timing_after_target_rgb:.4f}s",
                f"depth={timing_after_depth - depth_start:.4f}s",
                f"point_geometry={timing_after_point_geometry - timing_after_depth:.4f}s",
                f"geometry_finalize={timing_before_mask_erode - timing_after_point_geometry:.4f}s",
                f"mask_erode={timing_after_mask_erode - timing_before_mask_erode:.4f}s",
                f"pack={timing_end - timing_after_mask_erode:.4f}s",
                f"total={timing_end - timing_start:.4f}s",
            ]
            if depth_source == "resplat":
                fields[7:7] = [
                    f"resplat_prepare={timing_after_depth_prepare - timing_depth_start:.4f}s",
                    f"resplat_forward={timing_after_depth_forward - timing_after_depth_prepare:.4f}s",
                    f"resplat_post={timing_after_depth - timing_after_depth_forward:.4f}s",
                ]
            print("[dataset-io-profile] " + " ".join(fields), flush=True)
        return result

    @staticmethod
    def collate_fn(batch, split_size=None):
        groups = (
            [list(range(len(batch)))]
            if split_size is None
            else load_balanced_group_indices(
                [int(item["frustum_mask"].sum()) for item in batch], int(split_size)
            )
        )
        packs = []
        for group in groups:
            items = [batch[index] for index in group]
            pack = {}
            equal_context_target = all(
                (bool(item.get("x_target_equals_context", False)) for item in items)
            )
            equal_aliases = {
                "x_target_ref_image": "x_ref_image",
                "x_target_image_intrinsic": "x_image_intrinsic",
                "x_target_c2w": "x_c2w",
                "x_target_image_paths": "x_image_paths",
                "x_target_render_mask": "x_render_mask",
            }
            for key, first in items[0].items():
                if equal_context_target and key in equal_aliases:
                    continue
                if torch.is_tensor(first):
                    shapes = [tuple(item[key].shape) for item in items]
                    if len(set(shapes)) != 1:
                        raise RuntimeError(
                            f"Batch items have different {key} shapes {shapes}. Use batch_size_per_gpu=1 for variable-resolution scenes."
                        )
                    pack[key] = torch.stack([item[key] for item in items])
                else:
                    pack[key] = [item[key] for item in items]
            if equal_context_target:
                for target_key, context_key in equal_aliases.items():
                    pack[target_key] = pack[context_key]
            packs.append(pack)
        return packs[0] if split_size is None else packs

    def __str__(self):
        return f"FrustumDepth2VoxelDatasetBasic(roots={[str(root) for root in self.roots]}, types={self.dataset_types}, scenes={len(self)}, max_image_side={self.max_image_side}, plane_downsample={self.plane_downsample:g})"


def _add_scaled_rgb_interface(
    result,
    *,
    context_image_key,
    context_intrinsic_key,
    context_mask_key,
    target_image_key,
    target_intrinsic_key,
    target_mask_key,
):
    """Derive one RGB level's intrinsics/masks from canonical low-res data."""
    low_hw = tuple(map(int, result["x_ref_image"].shape[-2:]))
    context = result[context_image_key]
    context_hw = tuple(map(int, context.shape[-2:]))
    result[context_intrinsic_key] = FrustumDepth2Voxel2KDatasetBasic._scale_intrinsics(
        result["x_image_intrinsic"], low_hw, context_hw
    )
    if result.get("x_render_mask") is not None:
        result[context_mask_key] = FrustumDepth2Voxel2KDatasetBasic._resize_mask(
            result["x_render_mask"], context_hw
        )
    if bool(result.get("x_target_equals_context", False)):
        result[target_image_key] = context
        result[target_intrinsic_key] = result[context_intrinsic_key]
        if context_mask_key in result:
            result[target_mask_key] = result[context_mask_key]
        return result
    target = result.get(target_image_key)
    if target is not None:
        target_hw = tuple(map(int, target.shape[-2:]))
        result[target_intrinsic_key] = FrustumDepth2Voxel2KDatasetBasic._scale_intrinsics(
            result["x_target_image_intrinsic"],
            tuple(result["x_target_ref_image"].shape[-2:]),
            target_hw,
        )
        if result.get("x_target_render_mask") is not None:
            result[target_mask_key] = FrustumDepth2Voxel2KDatasetBasic._resize_mask(
                result["x_target_render_mask"], target_hw
            )
    return result


def _collate_equal_rgb_aliases(batch, split_size, aliases):
    """Avoid stacking aliased context/target RGB levels twice."""
    equal = all((bool(item.get("x_target_equals_context", False)) for item in batch))
    if not equal:
        return FrustumDepth2VoxelDatasetBasic.collate_fn(batch, split_size)
    stripped = []
    for item in batch:
        copy = dict(item)
        for target_key in aliases:
            copy.pop(target_key, None)
        stripped.append(copy)
    packed = FrustumDepth2VoxelDatasetBasic.collate_fn(stripped, split_size)
    packs = packed if split_size is not None else [packed]
    for pack in packs:
        for target_key, context_key in aliases.items():
            if context_key in pack:
                pack[target_key] = pack[context_key]
    return packs if split_size is not None else packs[0]


class FrustumDepth2Voxel2KDatasetBasic(FrustumDepth2VoxelDatasetBasic):
    """Add aligned images_2 RGB, with an explicit upsampled images_4 fallback."""

    DATASET_TYPE = "dl3dv_selected_2k"
    value_range = (0.0, 1.0)

    def __init__(self, roots, *, image_2k_max_side=1920, **kwargs):
        dataset_types = tuple(
            (str(name).lower() for name in kwargs.get("dataset_types", (self.DATASET_TYPE,)))
        )
        if dataset_types != (self.DATASET_TYPE,):
            raise ValueError(
                f"FrustumDepth2Voxel2KDatasetBasic only accepts dataset_types=['{self.DATASET_TYPE}']; got {dataset_types}"
            )
        kwargs["dataset_types"] = dataset_types
        self.image_2k_max_side = int(image_2k_max_side)
        if self.image_2k_max_side <= 0:
            raise ValueError("image_2k_max_side must be positive")
        super().__init__(roots, **kwargs)
        if self.DATASET_TYPE == "dl3dv_selected_2k":
            self.preprocessors["dl3dv_selected"] = self.preprocessors[self.DATASET_TYPE]
        if self.image_2k_max_side <= self.max_image_side:
            raise ValueError(
                f"image_2k_max_side must exceed max_image_side, got {self.image_2k_max_side} <= {self.max_image_side}"
            )
        if self.center_crop_size is None:
            raise ValueError(
                "FrustumDepth2Voxel2KDatasetBasic requires center_crop_size so the images_2 and network-A crops share explicit geometry"
            )

    @staticmethod
    def _resize_to_long_side(height, width, long_side):
        """Resize in either direction so the longest side equals ``long_side``."""
        scale = float(long_side) / max(int(height), int(width))
        target_h = max(2, int(round(height * scale)))
        target_w = max(2, int(round(width * scale)))
        target_h -= target_h % 2
        target_w -= target_w % 2
        return (target_h, target_w)

    def _load_image_pair(
        self,
        frame,
        *,
        resized_image_h,
        resized_image_w,
        image_h,
        image_w,
        crop_top,
        crop_left,
    ):
        """Decode one images_2 frame and derive both aligned resolutions."""
        path = frame.get("image_2k_path")
        if path is None:
            raise RuntimeError("2K preprocessor did not attach image_2k_path")
        with Image.open(path) as source:
            source_w, source_h = source.size
            if source_h > source_w:
                raise RuntimeError(f"Portrait 2K RGB must have been filtered: {path}")
            image_2k_full_h, image_2k_full_w = self._resize_to_long_side(
                source_h, source_w, self.image_2k_max_side
            )
            image_2k_top = int(round(crop_top * image_2k_full_h / resized_image_h))
            image_2k_left = int(round(crop_left * image_2k_full_w / resized_image_w))
            image_2k_bottom = int(round((crop_top + image_h) * image_2k_full_h / resized_image_h))
            image_2k_right = int(round((crop_left + image_w) * image_2k_full_w / resized_image_w))
            image_2k_bottom = min(max(image_2k_bottom, image_2k_top + 1), image_2k_full_h)
            image_2k_right = min(max(image_2k_right, image_2k_left + 1), image_2k_full_w)
            image_2k_h = image_2k_bottom - image_2k_top
            image_2k_w = image_2k_right - image_2k_left
            image_2k = source.convert("RGB")
            if image_2k.size != (image_2k_full_w, image_2k_full_h):
                image_2k = image_2k.resize(
                    (image_2k_full_w, image_2k_full_h), Image.Resampling.LANCZOS
                )
            image_2k = image_2k.crop((image_2k_left, image_2k_top, image_2k_right, image_2k_bottom))
            low_image = image_2k.resize((image_w, image_h), Image.Resampling.LANCZOS)
            image_2k_array = np.array(image_2k, dtype=np.uint8, copy=True)
            low_array = np.array(low_image, dtype=np.float32, copy=True) / 255.0
        image_2k_tensor = torch.from_numpy(image_2k_array).permute(2, 0, 1).contiguous()
        low_tensor = torch.from_numpy(low_array).permute(2, 0, 1).contiguous()
        low_normalized = _crop_normalized_intrinsic(
            frame.get("_rgb_normalized_intrinsic", frame["normalized_intrinsic"]),
            resized_image_h=resized_image_h,
            resized_image_w=resized_image_w,
            image_h=image_h,
            image_w=image_w,
            crop_top=crop_top,
            crop_left=crop_left,
        )
        frame["normalized_intrinsic"] = low_normalized
        low_k = torch.from_numpy(pixel_intrinsic(low_normalized, image_h, image_w))
        image_2k_k = self._scale_intrinsics(low_k, (image_h, image_w), (image_2k_h, image_2k_w))
        return (low_tensor, low_k, image_2k_tensor, image_2k_k)

    def _load_context_rgb(self, frames, **geometry):
        pairs = [self._load_image_pair(frame, **geometry) for frame in frames]
        return (
            [pair[0] for pair in pairs],
            [pair[1] for pair in pairs],
            {
                "x_2k_ref_image": torch.stack([pair[2] for pair in pairs]),
                "x_2k_image_intrinsic": torch.stack([pair[3] for pair in pairs]).float(),
            },
        )

    def _load_target_rgb(self, frames, **geometry):
        if not frames:
            image_h = int(geometry["image_h"])
            image_w = int(geometry["image_w"])
            scale = float(self.image_2k_max_side) / float(self.max_image_side)
            image_2k_h = int(round(image_h * scale))
            image_2k_w = int(round(image_w * scale))
            return (
                torch.empty((0, 3, image_h, image_w), dtype=torch.float32),
                np.empty((0, 3, 3), dtype=np.float32),
                [],
                {
                    "x_2k_target_ref_image": torch.empty(
                        (0, 3, image_2k_h, image_2k_w), dtype=torch.uint8
                    ),
                    "x_2k_target_image_intrinsic": torch.empty((0, 4), dtype=torch.float32),
                },
            )
        pairs = [self._load_image_pair(frame, **geometry) for frame in frames]
        low_images = torch.stack([pair[0] for pair in pairs]).float()
        normalized_intrinsics = np.stack(
            [_normalized_intrinsic_matrix(frame["normalized_intrinsic"]) for frame in frames]
        )
        return (
            low_images,
            normalized_intrinsics,
            [pair[1] for pair in pairs],
            {
                "x_2k_target_ref_image": torch.stack([pair[2] for pair in pairs]),
                "x_2k_target_image_intrinsic": torch.stack([pair[3] for pair in pairs]).float(),
            },
        )

    @staticmethod
    def _scale_intrinsics(intrinsics, low_hw, high_hw):
        low_h, low_w = low_hw
        high_h, high_w = high_hw
        scale = intrinsics.new_tensor(
            [high_w / low_w, high_h / low_h, high_w / low_w, high_h / low_h]
        )
        return intrinsics * scale

    @staticmethod
    def _resize_mask(mask, high_hw):
        if mask is None:
            return None
        dtype = mask.dtype
        resized = F.interpolate(mask.float(), size=high_hw, mode="nearest")
        return resized.bool() if dtype == torch.bool else resized.to(dtype=dtype)

    def _add_2k_interface(self, result):
        return _add_scaled_rgb_interface(
            result,
            context_image_key="x_2k_ref_image",
            context_intrinsic_key="x_2k_image_intrinsic",
            context_mask_key="x_2k_render_mask",
            target_image_key="x_2k_target_ref_image",
            target_intrinsic_key="x_2k_target_image_intrinsic",
            target_mask_key="x_2k_target_render_mask",
        )

    def read_instance(self, *args, **kwargs):
        return self._add_2k_interface(super().read_instance(*args, **kwargs))

    @staticmethod
    def collate_fn(batch, split_size=None):
        """Preserve context/target aliases without stacking 2K RGB twice."""
        aliases = {
            "x_2k_target_ref_image": "x_2k_ref_image",
            "x_2k_target_image_intrinsic": "x_2k_image_intrinsic",
            "x_2k_target_render_mask": "x_2k_render_mask",
        }
        return _collate_equal_rgb_aliases(batch, split_size, aliases)

    def __str__(self):
        return f"FrustumDepth2Voxel2KDatasetBasic(roots={[str(root) for root in self.roots]}, scenes={len(self)}, low_max_side={self.max_image_side}, image_2k_max_side={self.image_2k_max_side})"


class FrustumDepth2Voxel4KDatasetBasic(FrustumDepth2Voxel2KDatasetBasic):
    """Read native RGB once and return aligned 960P, 2K and 4K tensors."""

    DATASET_TYPE = "dl3dv_selected_4k"

    def __init__(self, roots, *, image_2k_max_side=1920, image_4k_max_side=3840, **kwargs):
        self.image_4k_max_side = int(image_4k_max_side)
        super().__init__(roots, image_2k_max_side=image_2k_max_side, **kwargs)
        if self.image_2k_max_side != 2 * self.max_image_side:
            raise ValueError("2K long side must be exactly 2x the Network-A long side")
        if self.image_4k_max_side != 4 * self.max_image_side:
            raise ValueError("4K long side must be exactly 4x the Network-A long side")

    def _load_image_pyramid(
        self,
        frame,
        *,
        resized_image_h,
        resized_image_w,
        image_h,
        image_w,
        crop_top,
        crop_left,
    ):
        """Decode one native frame and derive one shared geometric crop."""
        path = frame.get("image_4k_path")
        if path is None:
            raise RuntimeError("4K preprocessor did not attach the native RGB path")
        with Image.open(path) as source:
            source_w, source_h = source.size
            if source_h > source_w:
                raise RuntimeError(f"Portrait 4K RGB must be filtered: {path}")
            full_h, full_w = self._resize_to_long_side(source_h, source_w, self.image_4k_max_side)
            top = int(round(crop_top * full_h / resized_image_h))
            left = int(round(crop_left * full_w / resized_image_w))
            bottom = int(round((crop_top + image_h) * full_h / resized_image_h))
            right = int(round((crop_left + image_w) * full_w / resized_image_w))
            bottom = min(max(bottom, top + 1), full_h)
            right = min(max(right, left + 1), full_w)
            image = source.convert("RGB")
            if image.size != (full_w, full_h):
                image = image.resize((full_w, full_h), Image.Resampling.LANCZOS)
            image = image.crop((left, top, right, bottom))
            fourk_size = (4 * image_w, 4 * image_h)
            if image.size != fourk_size:
                image = image.resize(fourk_size, Image.Resampling.LANCZOS)
            fourk_image = image
            image_2k = fourk_image.resize((2 * image_w, 2 * image_h), Image.Resampling.LANCZOS)
            low_image = fourk_image.resize((image_w, image_h), Image.Resampling.LANCZOS)
            fourk_array = np.array(fourk_image, dtype=np.uint8, copy=True)
            image_2k_array = np.array(image_2k, dtype=np.uint8, copy=True)
            low_array = np.array(low_image, dtype=np.float32, copy=True) / 255.0
        low_tensor = torch.from_numpy(low_array).permute(2, 0, 1).contiguous()
        image_2k_tensor = torch.from_numpy(image_2k_array).permute(2, 0, 1).contiguous()
        fourk_tensor = torch.from_numpy(fourk_array).permute(2, 0, 1).contiguous()
        normalized = _crop_normalized_intrinsic(
            frame.get("_rgb_normalized_intrinsic", frame["normalized_intrinsic"]),
            resized_image_h=resized_image_h,
            resized_image_w=resized_image_w,
            image_h=image_h,
            image_w=image_w,
            crop_top=crop_top,
            crop_left=crop_left,
        )
        frame["normalized_intrinsic"] = normalized
        low_k = torch.from_numpy(pixel_intrinsic(normalized, image_h, image_w))
        image_2k_k = self._scale_intrinsics(low_k, (image_h, image_w), (2 * image_h, 2 * image_w))
        fourk_k = self._scale_intrinsics(low_k, (image_h, image_w), (4 * image_h, 4 * image_w))
        return (low_tensor, low_k, image_2k_tensor, image_2k_k, fourk_tensor, fourk_k)

    def _load_pyramids_parallel(self, frames, **geometry):
        if len(frames) <= 1:
            return [self._load_image_pyramid(f, **geometry) for f in frames]
        with ThreadPoolExecutor(max_workers=min(len(frames), 8)) as pool:
            return list(pool.map(lambda f: self._load_image_pyramid(f, **geometry), frames))

    def _load_context_rgb(self, frames, **geometry):
        levels = self._load_pyramids_parallel(frames, **geometry)
        return (
            [level[0] for level in levels],
            [level[1] for level in levels],
            {
                "x_2k_ref_image": torch.stack([level[2] for level in levels]),
                "x_2k_image_intrinsic": torch.stack([level[3] for level in levels]).float(),
                "x_4k_ref_image": torch.stack([level[4] for level in levels]),
                "x_4k_image_intrinsic": torch.stack([level[5] for level in levels]).float(),
            },
        )

    def _load_target_rgb(self, frames, **geometry):
        levels = self._load_pyramids_parallel(frames, **geometry)
        return (
            torch.stack([level[0] for level in levels]).float(),
            np.stack(
                [_normalized_intrinsic_matrix(frame["normalized_intrinsic"]) for frame in frames]
            ),
            [level[1] for level in levels],
            {
                "x_2k_target_ref_image": torch.stack([level[2] for level in levels]),
                "x_2k_target_image_intrinsic": torch.stack([level[3] for level in levels]).float(),
                "x_4k_target_ref_image": torch.stack([level[4] for level in levels]),
                "x_4k_target_image_intrinsic": torch.stack([level[5] for level in levels]).float(),
            },
        )

    def _add_2k_interface(self, result):
        result = super()._add_2k_interface(result)
        return _add_scaled_rgb_interface(
            result,
            context_image_key="x_4k_ref_image",
            context_intrinsic_key="x_4k_image_intrinsic",
            context_mask_key="x_4k_render_mask",
            target_image_key="x_4k_target_ref_image",
            target_intrinsic_key="x_4k_target_image_intrinsic",
            target_mask_key="x_4k_target_render_mask",
        )

    @staticmethod
    def collate_fn(batch, split_size=None):
        """Alias equal context/target tensors without duplicating 4K memory."""
        aliases = {
            "x_2k_target_ref_image": "x_2k_ref_image",
            "x_2k_target_image_intrinsic": "x_2k_image_intrinsic",
            "x_2k_target_render_mask": "x_2k_render_mask",
            "x_4k_target_ref_image": "x_4k_ref_image",
            "x_4k_target_image_intrinsic": "x_4k_image_intrinsic",
            "x_4k_target_render_mask": "x_4k_render_mask",
        }
        return _collate_equal_rgb_aliases(batch, split_size, aliases)

    def __str__(self):
        return f"FrustumDepth2Voxel4KDatasetBasic(roots={[str(root) for root in self.roots]}, scenes={len(self)}, sizes={self.max_image_side}/{self.image_2k_max_side}/{self.image_4k_max_side})"

"""Dataset-specific RGB-D discovery and decoding for frustum datasets.

The public V2 dataset owns only operations that are identical for every data
source (base-camera rebasing, image resizing, unprojection,
frustum clipping, scene scaling, and output assembly).  Everything that needs
knowledge of an on-disk format lives behind :class:`DatasetPreprocessor` here.

Adding a source does not require editing ``frustum_depth2voxel_dataset``:
register a class with :func:`register_dataset_preprocessor` and implement
``discover``, ``read_scene`` and ``read_depth``.
"""

from __future__ import annotations
import json
from pathlib import Path
from typing import Any, Callable
import numpy as np
import torch
from PIL import Image
from .dataset_utils import depth_edge, filter_pi3x_depth_confidence

DATASET_PREPROCESSORS: dict[str, type["DatasetPreprocessor"]] = {}


class InsufficientSceneViewsError(RuntimeError):
    """A scene cannot satisfy its dataset-specific camera selection policy."""


def sample_random_clip(
    frames: list[dict[str, Any]],
    min_gap: int,
    max_gap: int,
    generator: torch.Generator | None = None,
) -> tuple[list[dict[str, Any]], int, tuple[int, int]]:
    """Sample one ReSplat-style temporal clip from a complete scene.

    ``gap`` is the distance between the inclusive left/right endpoints, so the
    returned clip contains ``gap + 1`` frames.  ReSplat chooses both the gap and
    left endpoint on every dataset access. This helper only extracts the
    temporal clip; dataset preprocessors compose it with their own
    context/target policy when required.

    This project represents geometry in one reference camera's frustum. Since
    an arbitrary random clip need not contain the source dataset's old base,
    the temporal middle frame of the returned clip is its reference frame.
    """
    frame_count = len(frames)
    if frame_count == 0:
        raise ValueError("cannot sample a clip from an empty frame list")
    min_gap = int(min_gap)
    max_gap = int(max_gap)
    if min_gap < 0 or max_gap < min_gap:
        raise ValueError(f"invalid random clip gap range [{min_gap}, {max_gap}]")
    largest_gap = frame_count - 1
    effective_max = min(max_gap, largest_gap)
    effective_min = min(min_gap, effective_max)
    if effective_min == effective_max:
        gap = effective_min
    else:
        gap = int(torch.randint(effective_min, effective_max + 1, (), generator=generator).item())
    max_start = frame_count - gap - 1
    start = (
        0
        if max_start == 0
        else int(torch.randint(0, max_start + 1, (), generator=generator).item())
    )
    stop = start + gap + 1
    clip = frames[start:stop]
    base_idx = len(clip) // 2
    return (clip, base_idx, (start, start + gap))


def farthest_point_sample_frame_indices(frames: list[dict[str, Any]], count: int) -> list[int]:
    """Return ReSplat FPS indices from frame camera centers.

    The first sample is the camera farthest from the trajectory barycenter,
    followed by greedy farthest-point sampling using squared Euclidean distance.
    Returned indices retain FPS order; callers may sort them for I/O afterwards.
    """
    frame_count = len(frames)
    count = int(count)
    if count <= 0:
        raise ValueError("FPS count must be positive")
    if frame_count < count:
        raise ValueError(f"FPS requires at least {count} frames, got {frame_count}")
    centers = np.asarray([frame["c2w"][:3, 3] for frame in frames], dtype=np.float64)
    if not np.isfinite(centers).all():
        raise ValueError("camera centers contain NaN or Inf")
    barycenter = centers.mean(axis=0, keepdims=True)
    farthest = int(np.sum((centers - barycenter) ** 2, axis=-1).argmax())
    min_distance = np.full(frame_count, np.inf, dtype=np.float64)
    selected: list[int] = []
    for _ in range(count):
        selected.append(farthest)
        distance = np.sum((centers - centers[farthest]) ** 2, axis=-1)
        min_distance = np.minimum(min_distance, distance)
        min_distance[np.asarray(selected, dtype=np.int64)] = -1.0
        farthest = int(min_distance.argmax())
    return selected


def register_dataset_preprocessor(name: str) -> Callable:
    """Register one on-disk dataset format under a stable public name."""
    key = str(name).lower()

    def decorator(cls):
        if key in DATASET_PREPROCESSORS:
            raise RuntimeError(f"Dataset preprocessor {key!r} is already registered")
        cls.dataset_type = key
        DATASET_PREPROCESSORS[key] = cls
        return cls

    return decorator


def build_dataset_preprocessor(name: str, **kwargs) -> "DatasetPreprocessor":
    """Construct a registered preprocessor, forwarding only shared config."""
    key = str(name).lower()
    try:
        cls = DATASET_PREPROCESSORS[key]
    except KeyError as exc:
        raise ValueError(
            f"Unsupported dataset type {key!r}; expected {tuple(DATASET_PREPROCESSORS)}"
        ) from exc
    return cls(**kwargs)


class DatasetPreprocessor:
    """所有数据集预处理器的公共接口和视图选择总入口。

    职责边界：

    1. 子类的 ``discover`` 负责发现 scene；
    2. 子类的 ``read_all_scene`` 负责解析该数据集的原始文件格式；
    3. 子类的 ``read_scene`` 可以在完整序列上先执行数据集专属选择；
    4. :meth:`prepare_views` 再根据固定验证清单、在线深度或磁盘深度，
       将结果统一整理成 context/target/base 的输出协议。

    每个 frame 至少包含 ``image_path``、归一化内参
    ``normalized_intrinsic=[fx/W, fy/H, cx/W, cy/H]`` 和 OpenCV 坐标系的
    ``c2w``。深度来自磁盘时还会包含 ``depth_path``/``conf_path``。

    注意：``prepare_views`` 不保证亲自执行所有抽帧。像
    :class:`DL3DVSelectedPreprocessor` 和 :class:`BedlamPreprocessor` 会在
    ``read_scene`` 中先选好恰好八帧，之后在线深度分支只原样保留它们。
    """

    dataset_type = "base"
    resplat_compatible_without_scan = False
    STORED_DEPTH_VIEW_SELECTION = "uniform"
    STORED_DEPTH_MAX_VIEWS = 30

    def __init__(
        self,
        view_depth_source="dataset",
        view_random_clip=False,
        view_random_clip_min_gap=150,
        view_random_clip_max_gap=350,
        view_online_num_views=8,
        **_: Any,
    ):
        self.view_depth_source = str(view_depth_source).lower()
        self.view_max_views = int(self.STORED_DEPTH_MAX_VIEWS)
        self.view_selection_mode = str(self.STORED_DEPTH_VIEW_SELECTION).lower()
        if self.view_selection_mode not in {"uniform", "contiguous_base"}:
            raise ValueError(
                f"{self.dataset_type}.STORED_DEPTH_VIEW_SELECTION must be 'uniform' or 'contiguous_base', got {self.view_selection_mode!r}"
            )
        self.view_random_clip = bool(view_random_clip)
        self.view_random_clip_min_gap = int(view_random_clip_min_gap)
        self.view_random_clip_max_gap = int(view_random_clip_max_gap)
        self.view_online_num_views = int(view_online_num_views)

    def discover(self, root: Path) -> list[Path]:
        raise NotImplementedError

    def read_scene(self, scene_dir: Path) -> tuple[list[dict[str, Any]], int]:
        raise NotImplementedError

    def read_all_scene(self, scene_dir: Path) -> tuple[list[dict[str, Any]], int]:
        """Read the complete source sequence for an explicit fixed-view request."""
        return self.read_scene(scene_dir)

    def read_depth(
        self, frame: dict[str, Any], target_size: tuple[int, int] | None = None
    ) -> np.ndarray:
        raise NotImplementedError

    def read_confidence(self, frame: dict[str, Any]) -> np.ndarray:
        raise RuntimeError(f"{self.dataset_type} does not provide confidence files")

    def prepare_views(
        self,
        scene_dir,
        *,
        generator=None,
        context_frame_ids=None,
        context_image_paths=None,
        context_source_indices=None,
        target_frame_ids=None,
        target_image_paths=None,
        fixed_base_frame_id=None,
        fixed_clip_view_count=None,
        load_targets=True,
    ):
        """读取一个 scene，并返回统一的 context/target/base 数据协议。

        数据流分三种：

        * 给定 ``context_frame_ids``：读取完整序列，由验证清单精确选帧；
        * ``depth_source`` 为 ``resplat/pi3x/da3``：调用在线深度视图选择；
        * 使用磁盘深度：按 ``view_max_views/view_selection_mode`` 选帧。

        返回字典中的 ``context_frames`` 用于深度推理、点云和 voxel
        feature 构建，``target_frames`` 是后续 render supervision 的候选池，
        仅 ``context_base_idx`` 标记坐标系参考帧，所有 target 等权监督。

        对 DL3DV-selected/BEDLAM，下面的 ``read_scene`` 已经返回八帧；它们
        覆盖了 ``select_online_training_views``，所以不会在这里再次 FPS。
        """
        if context_frame_ids is not None:
            frames, base_idx = self.read_all_scene(scene_dir)
        else:
            frames, base_idx = self.read_scene(scene_dir)
        if not frames:
            raise RuntimeError(f"No complete RGB-D frames in {scene_dir}")
        if context_frame_ids is not None:
            return self.select_fixed_views(
                frames,
                base_idx,
                context_frame_ids=context_frame_ids,
                context_image_paths=context_image_paths,
                context_source_indices=context_source_indices,
                target_frame_ids=target_frame_ids,
                target_image_paths=target_image_paths,
                fixed_base_frame_id=fixed_base_frame_id,
                fixed_clip_view_count=fixed_clip_view_count,
                load_targets=load_targets,
            )
        if self.view_depth_source in {"resplat", "pi3x", "da3"}:
            return self.select_online_training_views(
                frames,
                base_idx,
                num_context_views=self.view_online_num_views,
                random_clip=self.view_random_clip,
                random_clip_min_gap=self.view_random_clip_min_gap,
                random_clip_max_gap=self.view_random_clip_max_gap,
                generator=generator,
            )
        return self.select_stored_depth_views(
            frames,
            base_idx,
            max_views=self.view_max_views,
            selection_mode=self.view_selection_mode,
        )

    def select_online_training_views(
        self,
        frames,
        base_idx,
        *,
        num_context_views,
        random_clip,
        random_clip_min_gap,
        random_clip_max_gap,
        generator=None,
    ):
        raise NotImplementedError(
            f"{self.dataset_type} does not support online depth view selection"
        )

    def select_fixed_views(
        self,
        frames,
        base_idx,
        *,
        context_frame_ids,
        context_image_paths=None,
        context_source_indices=None,
        target_frame_ids=None,
        target_image_paths=None,
        fixed_base_frame_id=None,
        fixed_clip_view_count=None,
        load_targets=True,
    ):
        """Resolve an explicit benchmark manifest against a complete scene."""
        del base_idx
        context_frame_ids = [str(value) for value in context_frame_ids]
        if fixed_base_frame_id is None:
            clip_count = (
                len(frames)
                if fixed_clip_view_count is None
                else min(int(fixed_clip_view_count), len(frames))
            )
            clip_frames = frames[:clip_count]
            inferred = farthest_point_sample_frame_indices(clip_frames, len(context_frame_ids))[0]
            fixed_base_frame_id = str(clip_frames[inferred]["frame_id"])
        fixed_base_frame_id = str(fixed_base_frame_id)
        frame_by_id = {str(frame["frame_id"]): frame for frame in frames}
        missing = [value for value in context_frame_ids if value not in frame_by_id]
        if missing:
            raise RuntimeError(f"eval context frames are missing: {missing}")
        context_frames = [frame_by_id[value] for value in context_frame_ids]
        if context_image_paths is not None:
            context_frames = [
                dict(frame, image_path=Path(path))
                for frame, path in zip(context_frames, context_image_paths)
            ]
        if fixed_base_frame_id not in context_frame_ids:
            raise RuntimeError(f"benchmark base {fixed_base_frame_id!r} is absent from context")
        context_base_idx = context_frame_ids.index(fixed_base_frame_id)
        target_frames = None
        if target_frame_ids is None and load_targets:
            target_frames = context_frames
        elif target_frame_ids is not None:
            target_frame_ids = [str(value) for value in target_frame_ids]
            missing = [value for value in target_frame_ids if value not in frame_by_id]
            if missing:
                raise RuntimeError(f"eval target frames are missing: {missing}")
            target_frames = [frame_by_id[value] for value in target_frame_ids]
            if target_image_paths is not None:
                target_frames = [
                    dict(frame, image_path=Path(path))
                    for frame, path in zip(target_frames, target_image_paths)
                ]
        return {
            "context_frames": context_frames,
            "context_base_idx": context_base_idx,
            "target_frames": target_frames,
            "context_source_indices": list(context_source_indices or range(len(context_frames))),
            "clip_bounds": (0, max(len(frames) - 1, 0)),
        }

    def select_stored_depth_views(self, frames, base_idx, *, max_views, selection_mode):
        """Select and angle-order the bounded set used with stored depth."""
        frame_count = len(frames)
        base_idx = int(base_idx)
        if not 0 <= base_idx < frame_count:
            raise RuntimeError(f"base_idx={base_idx} is outside frame_count={frame_count}")
        max_views = int(max_views)
        if selection_mode == "contiguous_base":
            window_size = frame_count if max_views <= 0 else min(max_views, frame_count)
            left_count = (window_size - 1) // 2
            start = max(0, min(base_idx - left_count, frame_count - window_size))
            selected = list(range(start, start + window_size))
        elif max_views > 0 and frame_count > max_views:
            selected = np.linspace(0, frame_count - 1, max_views).round().astype(np.int64).tolist()
            selected = list(dict.fromkeys(selected))
            if base_idx not in selected:
                replace = min(
                    range(len(selected)),
                    key=lambda index: abs(selected[index] - base_idx),
                )
                selected[replace] = base_idx
        else:
            selected = list(range(frame_count))
        angles = self.signed_orbit_angles(frames, base_idx)
        selected = sorted(set(selected), key=lambda index: (float(angles[index]), int(index)))
        return {
            "context_frames": [frames[index] for index in selected],
            "context_base_idx": selected.index(base_idx),
            "target_frames": None,
            "context_source_indices": None,
            "clip_bounds": (0, max(frame_count - 1, 0)),
        }

    @staticmethod
    def signed_orbit_angles(frames, base_idx):
        """Estimate signed camera azimuth around the common look-at region."""
        count = len(frames)
        if count <= 1:
            return np.zeros((count,), dtype=np.float64)
        c2ws = np.asarray([frame["c2w"] for frame in frames], dtype=np.float64)
        centers = c2ws[:, :3, 3]
        directions = c2ws[:, :3, 2]
        directions /= np.maximum(np.linalg.norm(directions, axis=1, keepdims=True), 1e-12)
        projectors = (
            np.eye(3, dtype=np.float64)[None] - directions[:, :, None] * directions[:, None, :]
        )
        try:
            target = np.linalg.lstsq(
                projectors.sum(axis=0),
                np.einsum("nij,nj->i", projectors, centers),
                rcond=None,
            )[0]
            radial = centers - target[None]
            _, singular_values, vh = np.linalg.svd(radial, full_matrices=False)
            axis = vh[-1]
            base_radial = radial[base_idx] - axis * np.dot(radial[base_idx], axis)
            base_norm = np.linalg.norm(base_radial)
            extent = np.linalg.norm(centers - centers.mean(axis=0, keepdims=True), axis=1).max()
            if (
                not np.isfinite(target).all()
                or not np.isfinite(axis).all()
                or singular_values[0] <= 1e-08
                or (base_norm <= 1e-08)
                or (extent <= 1e-08)
                or (np.linalg.norm(target - centers.mean(axis=0)) >= 100.0 * extent)
            ):
                raise np.linalg.LinAlgError("degenerate orbit geometry")
            base_radial /= base_norm
            next_radial = radial[(base_idx + 1) % count]
            next_radial -= axis * np.dot(next_radial, axis)
            if np.dot(axis, np.cross(base_radial, next_radial)) < 0:
                axis = -axis
            projected = radial - np.outer(radial @ axis, axis)
            projected /= np.maximum(np.linalg.norm(projected, axis=1, keepdims=True), 1e-12)
            angles = np.arctan2(
                np.einsum("j,nj->n", axis, np.cross(base_radial[None], projected)),
                projected @ base_radial,
            )
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            offsets = np.arange(count, dtype=np.float64) - float(base_idx)
            offsets = (offsets + count / 2.0) % count - count / 2.0
            angles = offsets * (2.0 * np.pi / float(count))
        angles[base_idx] = 0.0
        return angles

    def probe_image_size(self, scene_dir: Path) -> tuple[int, int] | None:
        """Read the real size of one RGB file without trusting scene metadata.

        Prepared datasets can retain the source ``w/h`` in transforms.json
        while linking a downsampled image.  NAF's neighborhood attention is
        constrained by the actual tensor size, so eligibility must be checked
        against the file header.
        """
        suffixes = {".png", ".jpg", ".jpeg", ".webp"}
        for name in ("images_4", "images", "rgb", "masked_images"):
            image_dir = scene_dir / name
            if not image_dir.is_dir():
                continue
            image_path = next(
                (
                    path
                    for path in sorted(image_dir.iterdir())
                    if path.is_file() and path.suffix.lower() in suffixes
                ),
                None,
            )
            if image_path is None:
                continue
            try:
                with Image.open(image_path) as image:
                    return tuple(map(int, image.size))
            except (OSError, ValueError):
                return None
        return None

    def depth_target_size(self, image_h: int, image_w: int) -> tuple[int, int] | None:
        """Return a source-specific depth resolution, or preserve stored size."""
        return None

    def refine_confidence(
        self,
        confidence: np.ndarray,
        depths: np.ndarray,
        intrinsics: np.ndarray,
        c2ws: np.ndarray,
        depth_edge_rtol: float | None,
    ) -> np.ndarray:
        """Apply the legacy generic discontinuity rule to applicable sources."""
        if depth_edge_rtol is not None:
            edge = depth_edge(torch.from_numpy(depths), rtol=depth_edge_rtol)
            confidence[edge.numpy()] = -1.0
        return confidence

    def estimate_load(self, scene_dir: Path, max_views: int) -> int:
        """Cheap approximate image count used by the balanced sampler."""
        image_dir = next(
            (
                path
                for path in (
                    scene_dir / "images",
                    scene_dir / "images_4",
                    scene_dir / "rgb",
                )
                if path.is_dir()
            ),
            None,
        )
        count = (
            1
            if image_dir is None
            else sum(
                (path.suffix.lower() in {".jpg", ".jpeg", ".png"} for path in image_dir.iterdir())
            )
        )
        if image_dir is not None and count == 0:
            count = sum(
                (path.suffix.lower() in {".jpg", ".jpeg", ".png"} for path in image_dir.rglob("*"))
            )
        if max_views > 0:
            count = min(count, max_views)
        return max(int(count), 1)


@register_dataset_preprocessor("dl3dv")
class DL3DVPreprocessor(DatasetPreprocessor):
    """DL3DV 的格式解析器，也是 DL3DV-selected 的父类。

    本类主要负责“读”，不负责 selected 数据集的 ``左3 + base + 右4``：

    * 从 ``transforms.json`` 读取相机内参和相机位姿；
    * 将 OpenGL/Blender c2w 转成公共代码使用的 OpenCV c2w；
    * 竖屏数据同时旋转图像坐标和相机坐标；
    * 磁盘深度模式下，从 ``pi3x_poses.json`` 获得帧列表/base 标识，
      并关联 ``depths``、``confs``（或 ``configs``）；
    * 在线深度模式下，只依赖 ``transforms.json`` 的 RGB/K/pose。

    普通 ``dl3dv`` 的在线深度视图由本类
    :meth:`select_online_training_views` 使用相机中心 FPS 选择；
    ``dl3dv_selected`` 会在子类 ``read_scene`` 中改用 +/-60 度规则。
    """

    OPENGL_TO_OPENCV = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    STORED_DEPTH_VIEW_SELECTION = "uniform"
    STORED_DEPTH_MAX_VIEWS = 30
    PORTRAIT_CW_CAMERA_BASIS = np.array(
        [[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=np.float32
    )
    ONLINE_RANDOM_CLIP = True
    ONLINE_RANDOM_CLIP_MIN_GAP = 150
    ONLINE_RANDOM_CLIP_MAX_GAP = 350

    def __init__(
        self,
        dl3dv_min_confidence=0.1,
        dl3dv_edge_rtol=0.05,
        dl3dv_edge_normal_tol_deg=5.0,
        dl3dv_confidence_inclusive=False,
        dl3dv_require_stored_depth=None,
        dl3dv_require_pi3x_metadata=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.view_random_clip = self.ONLINE_RANDOM_CLIP
        self.view_random_clip_min_gap = self.ONLINE_RANDOM_CLIP_MIN_GAP
        self.view_random_clip_max_gap = self.ONLINE_RANDOM_CLIP_MAX_GAP
        self.min_confidence = float(dl3dv_min_confidence)
        self.edge_rtol = float(dl3dv_edge_rtol)
        self.edge_normal_tol_deg = (
            None if dl3dv_edge_normal_tol_deg is None else float(dl3dv_edge_normal_tol_deg)
        )
        self.confidence_inclusive = bool(dl3dv_confidence_inclusive)
        self.require_stored_depth = (
            self.view_depth_source == "dataset"
            if dl3dv_require_stored_depth is None
            else bool(dl3dv_require_stored_depth)
        )
        self.require_pi3x_metadata = (
            self.view_depth_source == "dataset"
            if dl3dv_require_pi3x_metadata is None
            else bool(dl3dv_require_pi3x_metadata)
        )

    def discover(self, root):
        """Discover scenes from either a dataset root or one direct tier root.

        Supported layouts are ``root/1K/scene/transforms.json`` and
        ``root/scene/transforms.json``. The latter lets a 2K/4K
        experiment point directly at the available 1K subset instead of
        scanning every DL3DV-selected tier on every DDP rank.
        """
        scenes = []
        metadata_name = "pi3x_poses.json" if self.require_pi3x_metadata else "transforms.json"
        metadata_paths = set(root.glob(f"*/*/{metadata_name}"))
        metadata_paths.update(root.glob(f"*/{metadata_name}"))
        for metadata_path in sorted(metadata_paths):
            scene_dir = metadata_path.parent
            if not (scene_dir / "transforms.json").is_file() or not any(
                ((scene_dir / name).is_dir() for name in ("images", "images_4"))
            ):
                continue
            if self.require_stored_depth and (
                not (scene_dir / "depths").is_dir() or self._resolve_conf_dir(scene_dir) is None
            ):
                continue
            scenes.append(scene_dir)
        return sorted(scenes)

    def read_scene(self, scene_dir):
        """解析完整可用帧，返回 ``(frames, base_idx)``，不做 yaw 选帧。

        ``frames`` 保持元数据中的源顺序。这里输出的是后续选帧算法的
        原始候选池；DL3DV-selected 的八帧选择发生在子类同名方法中。
        """
        with open(scene_dir / "transforms.json", "r", encoding="utf-8") as file:
            camera_metadata = json.load(file)
        if self.require_pi3x_metadata:
            with open(scene_dir / "pi3x_poses.json", "r", encoding="utf-8") as file:
                pose_metadata = json.load(file)
            if pose_metadata.get("status") != "complete":
                raise RuntimeError(f"Pi3X output is not complete in {scene_dir}")
            source_entries = pose_metadata.get("frames", [])
            base_frame = str(pose_metadata["base_frame"])
        else:
            source_entries = camera_metadata.get("frames", [])
            if not source_entries:
                raise RuntimeError(f"transforms.json has no frames in {scene_dir}")
            base_frame = str(source_entries[0]["file_path"])
        source_w, source_h = (float(camera_metadata["w"]), float(camera_metadata["h"]))
        rotate_clockwise = source_h > source_w
        normalized = np.array(
            [
                float(camera_metadata["fl_x"]) / source_w,
                float(camera_metadata["fl_y"]) / source_h,
                float(camera_metadata["cx"]) / source_w,
                float(camera_metadata["cy"]) / source_h,
            ],
            dtype=np.float32,
        )
        if rotate_clockwise:
            fx, fy, cx, cy = normalized
            normalized = np.array([fy, fx, 1.0 - cy, cx], dtype=np.float32)
        transform_by_path = {
            str(entry["file_path"]): np.asarray(entry["transform_matrix"], dtype=np.float32)
            for entry in camera_metadata.get("frames", [])
        }
        transform_by_name = {
            Path(entry["file_path"]).name: np.asarray(entry["transform_matrix"], dtype=np.float32)
            for entry in camera_metadata.get("frames", [])
        }
        conf_dir = self._resolve_conf_dir(scene_dir)
        if self.require_stored_depth and conf_dir is None:
            raise RuntimeError(f"Neither confs nor configs exists in {scene_dir}")
        render_mask_complete = (scene_dir / "render_mask" / "complete.json").is_file()
        frames, base_idx = ([], None)
        for entry in source_entries:
            relative = Path(entry["file_path"])
            transforms_c2w = transform_by_path.get(
                str(relative), transform_by_name.get(relative.name)
            )
            if transforms_c2w is None:
                continue
            image_path = self._resolve_image_path(scene_dir, relative)
            if image_path is None:
                continue
            array_name = f"{relative.stem}.npy"
            depth_path = scene_dir / "depths" / array_name
            conf_path = None if conf_dir is None else conf_dir / array_name
            if self.require_stored_depth and (
                not depth_path.is_file() or conf_path is None or (not conf_path.is_file())
            ):
                continue
            c2w = (transforms_c2w @ self.OPENGL_TO_OPENCV).astype(np.float32)
            if rotate_clockwise:
                c2w = (c2w @ self.PORTRAIT_CW_CAMERA_BASIS).astype(np.float32)
            frame = {
                "frame_id": relative.stem,
                "image_path": image_path,
                "c2w": c2w,
                "normalized_intrinsic": normalized.copy(),
                "rotate_clockwise": rotate_clockwise,
                "render_mask_path": scene_dir / "render_mask" / f"{relative.stem}.png"
                if render_mask_complete
                else None,
            }
            if depth_path.is_file():
                frame["depth_path"] = depth_path
            if conf_path is not None and conf_path.is_file():
                frame["conf_path"] = conf_path
            frames.append(frame)
            if str(relative) == base_frame or relative.name == Path(base_frame).name:
                base_idx = len(frames) - 1
        if base_idx is None:
            if not self.require_pi3x_metadata and frames:
                base_idx = 0
            else:
                required_data = "RGB-D" if self.require_stored_depth else "RGB"
                raise FileNotFoundError(
                    f"base_frame={base_frame!r} has no complete {required_data} data in {scene_dir}"
                )
        return (frames, base_idx)

    def select_online_training_views(
        self,
        frames,
        base_idx,
        *,
        num_context_views,
        random_clip,
        random_clip_min_gap,
        random_clip_max_gap,
        generator=None,
    ):
        """Postprocess one raw DL3DV scene into context and target views.

        Optionally draw a temporal clip, preserve that complete clip as the
        RGB target candidate pool, and use ReSplat-style camera-center FPS to
        choose the context cameras required by the online depth model. The
        temporal middle frame of the clip is the frustum base and is forced
        into the FPS result when necessary.

        The common dataset consumes this result without implementing any
        raw-DL3DV clip or FPS policy itself.
        """
        del base_idx
        candidate_frames = list(frames)
        if random_clip:
            candidate_frames, _, clip_bounds = sample_random_clip(
                candidate_frames,
                random_clip_min_gap,
                random_clip_max_gap,
                generator=generator,
            )
        else:
            clip_bounds = (0, max(len(candidate_frames) - 1, 0))
        if len(candidate_frames) < int(num_context_views):
            raise InsufficientSceneViewsError(
                f"Raw DL3DV view selection needs {num_context_views} frames, but the candidate clip contains {len(candidate_frames)}"
            )
        fps_indices = farthest_point_sample_frame_indices(candidate_frames, int(num_context_views))
        base_source_index = len(candidate_frames) // 2
        if base_source_index not in fps_indices:
            fps_indices[-1] = base_source_index
        context_source_indices = sorted((int(index) for index in fps_indices))
        context_frames = [candidate_frames[index] for index in context_source_indices]
        return {
            "context_frames": context_frames,
            "context_base_idx": context_source_indices.index(base_source_index),
            "target_frames": candidate_frames,
            "context_source_indices": context_source_indices,
            "clip_bounds": clip_bounds,
        }

    @staticmethod
    def _resolve_image_path(scene_dir, relative):
        candidates = (
            scene_dir / relative,
            scene_dir / "images_4" / relative.name,
            scene_dir / "images" / relative.name,
        )
        return next((path for path in candidates if path.is_file()), None)

    def read_depth(self, frame, target_size=None):
        return self._read_array(frame["depth_path"], "depth")

    def read_confidence(self, frame):
        confidence = self._read_array(frame["conf_path"], "confidence")
        return np.ascontiguousarray(
            np.nan_to_num(confidence, nan=-1.0, posinf=-1.0, neginf=-1.0),
            dtype=np.float32,
        )

    def refine_confidence(self, confidence, depths, intrinsics, c2ws, depth_edge_rtol):
        """Apply this source's configured confidence and depth-edge rules."""
        edge_rtol = self.edge_rtol if depth_edge_rtol is None else float(depth_edge_rtol)
        return filter_pi3x_depth_confidence(
            confidence,
            depths,
            intrinsics,
            min_confidence=self.min_confidence,
            edge_rtol=edge_rtol,
            edge_normal_tol_deg=self.edge_normal_tol_deg,
            inclusive=self.confidence_inclusive,
        )

    @staticmethod
    def _read_array(path, label):
        array = np.load(path, allow_pickle=False)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array[..., 0]
        if array.ndim != 2:
            raise RuntimeError(f"Expected DL3DV {label} HxW, got {array.shape} in {path}")
        return np.ascontiguousarray(array, dtype=np.float32)

    @staticmethod
    def _resolve_conf_dir(scene_dir):
        for name in ("confs", "configs"):
            path = scene_dir / name
            if path.is_dir():
                return path
        return None


@register_dataset_preprocessor("dl3dv_selected")
class DL3DVSelectedPreprocessor(DL3DVPreprocessor):
    """DL3DV-selected yaw policies for ReSplat context and render targets."""

    DISCOVERY_INDEX_NAME = ".gen3d_dl3dv_selected_index_v1.json"
    DISCOVERY_INDEX_VERSION = 1
    resplat_compatible_without_scan = True
    STORED_DEPTH_VIEW_SELECTION = "uniform"
    STORED_DEPTH_MAX_VIEWS = 8

    def _read_discovery_index(self, root):
        index_path = root / self.DISCOVERY_INDEX_NAME
        try:
            with index_path.open("r", encoding="utf-8") as file:
                payload = json.load(file)
        except (FileNotFoundError, OSError, ValueError, TypeError):
            return None
        if (
            payload.get("version") != self.DISCOVERY_INDEX_VERSION
            or payload.get("require_stored_depth") != self.require_stored_depth
            or payload.get("require_pi3x_metadata") != self.require_pi3x_metadata
            or (not isinstance(payload.get("scenes"), list))
        ):
            return None
        return [root / relative for relative in payload["scenes"]]

    def discover(self, root):
        """Load the required offline mini-scene index without scanning disks."""
        root = Path(root)
        if (root / "transforms.json").is_file():
            return [root]
        cached = self._read_discovery_index(root)
        if cached is None:
            raise FileNotFoundError(
                f"DL3DV Selected requires the offline discovery index and will not scan the dataset at training startup: {root / self.DISCOVERY_INDEX_NAME}"
            )
        print(
            f"[DL3DVSelectedPreprocessor] loaded discovery index: root={root}, scenes={len(cached)}"
        )
        return cached

    def __init__(
        self,
        dl3dv_selected_radius_weight=1.0,
        dl3dv_selected_radius_eps=1e-06,
        view_selection_mode="ml-sharp-0",
        render_num_views=None,
        target_equals_context=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.context_target_view_mode = str(view_selection_mode).lower()
        if self.context_target_view_mode not in {"ml-sharp-0", "ml-sharp-3"}:
            raise ValueError(
                f"DL3DV selected view_selection_mode must be 'ml-sharp-0' or 'ml-sharp-3', got {view_selection_mode!r}"
            )
        if self.view_depth_source not in {"resplat", "da3"}:
            raise ValueError("DL3DV selected ml-sharp modes require online stereo depth")
        self.radius_weight = float(dl3dv_selected_radius_weight)
        self.radius_eps = float(dl3dv_selected_radius_eps)
        if self.radius_weight < 0:
            raise ValueError("dl3dv_selected_radius_weight must be non-negative")
        if self.radius_eps <= 0:
            raise ValueError("dl3dv_selected_radius_eps must be positive")
        self.render_num_views = None if render_num_views is None else int(render_num_views)
        if self.render_num_views is not None and self.render_num_views <= 0:
            raise ValueError("render_num_views must be positive when configured")
        self.target_equals_context = bool(target_equals_context)

    @staticmethod
    def _orbit_radii(frames):
        """Estimate the common look-at center and camera orbit radii.

        DL3DV cameras generally face the captured region.  The least-squares
        intersection of their optical axes is therefore a more meaningful
        sphere center than the camera-center barycenter for a partial arc.
        Return ``None`` for degenerate trajectories so view selection can
        retain its historical yaw-only fallback.
        """
        centers = np.stack([np.asarray(frame["c2w"][:3, 3], dtype=np.float64) for frame in frames])
        directions = np.stack(
            [np.asarray(frame["c2w"][:3, 2], dtype=np.float64) for frame in frames]
        )
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        if (
            not np.isfinite(centers).all()
            or not np.isfinite(directions).all()
            or np.any(norms <= 1e-08)
        ):
            return None
        directions = directions / norms
        identity = np.eye(3, dtype=np.float64)
        projectors = identity[None] - directions[:, :, None] * directions[:, None, :]
        system = projectors.sum(axis=0)
        rhs = np.einsum("nij,nj->i", projectors, centers)
        try:
            if np.linalg.cond(system) > 100000000.0:
                return None
            target = np.linalg.solve(system, rhs)
        except np.linalg.LinAlgError:
            return None
        radii = np.linalg.norm(centers - target[None], axis=1)
        extent = np.linalg.norm(centers - centers.mean(axis=0, keepdims=True), axis=1).max()
        if (
            not np.isfinite(target).all()
            or not np.isfinite(radii).all()
            or float(np.median(radii)) <= 1e-08
            or (extent <= 1e-08)
            or (np.linalg.norm(target - centers.mean(axis=0)) >= 100.0 * extent)
        ):
            return None
        return radii

    def _select_spherical_yaw_views(
        self,
        candidates,
        count,
        yaw_degrees,
        radii,
        base_idx,
        *,
        target_yaws=None,
        angular_first=False,
    ):
        """Select unique yaw-spread views with a same-sphere preference."""
        candidates = sorted(candidates, key=lambda index: (yaw_degrees[index], index))
        if target_yaws is None:
            target_yaws = np.linspace(
                yaw_degrees[candidates[0]], yaw_degrees[candidates[-1]], count
            )
        else:
            target_yaws = np.asarray(target_yaws, dtype=np.float64)
            if len(target_yaws) != int(count):
                raise ValueError("target_yaws length must equal selection count")
        yaw_span = max(float(yaw_degrees[candidates[-1]] - yaw_degrees[candidates[0]]), 1e-06)
        available = set(candidates)
        selected = []
        base_radius = None if radii is None else float(radii[base_idx])
        for target_yaw in target_yaws:

            def score(index):
                angular = abs(float(yaw_degrees[index] - target_yaw)) / yaw_span
                if radii is None or base_radius <= self.radius_eps:
                    radial = 0.0
                else:
                    radial = abs(np.log(max(float(radii[index]), self.radius_eps) / base_radius))
                if angular_first:
                    return (angular, radial, index)
                return (angular + self.radius_weight * radial, angular, index)

            chosen = min(available, key=score)
            selected.append(chosen)
            available.remove(chosen)
        return selected

    def read_all_scene(self, scene_dir):
        """读取完整候选序列，但不应用八视图 yaw 选择。

        显式 validation manifest 需要按名称访问任意 context/target 帧，
        因此固定验证路径调用本方法；普通训练路径则调用 ``read_scene``。
        """
        frames, _ = super().read_scene(scene_dir)
        return (frames, self._selected_base_index(scene_dir, frames))

    @staticmethod
    def _selected_base_index(scene_dir, frames):
        """Resolve the curated base marker while keeping transforms poses.

        Online ReSplat depth deliberately does not consume Pi3X poses.  The
        selected datasets nevertheless have an explicit base-camera contract
        in ``txt/base_frame.txt``; only that frame identity is used here.  All
        camera matrices continue to come from ``transforms.json``.
        """
        base_file = scene_dir / "txt" / "base_frame.txt"
        if not base_file.is_file():
            raise FileNotFoundError(f"DL3DV-selected scene has no base marker: {base_file}")
        base_relative = Path(base_file.read_text(encoding="utf-8").strip())
        base_name = base_relative.name
        for index, frame in enumerate(frames):
            if (
                str(frame["frame_id"]) == base_relative.stem
                or Path(frame["image_path"]).name == base_name
            ):
                return index
        raise RuntimeError(f"DL3DV-selected base {base_relative} is absent from {scene_dir}")

    @staticmethod
    def _require_disk_render_masks(frames, scene_dir):
        missing = [
            str(frame["image_path"])
            for frame in frames
            if frame.get("render_mask_path") is None
            or not Path(frame["render_mask_path"]).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"DL3DV selected requires stored render masks in {scene_dir}; missing {len(missing)} selected masks, first={missing[0]}"
            )

    def _signed_view_angles(self, frames, base_idx):
        """Return yaw/pitch of every optical axis in the curated-base frame."""
        base_rotation = np.asarray(frames[base_idx]["c2w"][:3, :3], dtype=np.float64)
        yaw_degrees = []
        pitch_degrees = []
        for frame in frames:
            forward_in_base = base_rotation.T @ np.asarray(frame["c2w"][:3, 2], dtype=np.float64)
            yaw_degrees.append(
                float(np.degrees(np.arctan2(forward_in_base[0], forward_in_base[2])))
            )
            pitch_degrees.append(
                float(
                    np.degrees(
                        np.arctan2(
                            forward_in_base[1],
                            np.hypot(forward_in_base[0], forward_in_base[2]),
                        )
                    )
                )
            )
        yaw_degrees = np.asarray(yaw_degrees, dtype=np.float64)
        pitch_degrees = np.asarray(pitch_degrees, dtype=np.float64)
        yaw_degrees[base_idx] = 0.0
        pitch_degrees[base_idx] = 0.0
        return (yaw_degrees, pitch_degrees)

    def _signed_yaws(self, frames, base_idx):
        """Backward-compatible yaw-only view of :meth:`_signed_view_angles`."""
        return self._signed_view_angles(frames, base_idx)[0]

    def _select_balanced_yaw_indices(
        self,
        frames,
        base_idx,
        yaw_degrees,
        radii,
        *,
        count,
        yaw_limit,
        uniform_full_window=False,
    ):
        """Select a fixed number of views inside the yaw window."""
        allowed = set(range(len(frames)))
        allowed.discard(int(base_idx))
        left = [index for index in allowed if -yaw_limit <= yaw_degrees[index] < 0.0]
        right = [index for index in allowed if 0.0 < yaw_degrees[index] <= yaw_limit]
        requested_side_views = max(int(count) - 1, 0)
        available_side_views = len(left) + len(right)
        if available_side_views < requested_side_views:
            raise InsufficientSceneViewsError(
                f"DL3DV-selected scene has only {available_side_views} views inside +/-{yaw_limit:g} degrees; need {requested_side_views}"
            )
        if uniform_full_window:
            target_yaws = np.linspace(-float(yaw_limit), float(yaw_limit), int(count))
            center_slot = int(np.argmin(np.abs(target_yaws)))
            target_yaws = np.delete(target_yaws, center_slot)
            chosen = [base_idx]
            chosen.extend(
                self._select_spherical_yaw_views(
                    left + right,
                    requested_side_views,
                    yaw_degrees,
                    radii,
                    base_idx,
                    target_yaws=target_yaws,
                    angular_first=True,
                )
            )
            chosen.sort(key=lambda index: (yaw_degrees[index], index))
            return chosen
        selected_count = requested_side_views
        balanced_left_count = selected_count // 2
        balanced_right_count = selected_count - balanced_left_count
        left_count = min(len(left), balanced_left_count)
        right_count = min(len(right), balanced_right_count)
        remaining = selected_count - left_count - right_count
        if remaining:
            left_extra = min(remaining, len(left) - left_count)
            left_count += left_extra
            remaining -= left_extra
        if remaining:
            right_count += min(remaining, len(right) - right_count)
        chosen = [base_idx]
        for candidates, side_count, side in (
            (left, left_count, "left"),
            (right, right_count, "right"),
        ):
            if side_count:
                chosen.extend(
                    self._select_spherical_yaw_views(
                        candidates, side_count, yaw_degrees, radii, base_idx
                    )
                )
        chosen.sort(key=lambda index: (yaw_degrees[index], index))
        return chosen

    def read_scene(self, scene_dir):
        """Return the complete sequence; :meth:`prepare_views` owns selection."""
        return self.read_all_scene(scene_dir)

    def prepare_views(self, scene_dir, **kwargs):
        """Select the configured ReSplat context and stored-mask target views."""
        if kwargs.get("context_frame_ids") is not None:
            return super().prepare_views(scene_dir, **kwargs)
        frames, base_idx = self.read_all_scene(scene_dir)
        mode_specs = {"ml-sharp-0": (30.0, 5), "ml-sharp-3": (45.0, 7)}
        yaw_limit, view_count = mode_specs[self.context_target_view_mode]
        yaw_degrees, pitch_degrees = self._signed_view_angles(frames, base_idx)
        radii = self._orbit_radii(frames)
        if self.context_target_view_mode == "ml-sharp-0":
            for candidate_limit in (30.0, 20.0):
                if (
                    float(yaw_degrees.min()) <= -candidate_limit
                    and float(yaw_degrees.max()) >= candidate_limit
                ):
                    yaw_limit = candidate_limit
                    break
            else:
                yaw_limit = 15.0
        context_indices = self._select_balanced_yaw_indices(
            frames,
            base_idx,
            yaw_degrees,
            radii,
            count=view_count,
            yaw_limit=yaw_limit,
            uniform_full_window=self.context_target_view_mode == "ml-sharp-0",
        )
        target_view_count = min(
            view_count,
            self.render_num_views if self.render_num_views is not None else view_count,
        )
        if self.target_equals_context:
            target_indices = context_indices
        elif self.context_target_view_mode == "ml-sharp-0":
            context_yaws = yaw_degrees[context_indices]
            context_pitches = pitch_degrees[context_indices]
            target_yaw_min = max(-yaw_limit, float(context_yaws.min()))
            target_yaw_max = min(yaw_limit, float(context_yaws.max()))
            target_pitch_min = float(context_pitches.min())
            target_pitch_max = float(context_pitches.max())
            target_candidates = [
                index
                for index, (yaw, pitch) in enumerate(zip(yaw_degrees, pitch_degrees))
                if target_yaw_min <= float(yaw) <= target_yaw_max
                and target_pitch_min <= float(pitch) <= target_pitch_max
            ]
            if len(target_candidates) < target_view_count:
                raise InsufficientSceneViewsError(
                    f"DL3DV-selected scene has only {len(target_candidates)} target views inside context yaw/pitch ranges yaw=[{target_yaw_min:.3f}, {target_yaw_max:.3f}], pitch=[{target_pitch_min:.3f}, {target_pitch_max:.3f}]; need {target_view_count}"
                )
            generator = kwargs.get("generator")
            permutation = torch.randperm(len(target_candidates), generator=generator)[
                :target_view_count
            ].tolist()
            target_indices = [target_candidates[position] for position in permutation]
            target_indices.sort(key=lambda index: (yaw_degrees[index], pitch_degrees[index], index))
        elif target_view_count < view_count:
            context_yaws = yaw_degrees[context_indices]
            target_yaw_min = max(-yaw_limit, float(context_yaws.min()))
            target_yaw_max = min(yaw_limit, float(context_yaws.max()))
            target_candidates = [
                index
                for index, yaw in enumerate(yaw_degrees)
                if index != base_idx and target_yaw_min <= float(yaw) <= target_yaw_max
            ]
            target_side_count = target_view_count - 1
            if len(target_candidates) < target_side_count:
                raise InsufficientSceneViewsError(
                    f"DL3DV-selected scene has only {len(target_candidates)} non-base target views inside the context yaw interval; need {target_side_count}"
                )
            generator = kwargs.get("generator")
            permutation = torch.randperm(len(target_candidates), generator=generator)[
                :target_side_count
            ].tolist()
            target_indices = [base_idx] + [target_candidates[position] for position in permutation]
            target_indices.sort(key=lambda index: (yaw_degrees[index], index))
        else:
            target_indices = context_indices
        context_frames = [frames[index] for index in context_indices]
        target_frames = [frames[index] for index in target_indices]
        load_disk_render_masks = not self.target_equals_context
        if load_disk_render_masks:
            self._require_disk_render_masks(target_frames, scene_dir)
        return {
            "view_selection_mode": self.context_target_view_mode,
            "context_frames": context_frames,
            "context_base_idx": context_indices.index(base_idx),
            "target_frames": target_frames,
            "context_source_indices": context_indices,
            "clip_bounds": (0, max(len(frames) - 1, 0)),
            "target_equals_context": context_indices == target_indices,
            "load_disk_render_masks": load_disk_render_masks,
        }


@register_dataset_preprocessor("dl3dv_selected_2k")
class DL3DVSelected2KPreprocessor(DL3DVSelectedPreprocessor):
    """DL3DV Selected source for the isolated 2K pipeline.

    View selection, poses, depth and masks deliberately remain identical to
    :class:`DL3DVSelectedPreprocessor`.  The marker is consumed by
    ``FrustumDepth2Voxel2KDataset``, which adds aligned 2K RGB tensors without
    changing the existing dataset contract.
    """

    supports_2k_rgb = True
    image_path_key = "image_2k_path"
    image_dummy_key = "image_2k_is_dummy"

    def __init__(self, image_2k_allow_images4_fallback=True, **kwargs):
        super().__init__(**kwargs)
        self.image_2k_allow_images4_fallback = bool(image_2k_allow_images4_fallback)

    def resolve_image_path(self, scene_dir, image_path):
        """Resolve images_2, optionally falling back to an images_4 dummy."""
        scene_dir = Path(scene_dir)
        candidate = scene_dir / "images_2" / Path(image_path).name
        if candidate.is_file():
            return candidate
        if not self.image_2k_allow_images4_fallback:
            raise FileNotFoundError(
                f"DL3DV 2K frame is missing from images_2 and images_4 fallback is disabled: {candidate}"
            )
        image_path = Path(image_path)
        fallback = (
            image_path
            if image_path.is_file() and image_path.parent.name == "images_4"
            else scene_dir / "images_4" / image_path.name
        )
        if fallback.is_file():
            return fallback
        raise FileNotFoundError(
            f"DL3DV 2K frame has neither images_2 nor images_4: {candidate}, {fallback}"
        )

    def prepare_views(self, scene_dir, **kwargs):
        """Attach paired ``images_2`` paths to every selected frame."""
        selection = super().prepare_views(scene_dir, **kwargs)
        selected = list(selection["context_frames"])
        if selection.get("target_frames") is not None:
            known = {id(frame) for frame in selected}
            selected.extend(
                (frame for frame in selection["target_frames"] if id(frame) not in known)
            )
        for frame in selected:
            image_path = self.resolve_image_path(scene_dir, frame["image_path"])
            frame[self.image_path_key] = image_path
            frame[self.image_dummy_key] = image_path.parent.name == "images_4"
        return selection


@register_dataset_preprocessor("dl3dv_selected_4k")
class DL3DVSelected4KPreprocessor(DL3DVSelected2KPreprocessor):
    """Resolve the native ``images`` frame for the aligned 4K pipeline.

    View selection, poses, masks and online depth remain exactly the same as
    the existing DL3DV 2K source. Only the RGB source changes:
    the Dataset opens ``images`` once and derives aligned 4K/2K/960P tensors.
    """

    image_path_key = "image_4k_path"
    image_dummy_key = "image_4k_is_dummy"

    def resolve_image_path(self, scene_dir, image_path):
        candidate = Path(scene_dir) / "images" / Path(image_path).name
        if not candidate.is_file():
            raise FileNotFoundError(f"DL3DV native 4K frame is missing: {candidate}")
        return candidate

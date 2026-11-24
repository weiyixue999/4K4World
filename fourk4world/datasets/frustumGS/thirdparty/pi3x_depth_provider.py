"""Online Pi3X depth estimation for FrustumDepth2VoxelDataset.

This provider is deliberately narrow: it receives dataset RGB/K/GT-pose,
runs one Pi3X forward, and returns only camera-local Z depth plus confidence.
The dataset still owns pose rebasing, dense point construction, frustum
filtering and scene scaling, so downstream trainer code sees the same
``pcd/frustum_mask/pcd_conf`` tensors as disk-depth training.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_VENDORED_PI3X_ROOT = _PROJECT_ROOT / "third_party" / "pi3x"
_VENDORED_PI3X_CHECKPOINT = (
    _PROJECT_ROOT / "third_party" / "weights" / "pi3x" / "pi3x_model.safetensors"
)


def _patch_aligned_size(width: int, height: int, pixel_limit: int) -> tuple[int, int]:
    """Resize size snapped to Pi3X's 14px patch grid."""
    if pixel_limit < 14 * 14:
        raise ValueError("Pi3X pixel budget is smaller than one 14x14 patch")
    scale = min(1.0, math.sqrt(float(pixel_limit) / float(width * height)))
    patch_w = max(1, round(width * scale / 14.0))
    patch_h = max(1, round(height * scale / 14.0))
    while patch_w * patch_h * 14 * 14 > pixel_limit:
        if patch_w / max(patch_h, 1) > width / max(height, 1):
            patch_w -= 1
        else:
            patch_h -= 1
    return max(1, patch_w) * 14, max(1, patch_h) * 14


class Pi3XDepthProvider:
    """Lazy-loaded GT-pose-conditioned Pi3X depth provider.

    Args:
        repo_root: Pi3X repository root.
        checkpoint: Pi3X safetensors checkpoint.
        device: CUDA device used by Pi3X.
        num_views: Number of selected context views. Default is 8.
        require_gt_pose: If true, ``c2ws`` must be supplied and Pi3X is run in
            posed/ray-conditioned mode. This is the default training behavior.
        pixels_per_view: Per-view Pi3X pixel cap before the global cap.
        total_pixels: Global cap divided by view count.
        crop_images_to_height: Optional center-crop of RGB inputs to
            ``crop_height`` before Pi3X and downstream training.
            The normalized principal point is adjusted by the crop.
        crop_height: Target crop height used when ``crop_images_to_height`` is on.
        scale_gt_pose_to_pi3x: Match GT relative translation scale to Pi3X's
            predicted camera-pose gauge before dataset unprojects depth.

    Call input:
        images: ``[V,3,H,W]`` RGB tensor in ``[0,1]`` at the dataset/trainer
            resolution.
        normalized_intrinsics: ``[V,3,3]`` normalized pinhole K.
        c2ws: ``[V,4,4]`` GT camera-to-world poses already aligned to base.

    Call output:
        depths: ``[V,Hp,Wp]`` camera-local Z depth from Pi3X pointmaps.
        confidence: ``[V,Hp,Wp]`` sigmoid confidence.
        info: dict containing Pi3X input size and optional pose-scale factor.
    """

    def __init__(
        self,
        *,
        repo_root: str | Path = _VENDORED_PI3X_ROOT,
        checkpoint: str | Path = _VENDORED_PI3X_CHECKPOINT,
        device: str = "cuda",
        num_views: int = 8,
        require_gt_pose: bool = True,
        pixels_per_view: int = 160_000,
        total_pixels: int = 3_200_000,
        crop_images_to_height: bool = False,
        crop_height: int = 512,
        min_input_long_side: int = 960,
        scale_gt_pose_to_pi3x: bool = True,
        use_amp: bool = True,
    ):
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.device = torch.device(device)
        self.num_views = int(num_views)
        self.require_gt_pose = bool(require_gt_pose)
        self.pixels_per_view = int(pixels_per_view)
        self.total_pixels = int(total_pixels)
        self.crop_images_to_height = bool(crop_images_to_height)
        self.crop_height = int(crop_height)
        self.min_input_long_side = int(min_input_long_side)
        self.scale_gt_pose_to_pi3x = bool(scale_gt_pose_to_pi3x)
        self.use_amp = bool(use_amp)
        self.model = None
        self._crop_plan: tuple[int, int, int, int, int, int] | None = None

    def _load_model(self):
        if self.model is not None:
            return self.model
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"Pi3X checkpoint not found: {self.checkpoint}")
        if str(self.repo_root) not in sys.path:
            sys.path.insert(0, str(self.repo_root))
        from pi3.models.pi3x import Pi3X

        model = Pi3X(use_multimodal=self.require_gt_pose).eval()
        state = load_file(str(self.checkpoint), device="cpu")
        incompatible = model.load_state_dict(state, strict=False)
        core_missing = [
            name
            for name in incompatible.missing_keys
            if not name.startswith(("depth_", "ray_", "pose_"))
        ]
        if core_missing:
            raise RuntimeError(f"Pi3X checkpoint has missing core keys: {core_missing[:20]}")
        del state
        if self.require_gt_pose:
            # No depth prior is supplied; these duplicate modules are unused in
            # posed/ray-conditioned inference and cost substantial memory.
            if hasattr(model, "depth_encoder"):
                del model.depth_encoder
            if hasattr(model, "depth_emb"):
                del model.depth_emb
        model.to(self.device)
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        print(
            f"[Pi3XDepthProvider] loaded {self.checkpoint}; "
            f"num_views={self.num_views} require_gt_pose={self.require_gt_pose}",
            flush=True,
        )
        return model

    def prepare_inputs(
        self,
        images: torch.Tensor,
        normalized_intrinsics: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Apply the optional 512-height center crop used by dataset/trainer RGB."""
        self._crop_plan = None
        return self.prepare_supervision_inputs(images, normalized_intrinsics)

    @staticmethod
    def _apply_crop(
        images: torch.Tensor,
        intrinsics: np.ndarray,
        *,
        source_w: int,
        source_h: int,
        left: int,
        top: int,
        crop_w: int,
        crop_h: int,
    ) -> tuple[torch.Tensor, np.ndarray]:
        images = images[:, :, top : top + crop_h, left : left + crop_w].contiguous()
        intrinsics = intrinsics.copy()
        intrinsics[:, 0, 0] *= source_w / crop_w
        intrinsics[:, 1, 1] *= source_h / crop_h
        intrinsics[:, 0, 2] = (intrinsics[:, 0, 2] * source_w - left) / crop_w
        intrinsics[:, 1, 2] = (intrinsics[:, 1, 2] * source_h - top) / crop_h
        return images, np.ascontiguousarray(intrinsics, dtype=np.float32)

    def prepare_supervision_inputs(
        self,
        images: torch.Tensor,
        normalized_intrinsics: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Upscale small RGB inputs, then apply the optional center crop.

        The upscale is isotropic and only runs when the input long side is below
        ``min_input_long_side``.  Normalized intrinsics therefore stay unchanged;
        pixel intrinsics are rebuilt later from the resulting image H/W.
        """
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"images must be [V,3,H,W], got {tuple(images.shape)}")
        view_count = int(images.shape[0])
        intrinsics = np.asarray(normalized_intrinsics, dtype=np.float32)
        if intrinsics.shape != (view_count, 3, 3):
            raise ValueError(
                f"normalized_intrinsics must be [{view_count},3,3], got {intrinsics.shape}"
            )
        source_h, source_w = map(int, images.shape[-2:])
        if self.min_input_long_side > 0 and max(source_h, source_w) < self.min_input_long_side:
            scale = self.min_input_long_side / float(max(source_h, source_w))
            target_h = max(1, int(round(source_h * scale)))
            target_w = max(1, int(round(source_w * scale)))
            images = F.interpolate(
                images,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            print(
                f"[Pi3XDepthProvider] upscaled input "
                f"{source_h}x{source_w} -> {target_h}x{target_w}",
                flush=True,
            )
            source_h, source_w = target_h, target_w
        if self._crop_plan is not None and view_count != self.num_views:
            plan_source_w, plan_source_h, left, top, crop_w, crop_h = self._crop_plan
            if (source_w, source_h) != (plan_source_w, plan_source_h):
                raise ValueError(
                    "Pi3X supervision images must match the context image size "
                    f"before crop, got {source_w}x{source_h}, expected "
                    f"{plan_source_w}x{plan_source_h}"
                )
            return self._apply_crop(
                images,
                intrinsics,
                source_w=source_w,
                source_h=source_h,
                left=left,
                top=top,
                crop_w=crop_w,
                crop_h=crop_h,
            )
        if not self.crop_images_to_height:
            return images.contiguous(), np.ascontiguousarray(intrinsics, dtype=np.float32)
        if self.crop_height <= 0 or source_h <= self.crop_height:
            return images.contiguous(), np.ascontiguousarray(intrinsics, dtype=np.float32)
        top = (source_h - self.crop_height) // 2
        self._crop_plan = (source_w, source_h, 0, top, source_w, self.crop_height)
        return self._apply_crop(
            images,
            intrinsics,
            source_w=source_w,
            source_h=source_h,
            left=0,
            top=top,
            crop_w=source_w,
            crop_h=self.crop_height,
        )

    def _resize_to_patch_grid(
        self,
        images: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[int, int]]:
        views, _, image_h, image_w = images.shape
        per_view_limit = min(
            self.pixels_per_view,
            max(14 * 14, self.total_pixels // max(int(views), 1)),
        )
        target_w, target_h = _patch_aligned_size(image_w, image_h, per_view_limit)
        if (target_h, target_w) == (image_h, image_w):
            return images.contiguous(), (target_h, target_w)
        prepared = F.interpolate(
            images,
            size=(target_h, target_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )
        return prepared.contiguous(), (target_h, target_w)

    @staticmethod
    def _pixel_intrinsics(
        normalized_intrinsics: np.ndarray,
        height: int,
        width: int,
    ) -> np.ndarray:
        intrinsics = np.zeros_like(normalized_intrinsics, dtype=np.float32)
        intrinsics[:, 0, 0] = normalized_intrinsics[:, 0, 0] * width
        intrinsics[:, 1, 1] = normalized_intrinsics[:, 1, 1] * height
        intrinsics[:, 0, 2] = normalized_intrinsics[:, 0, 2] * width
        intrinsics[:, 1, 2] = normalized_intrinsics[:, 1, 2] * height
        intrinsics[:, 2, 2] = 1.0
        return np.ascontiguousarray(intrinsics, dtype=np.float32)

    @staticmethod
    def _pose_scale(predicted_base_poses: np.ndarray, gt_base_poses: np.ndarray) -> float:
        pred_norm = np.linalg.norm(predicted_base_poses[:, :3, 3], axis=-1)
        gt_norm = np.linalg.norm(gt_base_poses[:, :3, 3], axis=-1)
        valid = (pred_norm > 1e-6) & (gt_norm > 1e-6)
        if not np.any(valid):
            return 1.0
        return float(np.median(pred_norm[valid] / gt_norm[valid]))

    @torch.no_grad()
    def __call__(
        self,
        images: torch.Tensor,
        normalized_intrinsics: np.ndarray,
        c2ws: np.ndarray,
        *,
        base_index: int = 0,
        inputs_prepared: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        model = self._load_model()
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"images must be [V,3,H,W], got {tuple(images.shape)}")
        views = int(images.shape[0])
        if views < 2:
            raise ValueError("Posed PI3X requires at least two context views")
        if self.require_gt_pose and c2ws is None:
            raise ValueError("Pi3XDepthProvider requires GT c2w poses")
        normalized_intrinsics = np.asarray(normalized_intrinsics, dtype=np.float32)
        c2ws = np.asarray(c2ws, dtype=np.float32)
        if not inputs_prepared:
            images, normalized_intrinsics = self.prepare_inputs(
                images.float(), normalized_intrinsics
            )
        output_h, output_w = map(int, images.shape[-2:])
        prepared_images, (target_h, target_w) = self._resize_to_patch_grid(images)
        pixel_intrinsics = self._pixel_intrinsics(normalized_intrinsics, target_h, target_w)

        images_b = prepared_images[None].to(self.device, dtype=torch.float32)
        dtype = (
            torch.bfloat16
            if self.device.type == "cuda" and torch.cuda.get_device_capability(self.device)[0] >= 8
            else torch.float16
        )
        with torch.amp.autocast(
            self.device.type,
            dtype=dtype,
            enabled=self.use_amp and self.device.type == "cuda",
        ):
            if self.require_gt_pose:
                view_mask = torch.ones((1, views), dtype=torch.bool, device=self.device)
                result = model(
                    imgs=images_b,
                    intrinsics=torch.from_numpy(pixel_intrinsics)[None].to(self.device),
                    poses=torch.from_numpy(c2ws)[None].to(self.device),
                    mask_add_ray=view_mask,
                    mask_add_pose=view_mask,
                    mask_add_depth=torch.zeros_like(view_mask),
                )
            else:
                result = model(imgs=images_b)

        depth = result["local_points"][0, ..., 2].float()
        confidence = torch.sigmoid(result["conf"][0, ..., 0]).float()
        if (target_h, target_w) != (output_h, output_w):
            # Pi3X predicts on its patch-aligned working grid.  Restore the
            # Dataset's canonical RGB/depth grid before unprojection so depth,
            # confidence, masks and pixel intrinsics remain exactly aligned.
            depth = F.interpolate(
                depth[:, None],
                size=(output_h, output_w),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            confidence = F.interpolate(
                confidence[:, None],
                size=(output_h, output_w),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
        depth = depth.cpu().numpy()
        confidence = confidence.cpu().numpy()
        raw_poses = result["camera_poses"][0].float().cpu().numpy()
        base_inverse = np.linalg.inv(raw_poses[int(base_index)]).astype(np.float32)
        predicted_base_poses = np.einsum("ij,njk->nik", base_inverse, raw_poses).astype(np.float32)
        predicted_base_poses[int(base_index)] = np.eye(4, dtype=np.float32)
        pose_scale = 1.0
        if self.require_gt_pose and self.scale_gt_pose_to_pi3x:
            pose_scale = self._pose_scale(predicted_base_poses, c2ws)
        return (
            depth.astype(np.float32, copy=False),
            confidence.astype(np.float32, copy=False),
            {
                "input_size": [int(target_h), int(target_w)],
                "gt_translation_scale_to_pi3x": float(pose_scale),
            },
        )

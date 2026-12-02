"""Online UniMatch depth and contextual feature inference.

The public dataset still owns image loading, pose rebasing, point unprojection
and frustum filtering.  UniMatch's already-computed low-resolution multi-view
feature can optionally be returned alongside depth; no second forward is run.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from third_party.unimatch import MultiViewUniMatch


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CHECKPOINT = (
    PROJECT_ROOT
    / "third_party"
    / "weights"
    / "unimatch"
    / "unimatch-dl3dv-512x960-view8.pth"
)


class UniMatchDepthProvider:
    """Lazy-loaded wrapper around UniMatch's ``MultiViewUniMatch`` depth model.

    Args:
        checkpoint: The released UniMatch 512x960 8-view checkpoint, or another
            full checkpoint containing compatible ``encoder.depth_predictor.*``
            keys.
        device: Device used by the depth model.  Keeping this inside the dataset
            means dataloader workers should be kept at 0/1.
        num_views: Legacy/default view count. Runtime inputs may contain a
            different number of views; the released model is fully
            convolutional over the view axis.
        input_height/input_width: Exact checkpoint input crop, default 512x960.
        output_downsample: Returned depth resolution relative to the cropped RGB
            image. The default ``1`` preserves UniMatch's full-resolution output.

    Call input:
        images: ``[V,3,H,W]`` RGB tensor in ``[0,1]``.
        normalized_intrinsics: ``[V,3,3]`` UniMatch-style normalized K.
        c2ws: ``[V,4,4]`` camera-to-world poses already aligned to the base view.

    Call output:
        A dictionary with ``depth`` and ``confidence`` arrays shaped
        ``[V,H,W]``. ``multiview_feature`` is either ``None`` or a CPU fp16
        tensor ``[V,C,Hf,Wf]`` taken from the same UniMatch forward.
    """

    def __init__(
        self,
        *,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        device: str = "cuda",
        num_views: int = 8,
        input_height: int = 512,
        input_width: int = 960,
        output_downsample: int = 1,
        use_match_prob_as_conf: bool = True,
        local_mv_match: int = 2,
        near: float = 0.01,
        far: float = 200.0,
        vit_type: str = "vitb",
        num_depth_candidates: int = 128,
        upsample_factor: int = 8,
        lowest_feature_resolution: int = 8,
        num_scales: int = 1,
        depth_unet_channels: int = 128,
        sample_log_depth: bool = True,
        bilinear_upsample_depth: bool = False,
        no_upsample_depth: bool = False,
        use_amp: bool = True,
        strict_load: bool = True,
        return_multiview_feature: bool = False,
    ):
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.device = torch.device(device)
        self.num_views = int(num_views)
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.output_downsample = int(output_downsample)
        self.use_match_prob_as_conf = bool(use_match_prob_as_conf)
        self.local_mv_match = int(local_mv_match)
        self.near = float(near)
        self.far = float(far)
        self.vit_type = str(vit_type)
        self.num_depth_candidates = int(num_depth_candidates)
        self.upsample_factor = int(upsample_factor)
        self.lowest_feature_resolution = int(lowest_feature_resolution)
        self.num_scales = int(num_scales)
        self.depth_unet_channels = int(depth_unet_channels)
        self.sample_log_depth = bool(sample_log_depth)
        self.bilinear_upsample_depth = bool(bilinear_upsample_depth)
        self.no_upsample_depth = bool(no_upsample_depth)
        self.use_amp = bool(use_amp)
        self.strict_load = bool(strict_load)
        self.return_multiview_feature = bool(return_multiview_feature)
        self._logged_resize_shapes = set()
        if self.output_downsample <= 0:
            raise ValueError("output_downsample must be positive")
        if self.num_views <= 0:
            raise ValueError("num_views must be positive")
        if self.input_height <= 0 or self.input_width <= 0:
            raise ValueError("input_height and input_width must be positive")
        self.model = None

    def prepare_inputs(
        self,
        images: torch.Tensor,
        normalized_intrinsics: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Resize undersized inputs if needed, then apply the 512x960 crop."""
        if int(images.shape[0]) < 2:
            raise ValueError("UniMatch depth requires at least two images")
        return self.prepare_supervision_inputs(images, normalized_intrinsics)

    def prepare_supervision_inputs(
        self,
        images: torch.Tensor,
        normalized_intrinsics: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """Apply the checkpoint resize/crop to an arbitrary-size RGB target pool."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"images must be [V,3,H,W], got {tuple(images.shape)}")
        view_count = int(images.shape[0])
        intrinsics = np.asarray(normalized_intrinsics, dtype=np.float32)
        if intrinsics.shape != (view_count, 3, 3):
            raise ValueError(
                f"normalized_intrinsics must be [{view_count},3,3], got {intrinsics.shape}"
            )
        source_h, source_w = map(int, images.shape[-2:])
        source_long_side = max(source_h, source_w)
        checkpoint_long_side = max(self.input_height, self.input_width)
        if (
            source_long_side < checkpoint_long_side
            or source_h < self.input_height
            or source_w < self.input_width
        ):
            resize_scale = max(
                checkpoint_long_side / source_long_side,
                self.input_height / source_h,
                self.input_width / source_w,
            )
            resized_h = int(round(source_h * resize_scale))
            resized_w = int(round(source_w * resize_scale))
            images = F.interpolate(
                images,
                size=(resized_h, resized_w),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            resize_key = (source_h, source_w, resized_h, resized_w)
            if resize_key not in self._logged_resize_shapes:
                print(
                    "[UniMatchDepthProvider] upscaled input "
                    f"{source_h}x{source_w} -> {resized_h}x{resized_w}",
                    flush=True,
                )
                self._logged_resize_shapes.add(resize_key)
            # K is normalized by image width/height, so an isotropic resize
            # leaves normalized intrinsics unchanged.  The crop adjustment
            # below uses the resized dimensions.
            source_h, source_w = resized_h, resized_w
        if source_h < self.input_height or source_w < self.input_width:
            raise ValueError(
                "UniMatch input remains smaller than the checkpoint crop after "
                f"long-side resize: got {source_h}x{source_w}, expected at least "
                f"{self.input_height}x{self.input_width}"
            )
        top = (source_h - self.input_height) // 2
        left = (source_w - self.input_width) // 2
        images = images[
            :, :, top : top + self.input_height, left : left + self.input_width
        ].contiguous()
        intrinsics = intrinsics.copy()
        intrinsics[:, 0, 0] *= source_w / self.input_width
        intrinsics[:, 1, 1] *= source_h / self.input_height
        intrinsics[:, 0, 2] = (intrinsics[:, 0, 2] * source_w - left) / self.input_width
        intrinsics[:, 1, 2] = (intrinsics[:, 1, 2] * source_h - top) / self.input_height
        return images, np.ascontiguousarray(intrinsics, dtype=np.float32)

    def prepare_masks(self, masks: torch.Tensor) -> torch.Tensor:
        """Apply exactly the RGB resize/crop geometry using nearest sampling.

        ``masks`` is ``[V,1,H,W]`` at the on-disk RGB resolution. This method
        intentionally contains no model work and preserves boolean semantics.
        """
        if masks.ndim != 4 or masks.shape[1] != 1:
            raise ValueError(f"masks must be [V,1,H,W], got {tuple(masks.shape)}")
        source_h, source_w = map(int, masks.shape[-2:])
        source_long_side = max(source_h, source_w)
        checkpoint_long_side = max(self.input_height, self.input_width)
        if (
            source_long_side < checkpoint_long_side
            or source_h < self.input_height
            or source_w < self.input_width
        ):
            resize_scale = max(
                checkpoint_long_side / source_long_side,
                self.input_height / source_h,
                self.input_width / source_w,
            )
            source_h = int(round(source_h * resize_scale))
            source_w = int(round(source_w * resize_scale))
            masks = F.interpolate(masks.float(), size=(source_h, source_w), mode="nearest")
        if source_h < self.input_height or source_w < self.input_width:
            raise ValueError(
                f"mask size {source_h}x{source_w} is smaller than UniMatch "
                f"crop {self.input_height}x{self.input_width}"
            )
        top = (source_h - self.input_height) // 2
        left = (source_w - self.input_width) // 2
        return (
            masks[:, :, top : top + self.input_height, left : left + self.input_width].contiguous()
            > 0.5
        )

    def _load_model(self):
        if self.model is not None:
            return self.model
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"UniMatch checkpoint not found: {self.checkpoint}\n"
                "Download the required checkpoint from the repository root:\n"
                "  hf download WEIYIXUE/4K4World "
                "third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth "
                "--local-dir .\n"
                "See third_party/unimatch/README.md for the direct download and SHA256."
            )
        model = MultiViewUniMatch(
            num_scales=self.num_scales,
            upsample_factor=self.upsample_factor,
            lowest_feature_resolution=self.lowest_feature_resolution,
            num_depth_candidates=self.num_depth_candidates,
            vit_type=self.vit_type,
            unet_channels=self.depth_unet_channels,
            grid_sample_disable_cudnn=False,
            sample_log_depth=self.sample_log_depth,
            bilinear_upsample_depth=self.bilinear_upsample_depth,
            no_upsample_depth=self.no_upsample_depth,
            use_amp=self.use_amp,
            return_raw_mono_features=False,
        )
        if self.checkpoint is not None:
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            if isinstance(state, dict) and "model" in state:
                state = state["model"]
            full_model_depth = any(key.startswith("encoder.depth_predictor.") for key in state)
            wrapped_depth = any(key.startswith("depth_predictor.") for key in state)
            depth_state = {}
            for key, value in state.items():
                if full_model_depth:
                    if key.startswith("encoder.depth_predictor."):
                        depth_state[key[len("encoder.depth_predictor.") :]] = value
                elif wrapped_depth:
                    if key.startswith("depth_predictor."):
                        depth_state[key[len("depth_predictor.") :]] = value
                else:
                    depth_state[key] = value
            missing, unexpected = model.load_state_dict(depth_state, strict=self.strict_load)
            print(
                "[UniMatchDepthProvider] loaded "
                f"{self.checkpoint} missing={len(missing)} unexpected={len(unexpected)}"
            )
        model.eval().to(self.device)
        for param in model.parameters():
            param.requires_grad_(False)
        self.model = model
        return model

    @torch.no_grad()
    def __call__(
        self,
        images: torch.Tensor,
        normalized_intrinsics: np.ndarray,
        c2ws: np.ndarray,
    ) -> dict[str, np.ndarray | torch.Tensor | None]:
        model = self._load_model()
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"images must be [V,3,H,W], got {tuple(images.shape)}")
        views, _, image_h, image_w = images.shape
        if views < 2:
            raise ValueError("UniMatch depth requires at least two images")
        if (image_h, image_w) != (self.input_height, self.input_width):
            raise ValueError(
                "Call prepare_inputs before depth inference; expected "
                f"{self.input_height}x{self.input_width}, got {image_h}x{image_w}"
            )
        images_b = images[None].to(self.device, dtype=torch.float32)
        intrinsics = torch.from_numpy(
            np.ascontiguousarray(normalized_intrinsics, dtype=np.float32)
        )[None].to(self.device)
        extrinsics = torch.from_numpy(np.ascontiguousarray(c2ws, dtype=np.float32))[None].to(
            self.device
        )
        min_inv_depth = torch.full((1, views), 1.0 / self.far, device=self.device)
        max_inv_depth = torch.full((1, views), 1.0 / self.near, device=self.device)
        nn_matrix = None
        if views > 3 and self.local_mv_match > 0:
            xyzs = extrinsics[:, :, :3, 3].detach()
            cameras_dist_matrix = torch.cdist(xyzs, xyzs, p=2)
            cameras_dist_index = torch.argsort(cameras_dist_matrix, dim=-1)
            nn_matrix = cameras_dist_index[:, :, : self.local_mv_match + 1]
        results = model(
            images_b,
            attn_splits_list=[2],
            min_depth=min_inv_depth,
            max_depth=max_inv_depth,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            nn_matrix=nn_matrix,
        )
        depth = results["depth_preds"][-1][0].float()
        target_size = (
            max(1, int(round(image_h / self.output_downsample))),
            max(1, int(round(image_w / self.output_downsample))),
        )
        depth = F.interpolate(
            depth[:, None], size=target_size, mode="bilinear", align_corners=False
        )[:, 0]
        if self.use_match_prob_as_conf and results.get("match_probs"):
            confidence = results["match_probs"][-1].float()
            if confidence.ndim == 5:
                confidence = confidence[0]
            confidence = confidence.amax(dim=1)
            confidence = F.interpolate(
                confidence[:, None],
                size=target_size,
                mode="bilinear",
                align_corners=False,
            )[:, 0]
        else:
            confidence = torch.ones_like(depth)
        multiview_feature = None
        if self.return_multiview_feature:
            feature_scales = results.get("features_mv")
            if not isinstance(feature_scales, (list, tuple)) or not feature_scales:
                raise RuntimeError("UniMatch did not return results['features_mv']")
            feature = feature_scales[0]
            if feature.ndim != 4 or feature.shape[0] != views:
                raise RuntimeError(
                    "Expected UniMatch multiview feature [V,C,Hf,Wf], got "
                    f"{tuple(feature.shape)} for V={views}"
                )
            multiview_feature = feature.detach().to(device="cpu", dtype=torch.float16).contiguous()
        return {
            "depth": depth.detach().cpu().numpy().astype(np.float32, copy=False),
            "confidence": confidence.detach().cpu().numpy().astype(np.float32, copy=False),
            "multiview_feature": multiview_feature,
        }

"""Streaming CUDA backend for Gaussian-weighted render-error attribution."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..gaussian_error_attributer import GaussianErrorAttributer
from .kernel import extension, project


class CudaGaussianErrorAttributer(GaussianErrorAttributer):
    """Match :class:`GaussianErrorAttributer` without virtual-color autograd.

    The kernel traverses depth-sorted Gaussian intersections and accumulates
    ``mask * T * alpha * error`` directly into float32 per-Gaussian buffers.
    The original implementation remains the numerical reference and fallback.
    """

    def __init__(
        self,
        *args,
        cnn_batch=2,
        validate=True,
        validation_tolerance=1e-3,
        fallback_to_autograd=True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.cnn_batch = max(1, int(cnn_batch))
        self.validate_cuda = bool(validate)
        self.validation_tolerance = float(validation_tolerance)
        self.fallback_to_autograd = bool(fallback_to_autograd)
        self.validation = []
        self.begin_scene()

    def begin_scene(self):
        """Clear caches that are valid only for one complete scene forward."""
        if hasattr(self, "_scene_backend"):
            self.last_scene_backend = self._scene_backend
            self.last_scene_cnn_batch = self._scene_cnn_batch
        self._gt_maps = []
        self._buffers = {}
        self._rgb_projection = None
        self._scene_cnn_batch = self.cnn_batch
        self._scene_validated = False
        self._scene_backend = "cuda"

    def _rasterize(self, data, colors, view_matrix, camera_matrix, height, width, sh_degree):
        result = super()._rasterize(
            data, colors, view_matrix, camera_matrix, height, width, sh_degree
        )
        if sh_degree is not None:
            self._rgb_projection = (
                data,
                view_matrix,
                camera_matrix,
                int(height),
                int(width),
                result[2],
            )
        return result

    def _buffer(self, data, channels):
        if channels not in self._buffers:
            self._buffers[channels] = torch.zeros(
                (data["means"].shape[0], channels + 1),
                device=data["means"].device,
                dtype=torch.float32,
            )
        return self._buffers[channels]

    @torch.no_grad()
    def _attribute(self, data, error, mask, view_matrix, camera_matrix):
        channels, height, width = error.shape
        cached = self._rgb_projection
        if (
            cached is not None
            and cached[0] is data
            and cached[1] is view_matrix
            and cached[2] is camera_matrix
            and cached[3:5] == (height, width)
        ):
            metadata = cached[5]
        else:
            metadata = project(
                data,
                view_matrix,
                camera_matrix,
                height,
                width,
                channels,
                near_plane=self.near_plane,
                far_plane=self.far_plane,
                radius_clip=self.radius_clip,
            )
        values = extension().accumulate(
            metadata,
            error,
            mask,
            data["means"].shape[0],
            self.alpha_threshold,
            self._buffer(data, channels),
        )
        return values[:, :channels], values[:, channels:]

    def _feature_maps(self, images):
        mean = images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = images.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        amp = self.cnn_amp and images.device.type == "cuda"
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            maps = self.feature_extractor((images - mean) / std)
        maps = list(maps) if isinstance(maps, (tuple, list)) else [maps]
        if not maps or any(value.ndim != 4 for value in maps):
            raise RuntimeError("feature_extractor must return [B,C,H,W] map(s)")
        return maps

    def _cnn_errors_for_batch(self, predictions, targets, indices):
        if len(indices) == 1:
            view_index = indices[0]
            if len(self._gt_maps) <= view_index:
                paired_maps = self._feature_maps(torch.cat((predictions, targets), dim=0))
                self._gt_maps.append([value[1].detach().clone() for value in paired_maps])
                return [[value[0].float() - target for value, target in zip(
                    paired_maps, self._gt_maps[view_index]
                )]]
            prediction_maps = self._feature_maps(predictions)
            return [[value[0].float() - target for value, target in zip(
                prediction_maps, self._gt_maps[view_index]
            )]]
        prediction_maps = self._feature_maps(predictions)
        if len(self._gt_maps) <= indices[-1]:
            target_maps = self._feature_maps(targets)
            for local_index in range(len(indices)):
                self._gt_maps.append(
                    [value[local_index].detach().clone() for value in target_maps]
                )
        return [
            [
                (value[local_index] - target).float()
                for value, target in zip(prediction_maps, self._gt_maps[view_index])
            ]
            for local_index, view_index in enumerate(indices)
        ]

    @torch.no_grad()
    def _forward_cuda(self, gaussian, *, camera_to_gaussian, intrinsics, gt_context, masks):
        self._buffers = {}
        self._rgb_projection = None
        data = self._gaussian_data(gaussian)
        device = data["means"].device
        gt = torch.as_tensor(gt_context, device=device)
        if gt.ndim == 3:
            gt = gt[None]
        gt = gt.float() if gt.is_floating_point() else gt.float().div(255.0)
        if gt.ndim != 4 or gt.shape[1] != 3:
            raise RuntimeError("gt_context must be [V,3,H,W]")
        views, _, image_h, image_w = gt.shape
        poses = torch.as_tensor(camera_to_gaussian, device=device, dtype=torch.float32)
        cameras = torch.as_tensor(intrinsics, device=device, dtype=torch.float32)
        if poses.shape != (views, 4, 4):
            raise RuntimeError("camera_to_gaussian must be [V,4,4]")
        if cameras.shape not in {(views, 4), (views, 3, 3)}:
            raise RuntimeError("intrinsics must be [V,4] or [V,3,3]")
        if masks is None:
            masks = gt.new_ones((views, image_h, image_w))
        else:
            masks = torch.as_tensor(masks, device=device, dtype=torch.float32)
            if masks.ndim == 4:
                masks = masks[:, 0]
            if masks.shape != (views, image_h, image_w):
                raise RuntimeError("masks must be [V,H,W] or [V,1,H,W]")

        batch_size = self._scene_cnn_batch
        for start in range(0, views, batch_size):
            stop = min(views, start + batch_size)
            rendered_views = []
            view_data = []
            for view_index in range(start, stop):
                view_matrix = torch.linalg.inv(poses[view_index])
                camera_matrix = self._camera_matrix(cameras[view_index], device)
                rendered, _, _ = self._rasterize(
                    data,
                    data["colors"],
                    view_matrix,
                    camera_matrix,
                    image_h,
                    image_w,
                    data["sh_degree"],
                )
                prediction = rendered[0].permute(2, 0, 1).clamp(0.0, 1.0).detach()
                self._attribute(
                    data,
                    prediction - gt[view_index],
                    masks[view_index],
                    view_matrix,
                    camera_matrix,
                )
                rendered_views.append(prediction)
                view_data.append((view_index, view_matrix, camera_matrix))

            indices = list(range(start, stop))
            errors = self._cnn_errors_for_batch(
                torch.stack(rendered_views), gt[start:stop], indices
            )
            for (view_index, view_matrix, camera_matrix), layers in zip(view_data, errors):
                for error in layers:
                    feature_hw = error.shape[-2:]
                    feature_mask = F.interpolate(
                        masks[view_index][None, None], size=feature_hw, mode="nearest"
                    )[0, 0]
                    feature_camera = self._scaled_camera(
                        camera_matrix, (image_h, image_w), feature_hw
                    )
                    self._attribute(
                        data, error, feature_mask, view_matrix, feature_camera
                    )

        groups, statistics = [], []
        for values in self._buffers.values():
            numerator, coverage = values[:, :-1], values[:, -1:]
            feature = self._accumulated_feature(numerator, coverage, self.eps)
            feature, group_statistics = self._encode_group(feature, coverage)
            groups.append(feature)
            statistics.append(group_statistics)
        output = torch.cat(groups + statistics, dim=-1).to(self.output_dtype)
        if self.loss_feature_channels is None:
            self.loss_feature_channels = int(output.shape[1])
        if output.shape[1] != self.loss_feature_channels:
            raise RuntimeError(
                f"expected {self.loss_feature_channels} channels, got {output.shape[1]}"
            )
        return output

    def _reference(self, gaussian, **kwargs):
        reference = GaussianErrorAttributer(
            self.feature_extractor,
            alpha_threshold=self.alpha_threshold,
            eps=self.eps,
            near_plane=self.near_plane,
            far_plane=self.far_plane,
            radius_clip=self.radius_clip,
            packed=self.packed,
            cnn_amp=self.cnn_amp,
            normalize_feature_groups=self.normalize_feature_groups,
            feature_norm_eps=self.feature_norm_eps,
            output_dtype=str(self.output_dtype).split(".")[-1],
        )
        return reference(gaussian, **kwargs)

    @staticmethod
    def _relative_l2(reference, candidate):
        reference, candidate = reference.float(), candidate.float()
        return (
            (reference - candidate).norm()
            / reference.norm().clamp_min(1e-8)
        ).item()

    def forward(self, gaussian, **kwargs):
        if self._scene_backend == "autograd":
            return self._reference(gaussian, **kwargs)

        reference = None
        if self.validate_cuda and not self._scene_validated:
            reference = self._reference(gaussian, **kwargs)
        try:
            candidate = self._forward_cuda(gaussian, **kwargs)
        except (RuntimeError, ValueError) as error:
            if not self.fallback_to_autograd:
                raise
            self._scene_backend = "autograd"
            print(f"[cuda-attribution] fallback to autograd: {error}", flush=True)
            return reference if reference is not None else self._reference(gaussian, **kwargs)

        if reference is None:
            return candidate
        relative_l2 = self._relative_l2(reference, candidate)
        selected_batch = self._scene_cnn_batch
        if relative_l2 >= self.validation_tolerance and selected_batch > 1:
            self._gt_maps = []
            self._scene_cnn_batch = 1
            candidate = self._forward_cuda(gaussian, **kwargs)
            relative_l2 = self._relative_l2(reference, candidate)
            selected_batch = 1
        passed = torch.isfinite(candidate).all().item() and relative_l2 < self.validation_tolerance
        self.validation.append(
            {"relative_l2": relative_l2, "cnn_batch": selected_batch, "passed": passed}
        )
        self._scene_validated = True
        if passed:
            print(
                f"[cuda-attribution] validated relative_l2={relative_l2:.6g} "
                f"cnn_batch={selected_batch}",
                flush=True,
            )
            return candidate
        if not self.fallback_to_autograd:
            raise RuntimeError(f"CUDA attribution validation failed: relative_l2={relative_l2}")
        self._scene_backend = "autograd"
        print(
            f"[cuda-attribution] validation failed ({relative_l2:.6g}); "
            "using autograd for this scene",
            flush=True,
        )
        return reference

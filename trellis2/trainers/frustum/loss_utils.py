"""Reusable loss computations for the online Frustum trainer."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from ...utils.loss_utils import lpips, ssim


class LossEngine:
    """Provide reusable loss calculations while reading Trainer state."""

    def __init__(self, trainer):
        object.__setattr__(self, "trainer", trainer)

    def __getattr__(self, name):
        return getattr(self.trainer, name)

    def __setattr__(self, name, value):
        if name == "trainer":
            object.__setattr__(self, name, value)
        else:
            setattr(self.trainer, name, value)




    def _inverse_depth_loss_weight(self) -> float:
        """Linearly decay inverse-depth supervision using the global step."""
        progress = min(
            max(float(self.step) / float(self.inverse_depth_loss_decay_steps), 0.0),
            1.0,
        )
        return (
            (1.0 - progress) * self.inverse_depth_loss_start_weight
            + progress * self.inverse_depth_loss_end_weight
        )

    def _gt_inverse_depth_from_pointmap(
        self,
        points_world,
        point_mask,
        camera_c2w,
        *,
        output_size,
    ):
        """Convert a dense world pointmap into its source-view inverse depth.

        The pointmap keeps the source depth-grid pixel layout but its XYZ values
        are expressed in the base/frustum frame. Transforming it by the source
        camera inverse recovers camera Z. Nearest resizing preserves foreground
        depth discontinuities when matching the RGB render resolution.
        """
        points = points_world.float()
        mask = point_mask.bool()
        if mask.ndim == 3:
            mask = mask[..., 0]
        rotation = camera_c2w[:3, :3].float()
        translation = camera_c2w[:3, 3].float()
        # c2w uses column-vector convention: world=R@camera+t. For row-major
        # dense points the inverse is camera=(world-t)@R.
        camera_points = torch.matmul(points - translation, rotation)
        depth = camera_points[..., 2]
        eps = max(self.render_inverse_depth_eps, 1e-12)
        valid = (
            mask
            & torch.isfinite(points).all(dim=-1)
            & torch.isfinite(depth)
            & (depth > eps)
        )
        inverse_depth = torch.where(
            valid,
            depth.clamp_min(eps).reciprocal(),
            torch.zeros_like(depth),
        )
        target_size = tuple(int(value) for value in output_size)
        if tuple(inverse_depth.shape) != target_size:
            inverse_depth = F.interpolate(
                inverse_depth[None, None],
                size=target_size,
                mode="nearest",
            )[0]
            valid = F.interpolate(
                valid[None, None].float(),
                size=target_size,
                mode="nearest",
            )[0] > 0.5
        else:
            inverse_depth = inverse_depth.unsqueeze(0)
            valid = valid.unsqueeze(0)
        return inverse_depth, valid




    @staticmethod
    def mask_render_pair(pred_img, ref_img, loss_mask):
        """Mask both Gaussian render and GT with one detached geometry mask.

        Args:
            pred_img: Differentiable Gaussian render ``[C,H,W]``.
            ref_img: Ground-truth RGB with the same shape.
            loss_mask: Boolean/float geometry mask ``[1,H,W]`` or ``[H,W]``.

        Returns:
            ``(masked_pred, masked_ref, mask)``. The mask is detached and cast
            to the render dtype. Consequently pixels outside the base-frustum
            mask are exactly zero in both images and have exactly zero
            gradient with respect to ``pred_img``.
        """
        if loss_mask.dim() == 2:
            loss_mask = loss_mask.unsqueeze(0)
        if tuple(loss_mask.shape[-2:]) != tuple(pred_img.shape[-2:]):
            raise ValueError(
                "mask_render_pair expects a spatially resized mask, got "
                f"mask={tuple(loss_mask.shape)} render={tuple(pred_img.shape)}"
            )
        mask = loss_mask.detach().to(
            device=pred_img.device,
            dtype=pred_img.dtype,
        )
        mask = (mask > 0.5).to(dtype=pred_img.dtype)
        return pred_img * mask, ref_img * mask, mask

    @staticmethod
    def prepare_highres_reference(ref_img, pred_img):
        """Move a dataset high-resolution RGB tensor into renderer space."""
        if ref_img.ndim != 3 or ref_img.shape[0] != 3:
            raise RuntimeError(
                "high-resolution reference image must be [3,H,W], got "
                f"{tuple(ref_img.shape)}"
            )
        if not ref_img.is_floating_point():
            ref_img = ref_img.to(device=pred_img.device, dtype=pred_img.dtype)
            ref_img = ref_img / 255.0
        else:
            ref_img = ref_img.to(device=pred_img.device, dtype=pred_img.dtype)
        if ref_img.shape != pred_img.shape:
            raise RuntimeError(
                "high-resolution GT/render shape mismatch: "
                f"GT={tuple(ref_img.shape)} render={tuple(pred_img.shape)}"
            )
        return ref_img

    # Compatibility for the already-running split trainer.  New trainers use
    # the public name above instead of depending on a private helper.
    _prepare_highres_reference = prepare_highres_reference

    def _gaussian_split_render_loss(
        self,
        pred_img,
        ref_img,
        loss_mask=None,
    ):
        """F4Splat rendering objective used by split and score supervision.

        F4Splat uses MSE plus 0.05 LPIPS.  The weights remain trainer
        configuration so controlled ablations do not require another loss
        implementation.  Dataset masks are applied to both images.
        """
        return self.highres_render_loss(
            pred_img,
            ref_img,
            loss_mask,
            mse_weight=self.split_render_mse_weight,
            lpips_weight=self.split_render_lpips_weight,
        )

    def highres_render_loss(
        self,
        pred_img,
        ref_img,
        loss_mask=None,
        *,
        mse_weight=1.0,
        lpips_weight=0.05,
        ssim_weight=0.0,
        high_freq_weight=0.0,
        return_components=False,
    ):
        """Masked high-resolution RGB loss shared by refinement trainers.

        This method owns only the loss mathematics.  View selection, Gaussian
        composition and rendering remain explicit in the calling trainer.
        """
        ref_img = self.prepare_highres_reference(ref_img, pred_img)
        if loss_mask is None:
            mask = pred_img.new_ones((1, *pred_img.shape[-2:]))
            loss_pred, loss_ref = pred_img, ref_img
        else:
            if loss_mask.ndim == 2:
                loss_mask = loss_mask.unsqueeze(0)
            if tuple(loss_mask.shape[-2:]) != tuple(pred_img.shape[-2:]):
                loss_mask = F.interpolate(
                    loss_mask[None].float(),
                    size=pred_img.shape[-2:],
                    mode="nearest",
                )[0]
            loss_pred, loss_ref, mask = self.mask_render_pair(
                pred_img, ref_img, loss_mask
            )

        mse = (
            (loss_pred - loss_ref).square() * mask
        ).sum() / (mask.sum().clamp_min(1.0) * pred_img.shape[0])
        perceptual = pred_img.new_zeros(())
        if float(lpips_weight) > 0:
            perceptual = lpips(
                loss_pred.unsqueeze(0), loss_ref.unsqueeze(0)
            )
        structural = pred_img.new_zeros(())
        if float(ssim_weight) > 0:
            structural = 1.0 - ssim(
                loss_pred.unsqueeze(0), loss_ref.unsqueeze(0)
            )
        high_frequency = pred_img.new_zeros(())
        if float(high_freq_weight) > 0:
            high_frequency = self._high_frequency_gradient_loss(
                pred_img,
                ref_img,
                loss_mask,
            )
        total = (
            float(mse_weight) * mse
            + float(lpips_weight) * perceptual
            + float(ssim_weight) * structural
            + float(high_freq_weight) * high_frequency
        )
        if return_components:
            return {
                "loss": total,
                "mse": mse,
                "ssim": structural,
                "lpips": perceptual,
                "high_freq": high_frequency,
            }
        return total, mse, perceptual

    def _f4splat_score_loss(
        self,
        predicted_score,
        gradient_norm_sum,
        visibility_count,
        eligible=None,
    ):
        """Create the detached F4Splat target and apply its L1 score loss."""
        predicted_score = predicted_score.reshape(-1).float()
        gradient_norm_sum = gradient_norm_sum.reshape(-1).float()
        visibility_count = visibility_count.reshape(-1)
        if not (
            predicted_score.shape
            == gradient_norm_sum.shape
            == visibility_count.shape
        ):
            raise RuntimeError("score, gradient and visibility rows must align")

        average_gradient = gradient_norm_sum / visibility_count.clamp_min(1).float()
        target = torch.log1p(
            self.score_grad_scale * average_gradient.clamp_min(0.0)
        ).detach()
        valid = (
            (visibility_count > 0)
            & torch.isfinite(target)
            & (average_gradient > 0)
        )
        if eligible is not None:
            valid = valid & eligible.reshape(-1).bool()
        if not bool(valid.any()):
            raise RuntimeError(
                "No visible parent Gaussian received a finite score gradient"
            )
        score_loss = F.l1_loss(
            predicted_score[valid], target[valid], reduction="mean"
        )
        return score_loss, target, valid

    def _high_frequency_gradient_loss(
        self,
        pred_img,
        ref_img,
        loss_mask=None,
        pixel_weight=None,
    ):
        """Supervise full-resolution RGB gradients with extra GT-edge weight.

        Horizontal and vertical finite differences retain one-pixel text,
        hair and thin-line information that can be inexpensive under global
        RGB MSE.  A GT gradient above ``high_freq_edge_threshold`` smoothly
        receives up to ``1 + high_freq_edge_boost`` weight.

        When a geometric render mask is present, an edge is valid only if both
        adjacent pixels are inside the mask.  This prevents the artificial
        black mask boundary from being treated as image high frequency.
        """
        if pred_img.shape != ref_img.shape or pred_img.ndim != 3:
            raise RuntimeError(
                "High-frequency loss expects matching [C,H,W] tensors, got "
                f"{tuple(pred_img.shape)} and {tuple(ref_img.shape)}"
            )
        if loss_mask is None:
            mask = torch.ones(
                (1, *pred_img.shape[-2:]),
                dtype=pred_img.dtype,
                device=pred_img.device,
            )
        else:
            if loss_mask.ndim == 2:
                loss_mask = loss_mask.unsqueeze(0)
            mask = (loss_mask.detach() > 0.5).to(
                device=pred_img.device,
                dtype=pred_img.dtype,
            )

        if pixel_weight is None:
            pixel_weight = mask
        else:
            if pixel_weight.ndim == 2:
                pixel_weight = pixel_weight.unsqueeze(0)
            pixel_weight = pixel_weight.detach().to(
                device=pred_img.device,
                dtype=pred_img.dtype,
            )
            if pixel_weight.shape != mask.shape:
                raise RuntimeError(
                    "pixel_weight/mask shape mismatch: "
                    f"{tuple(pixel_weight.shape)} vs {tuple(mask.shape)}"
                )

        def axis_loss(pred_grad, ref_grad, valid, depth_edge_weight):
            error = (pred_grad - ref_grad).abs().mean(dim=0, keepdim=True)
            gt_strength = ref_grad.abs().mean(dim=0, keepdim=True)
            edge_strength = (
                gt_strength / self.high_freq_edge_threshold
            ).clamp_(0.0, 1.0)
            weight = 1.0 + self.high_freq_edge_boost * edge_strength
            # Normalize by valid edge count rather than weighted count:
            # high-frequency GT pixels must add supervision, not merely
            # redistribute a fixed loss budget away from smooth regions.
            return (
                error * weight * depth_edge_weight * valid
            ).sum() / valid.sum().clamp_min(1.0)

        pred_dx = pred_img[:, :, 1:] - pred_img[:, :, :-1]
        ref_dx = ref_img[:, :, 1:] - ref_img[:, :, :-1]
        valid_dx = mask[:, :, 1:] * mask[:, :, :-1]
        depth_weight_dx = 0.5 * (
            pixel_weight[:, :, 1:] + pixel_weight[:, :, :-1]
        )
        pred_dy = pred_img[:, 1:, :] - pred_img[:, :-1, :]
        ref_dy = ref_img[:, 1:, :] - ref_img[:, :-1, :]
        valid_dy = mask[:, 1:, :] * mask[:, :-1, :]
        depth_weight_dy = 0.5 * (
            pixel_weight[:, 1:, :] + pixel_weight[:, :-1, :]
        )
        return 0.5 * (
            axis_loss(pred_dx, ref_dx, valid_dx, depth_weight_dx)
            + axis_loss(pred_dy, ref_dy, valid_dy, depth_weight_dy)
        )

    def _gaussian_inverse_depth_weight(
        self,
        inverse_depth,
        loss_mask,
        pred_img,
    ):
        """Build detached near-to-far weights from rasterized inverse depth.

        The Gaussian rasterizer returns inverse depth, where larger positive
        values are nearer and zero denotes a render hole. Positive finite
        pixels are normalized by their per-view median and clamped to the
        configured range. Their mean is then normalized to one.

        Holes inside the geometric supervision mask receive neutral weight 1,
        rather than zero. Thus an empty render remains supervised by RGB and
        cannot reduce its loss merely by removing all projected Gaussians.
        Pixels outside the geometric mask receive exactly zero.
        """
        height, width = pred_img.shape[-2:]
        if loss_mask is None:
            valid_region = torch.ones(
                (1, height, width),
                dtype=pred_img.dtype,
                device=pred_img.device,
            )
        else:
            if loss_mask.ndim == 2:
                loss_mask = loss_mask.unsqueeze(0)
            valid_region = (loss_mask.detach() > 0.5).to(
                device=pred_img.device,
                dtype=pred_img.dtype,
            )

        if not self.render_depth_weight or inverse_depth is None:
            return valid_region

        inv_depth = inverse_depth.detach()
        if inv_depth.ndim == 2:
            inv_depth = inv_depth.unsqueeze(0)
        elif inv_depth.ndim == 3 and inv_depth.shape[0] != 1:
            inv_depth = inv_depth[:1]
        if tuple(inv_depth.shape[-2:]) != (height, width):
            inv_depth = F.interpolate(
                inv_depth.unsqueeze(0).float(),
                size=(height, width),
                mode="nearest",
            )[0]
        inv_depth = inv_depth.to(
            device=pred_img.device,
            dtype=torch.float32,
        )
        region_bool = valid_region > 0.5
        has_depth = (
            region_bool
            & torch.isfinite(inv_depth)
            & (inv_depth > self.render_inverse_depth_eps)
        )

        # Start from neutral weight inside the mask. This is also the fallback
        # when a whole view contains no rendered inverse-depth samples.
        weights = valid_region.float()
        if bool(has_depth.any()):
            median_inv_depth = inv_depth[has_depth].median().clamp_min(
                max(self.render_inverse_depth_eps, 1e-12)
            )
            relative_nearness = (
                inv_depth[has_depth] / median_inv_depth
            ).pow(self.render_depth_weight_power)
            relative_nearness = relative_nearness.clamp(
                self.render_depth_weight_min,
                self.render_depth_weight_max,
            )
            # Keep the mean weight of rendered pixels at one so this operation
            # redistributes near/far supervision without changing global scale.
            relative_nearness = relative_nearness / relative_nearness.mean().clamp_min(
                1e-12
            )
            weights[has_depth] = relative_nearness
        return weights.to(dtype=pred_img.dtype)

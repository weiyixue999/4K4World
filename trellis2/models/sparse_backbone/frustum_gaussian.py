from typing import *
import torch
import torch.nn.functional as F
from trellis2.modules import sparse as sp
from .sparse_unet import SparseUNetEncoder, SparseUNetDecoder


class FrustumGaussianEncoder(SparseUNetEncoder):
    def __init__(
        self,
        in_channels: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        down_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
    ):
        super().__init__(
            in_channels,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            down_block_type,
            block_args,
            use_fp16,
        )

    def forward(self, x, sample_posterior=True, return_raw=True):
        return super().forward(x, sample_posterior, return_raw)


class FrustumGaussianDecoder(SparseUNetDecoder):
    def __init__(
        self,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
        pred_subdiv: bool = True,
        gaussian_heads_per_voxel: int = 4,
        channels_per_head: int = 14,
        zero_init_opacity_delta: bool = False,
        zero_init_color_residual: bool = False,
        zero_init_scale_delta: bool = False,
        zero_init_position_residual: bool = False,
        zero_init_sh_rest: bool = False,
    ):
        self.gaussian_heads_per_voxel = int(gaussian_heads_per_voxel)
        self.channels_per_head = int(channels_per_head)
        self.zero_init_opacity_delta = bool(zero_init_opacity_delta)
        self.zero_init_color_residual = bool(zero_init_color_residual)
        self.zero_init_scale_delta = bool(zero_init_scale_delta)
        self.zero_init_position_residual = bool(zero_init_position_residual)
        self.zero_init_sh_rest = bool(zero_init_sh_rest)
        out_channels = int(gaussian_heads_per_voxel) * int(channels_per_head)
        super().__init__(
            out_channels,
            model_channels,
            latent_channels,
            num_blocks,
            block_type,
            up_block_type,
            block_args,
            use_fp16,
            pred_subdiv,
        )
        if self.zero_init_opacity_delta:
            self._zero_init_opacity_delta_channels()
        if self.zero_init_color_residual:
            self._zero_init_output_channel_range(0, 3)
        if self.zero_init_scale_delta:
            self._zero_init_output_channel_range(4, 7)
        if self.zero_init_position_residual:
            self._zero_init_output_channel_range(11, 14)
        if self.zero_init_sh_rest:
            self._zero_init_output_channel_range(14, self.channels_per_head)

    def _zero_init_output_channel_range(self, start: int, end: int):
        """Zero one per-head output range in both weight and bias."""
        with torch.no_grad():
            for head_idx in range(self.gaussian_heads_per_voxel):
                begin = head_idx * self.channels_per_head + int(start)
                finish = head_idx * self.channels_per_head + int(end)
                self.output_layer.weight[begin:finish].zero_()
                if self.output_layer.bias is not None:
                    self.output_layer.bias[begin:finish].zero_()

    def _zero_init_opacity_delta_channels(self):
        """Initialize Gaussian opacity-delta logits to exactly zero.

        The final decoder head layout is repeated per Gaussian head:

            [RGB(3), opacity_delta(1), scale_delta(3), quat(4), xyz_delta(3)]

        Opacity is composed as ``sigmoid(logit(base_opacity) + delta)``.
        Zero-initializing the delta rows makes the initial opacity exactly the
        configured base value, while leaving RGB/scale/rotation/xyz
        initialization unchanged.
        """
        if not hasattr(self, "output_layer"):
            return
        if self.channels_per_head <= 0:
            return
        with torch.no_grad():
            for head_idx in range(self.gaussian_heads_per_voxel):
                row = head_idx * self.channels_per_head + 3
                if row >= self.output_layer.weight.shape[0]:
                    continue
                self.output_layer.weight[row].zero_()
                if self.output_layer.bias is not None:
                    self.output_layer.bias[row].zero_()

    def forward(
        self,
        x: sp.SparseTensor,
        guide_subs=None,
        return_subs=True,
        test_debug=False,
        base_condition_delta=None,
    ):
        return_subs = bool(return_subs and self.pred_subdiv)
        decoded = self._forward_with_optional_condition(
            x,
            guide_subs=guide_subs,
            return_subs=return_subs,
            base_condition_delta=base_condition_delta,
        )
        if self.training and self.pred_subdiv:
            h, subs_gt, subs = decoded
            return (h, subs_gt, subs)
        if self.training:
            return decoded
        else:
            out_list = list(decoded) if isinstance(decoded, tuple) else [decoded]
            h = out_list[0]
            subs = out_list[1] if len(out_list) > 1 else None
            if test_debug:
                return (h, subs)
            else:
                return h

    def _forward_with_optional_condition(
        self, x: sp.SparseTensor, guide_subs=None, return_subs=False, base_condition_delta=None
    ):
        if base_condition_delta is None:
            return super().forward(x, guide_subs=guide_subs, return_subs=return_subs)
        if guide_subs is not None and self.pred_subdiv:
            raise AssertionError("Only decoders with pred_subdiv=False can be used with guide_subs")
        if return_subs and (not self.pred_subdiv):
            raise AssertionError("Only decoders with pred_subdiv=True can be used with return_subs")
        h = self.from_latent(x)
        h = h.type(self.dtype)
        subs_gt = []
        subs = []
        for i, res in enumerate(self.blocks):
            for j, block in enumerate(res):
                if i < len(self.blocks) - 1 and j == len(res) - 1:
                    if self.pred_subdiv:
                        if self.training:
                            subs_gt.append(h.get_spatial_cache("subdivision"))
                        h, sub = block(h)
                        subs.append(sub)
                    else:
                        if guide_subs is not None:
                            subdiv = guide_subs[i]
                        else:
                            cached_subdivision = h.get_spatial_cache("subdivision")
                            subdiv = (
                                h.replace(cached_subdivision)
                                if cached_subdivision is not None
                                else None
                            )
                        h = block(h, subdiv=subdiv)
                else:
                    h = block(h)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        if base_condition_delta is not None:
            h = self._inject_base_image_condition(h, base_condition_delta)
        h = self.output_layer(h)
        if self.training and self.pred_subdiv:
            return (h, subs_gt, subs)
        if return_subs:
            return (h, subs)
        return h

    def _inject_base_image_condition(
        self, h: sp.SparseTensor, condition_delta: torch.Tensor
    ) -> sp.SparseTensor:
        """Add base-image residuals only to the nearest voxel at each pixel.

        ``h`` is already at the decoder's final sparse resolution and its
        coordinates are ``[batch, plane, row, col]``.  Frustum plane indices
        increase from near to far, so the minimum plane index among voxels that
        share ``(batch,row,col)`` is the voxel closest to the base camera.

        ``condition_delta`` is dense ``[B,C,H,W]``.  It is sampled by integer
        sparse coordinates, masked to the nearest voxel, and added residually.
        Voxels behind the nearest one receive exactly zero conditioning.
        """
        if condition_delta.ndim != 4:
            raise RuntimeError(
                f"base_condition_delta must be [B,C,H,W], got {tuple(condition_delta.shape)}"
            )
        if condition_delta.shape[1] != h.feats.shape[1]:
            raise RuntimeError(
                f"Base condition/decoder channel mismatch: {condition_delta.shape[1]} vs {h.feats.shape[1]}"
            )
        coords = h.coords.long()
        batch, plane, row, col = coords.unbind(dim=1)
        batch_count, _, height, width = condition_delta.shape
        valid = (
            (batch >= 0)
            & (batch < batch_count)
            & (row >= 0)
            & (row < height)
            & (col >= 0)
            & (col < width)
        )
        if not bool(valid.all()):
            bad = (~valid).nonzero(as_tuple=False).flatten()[:8]
            raise RuntimeError(
                f"Final sparse voxel coordinates fall outside base condition map {tuple(condition_delta.shape)}; examples={coords[bad].tolist()}"
            )
        ray_key = (batch * height + row) * width + col
        sentinel = torch.iinfo(plane.dtype).max
        nearest_plane = torch.full(
            (batch_count * height * width,), sentinel, dtype=plane.dtype, device=plane.device
        )
        nearest_plane.scatter_reduce_(0, ray_key, plane, reduce="amin", include_self=True)
        is_frontmost = plane == nearest_plane[ray_key]
        sampled = condition_delta[batch, :, row, col]
        residual = sampled * is_frontmost[:, None].to(sampled.dtype)
        return h.replace(h.feats + residual.to(dtype=h.feats.dtype))

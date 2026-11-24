from typing import *
import torch
from fourk4world.modules import sparse as sp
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

    def forward(self, x: sp.SparseTensor, guide_subs=None, return_subs=True):
        return_subs = bool(return_subs and self.pred_subdiv)
        decoded = self._decode_gaussians(x, guide_subs=guide_subs, return_subs=return_subs)
        if self.training and self.pred_subdiv:
            (h, subs_gt, subs) = decoded
            return (h, subs_gt, subs)
        if self.training:
            return decoded
        else:
            out_list = list(decoded) if isinstance(decoded, tuple) else [decoded]
            h = out_list[0]
            return h

"""Lift frozen Network-A voxel features with high-resolution observations."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from typing import Literal

from ..modules import sparse as sp
from ..modules.norm import LayerNorm32
from ..modules.utils import convert_module_to_f16
from .sparse_backbone.sparse_unet import (
    SparseConvNeXtBlock3d,
    SparseResBlockC2S3d,
    SparseResBlockS2C3d,
)


class HighResolutionGaussianHead(nn.Module):
    """Trainable copy of Network A's final normalized Gaussian projection.

    The head stays independent from the decoder class.  One Gaussian uses
    14 base channels and 45 SH-3 channels.  ``out_channels`` therefore
    determines the Gaussian count; the upstream sparse features and refiner
    remain unchanged.
    """

    allow_missing_checkpoint = True
    ddp_broadcast_buffers = False

    def __init__(
        self,
        in_channels: int = 192,
        out_channels: int = 59,
        chunk_size: int = 65536,
        use_checkpoint: bool = True,
        initialization_mode: Literal["network_a", "960p_residual"] = "network_a",
        allow_missing_checkpoint: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        if self.out_channels < 59 or self.out_channels % 59:
            raise ValueError(
                f"SH-3 Gaussian output must use 59 channels per Gaussian: got {self.out_channels}"
            )
        self.gaussians_per_voxel = self.out_channels // 59
        self.chunk_size = max(1, int(chunk_size))
        self.use_checkpoint = bool(use_checkpoint)
        self.initialization_mode = str(initialization_mode)
        if self.initialization_mode not in {"network_a", "960p_residual"}:
            raise ValueError(f"Unsupported initialization_mode={self.initialization_mode!r}")
        self.allow_missing_checkpoint = bool(allow_missing_checkpoint)
        self.output_layer = sp.SparseLinear(self.in_channels, self.out_channels)
        if self.initialization_mode == "960p_residual":
            self._initialize_like_960p_decoder()

    @torch.no_grad()
    def _initialize_like_960p_decoder(self):
        """零初始化Gaussian残差，仅保留各child独立的随机rotation。"""
        heads = self.gaussians_per_voxel
        for head in range(heads):
            start = head * 14
            for begin, end in ((0, 3), (3, 4), (4, 7), (11, 14)):
                self.output_layer.weight[start + begin : start + end].zero_()
                self.output_layer.bias[start + begin : start + end].zero_()
        sh_start = heads * 14
        self.output_layer.weight[sh_start:].zero_()
        self.output_layer.bias[sh_start:].zero_()

    @torch.no_grad()
    def initialize_from(self, source):
        """从单高斯或同布局head复制参数，并正确展开多高斯通道。"""
        output_layer = getattr(source, "output_layer", source)
        source_out = int(output_layer.weight.shape[0])
        if source_out == self.out_channels:
            self.output_layer.load_state_dict(output_layer.state_dict(), strict=True)
            return self
        if source_out != 59:
            raise ValueError(
                "Multi-Gaussian initialization currently expects a 59-channel "
                f"source head, got {source_out}"
            )

        # Composer布局为 [H * base14, H * SH45]，不能直接重复完整59维。
        source_weight = output_layer.weight.detach()
        source_bias = output_layer.bias.detach()
        target_weight = self.output_layer.weight
        target_bias = self.output_layer.bias
        heads = self.gaussians_per_voxel
        for head in range(heads):
            base_slice = slice(head * 14, (head + 1) * 14)
            sh_slice = slice(heads * 14 + head * 45, heads * 14 + (head + 1) * 45)
            target_weight[base_slice].copy_(source_weight[:14])
            target_bias[base_slice].copy_(source_bias[:14])
            target_weight[sh_slice].copy_(source_weight[14:59])
            target_bias[sh_slice].copy_(source_bias[14:59])

        # 完全相同的child会保持对称；仅扰动第二个及后续child的投影权重。
        for head in range(1, heads):
            base_slice = slice(head * 14, (head + 1) * 14)
            sh_slice = slice(heads * 14 + head * 45, heads * 14 + (head + 1) * 45)
            for channel_slice in (base_slice, sh_slice):
                target_weight[channel_slice].add_(
                    torch.randn_like(target_weight[channel_slice]) * 1e-5
                )
        return self

    def _project(self, features):
        normalized = F.layer_norm(features, features.shape[-1:])
        return F.linear(
            normalized,
            self.output_layer.weight,
            self.output_layer.bias,
        )

    def forward(self, features):
        if not isinstance(features, sp.SparseTensor):
            raise TypeError("features must be a SparseTensor")
        if features.feats.shape[-1] != self.in_channels:
            raise RuntimeError(f"Expected C={self.in_channels}, got {features.feats.shape[-1]}")
        if features.feats.shape[0] <= self.chunk_size:
            normalized = features.replace(F.layer_norm(features.feats, features.feats.shape[-1:]))
            return self.output_layer(normalized)

        outputs = []
        for chunk in features.feats.split(self.chunk_size, dim=0):
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                output = torch.utils.checkpoint.checkpoint(
                    self._project,
                    chunk,
                    use_reentrant=False,
                )
            else:
                output = self._project(chunk)
            outputs.append(output)
        return features.replace(torch.cat(outputs, dim=0))


class HighResolutionVoxelRefiner(nn.Module):
    """One-level sparse U-Net over frozen Network-A decoder features.

    Inputs:
        ``network_a_features``: frozen decoder feature ``SparseTensor [N,C]``.
        ``highres_features``: row-aligned high-resolution voxel feature ``[N,C]``.

    Output:
        A ``SparseTensor [N,C]`` with unchanged coordinates.  The output head is
        zero initialized, so the initial result is exactly Network A's feature.
    """

    allow_missing_checkpoint = True
    ddp_broadcast_buffers = False

    def __init__(
        self,
        channels: int = 192,
        bottleneck_channels: int = 384,
        bottleneck_blocks: int = 2,
        mlp_ratio: float = 2.0,
        dense_chunk_size: int = 65536,
        use_checkpoint: bool = True,
        checkpoint_mode: Literal["full", "dense_only"] = "dense_only",
        use_fp16: bool = True,
        allow_missing_checkpoint: bool = True,
    ):
        super().__init__()
        self.channels = int(channels)
        self.bottleneck_channels = int(bottleneck_channels)
        if self.bottleneck_channels % 8:
            raise ValueError("bottleneck_channels must be divisible by 8")
        self.dense_chunk_size = max(1, int(dense_chunk_size))
        self.use_checkpoint = bool(use_checkpoint)
        self.checkpoint_mode = checkpoint_mode
        if self.checkpoint_mode not in {"full", "dense_only"}:
            raise ValueError(f"Unsupported checkpoint_mode={self.checkpoint_mode!r}")
        self.allow_missing_checkpoint = bool(allow_missing_checkpoint)
        self.compute_dtype = torch.float16 if use_fp16 else torch.float32

        self.highres_encoder = nn.Sequential(
            LayerNorm32(self.channels),
            nn.Linear(self.channels, self.channels),
            nn.SiLU(),
            nn.Linear(self.channels, self.channels),
        )
        block_args = {
            "use_checkpoint": self.use_checkpoint,
            "checkpoint_mode": self.checkpoint_mode,
        }
        self.input_block = SparseConvNeXtBlock3d(
            self.channels,
            mlp_ratio=float(mlp_ratio),
            **block_args,
        )
        self.downsample = SparseResBlockS2C3d(
            self.channels,
            self.bottleneck_channels,
            **block_args,
        )
        self.bottleneck = nn.ModuleList(
            [
                SparseConvNeXtBlock3d(
                    self.bottleneck_channels,
                    mlp_ratio=float(mlp_ratio),
                    **block_args,
                )
                for _ in range(int(bottleneck_blocks))
            ]
        )
        self.upsample = SparseResBlockC2S3d(
            self.bottleneck_channels,
            self.channels,
            pred_subdiv=False,
            **block_args,
        )
        self.output_block = SparseConvNeXtBlock3d(
            self.channels,
            mlp_ratio=float(mlp_ratio),
            **block_args,
        )
        self.residual_head = nn.Sequential(
            LayerNorm32(self.channels),
            nn.Linear(self.channels, self.channels),
        )

        for module in self.highres_encoder.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        if use_fp16:
            self.apply(convert_module_to_f16)

    def _run_dense(self, module, values):
        outputs = []
        for chunk in values.split(self.dense_chunk_size, dim=0):
            chunk = chunk.to(dtype=self.compute_dtype)
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                output = torch.utils.checkpoint.checkpoint(
                    module,
                    chunk,
                    use_reentrant=False,
                )
            else:
                output = module(chunk)
            outputs.append(output)
        return torch.cat(outputs, dim=0)

    @staticmethod
    def _fresh_conv_cache(tensor):
        """Preserve geometry maps while isolating flex_gemm conv caches."""
        fresh = sp.SparseTensor(tensor.feats, tensor.coords)
        fresh._scale = tensor._scale
        fresh._spatial_cache = {
            scale: {
                key: value
                for key, value in entries.items()
                if not key.startswith("SubMConv3d_neighbor_cache_")
            }
            for scale, entries in tensor._spatial_cache.items()
        }
        return fresh

    def forward(self, network_a_features, highres_features):
        if not isinstance(network_a_features, sp.SparseTensor):
            raise TypeError("network_a_features must be a SparseTensor")
        if highres_features.shape != network_a_features.feats.shape:
            raise RuntimeError(
                "highres_features must align with Network-A decoder features: "
                f"{tuple(highres_features.shape)} vs "
                f"{tuple(network_a_features.feats.shape)}"
            )
        if network_a_features.feats.shape[-1] != self.channels:
            raise RuntimeError(
                f"Expected C={self.channels}, got {network_a_features.feats.shape[-1]}"
            )

        highres_embedding = self._run_dense(
            self.highres_encoder,
            highres_features,
        )
        skip = sp.SparseTensor(
            network_a_features.feats.to(self.compute_dtype) + highres_embedding,
            network_a_features.coords,
        )
        skip = self.input_block(self._fresh_conv_cache(skip))
        context = self.downsample(self._fresh_conv_cache(skip))
        for block in self.bottleneck:
            context = block(self._fresh_conv_cache(context))
        context = self.upsample(self._fresh_conv_cache(context))
        if not torch.equal(context.coords, skip.coords):
            raise RuntimeError("Sparse U-Net upsample did not recover skip rows")
        context = context.replace(context.feats + skip.feats)
        context = self.output_block(self._fresh_conv_cache(context))
        residual = self._run_dense(self.residual_head, context.feats).to(
            network_a_features.feats.dtype
        )
        return network_a_features.replace(network_a_features.feats + residual)

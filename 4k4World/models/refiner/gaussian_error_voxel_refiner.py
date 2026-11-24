"""使用逐 voxel 渲染误差条件细化 Network-A decoder feature。"""

from typing import Literal
import torch
import torch.nn as nn
import torch.utils.checkpoint
from ...modules import sparse as sp
from ...modules.norm import LayerNorm32
from ...modules.utils import convert_module_to_f16
from ..sparse_backbone.sparse_unet import (
    SparseConvNeXtBlock3d,
    SparseResBlockC2S3d,
    SparseResBlockS2C3d,
)


class GaussianErrorVoxelRefiner(nn.Module):
    """融合误差 feature，并执行一次 2x down/up sparse 3D U-Net。

    ``network_a_features`` 是 Gaussian head 前的 ``SparseTensor [N,192]``；
    ``error_features`` 是逐行对齐的归因 feature ``[N,205]``。误差先编码为
    192维，再与 Network-A feature 拼接并投影回192维，随后由浅层 Sparse3D
    U-Net 预测 feature residual。输出坐标与行顺序保持不变，可直接送入独立
    Gaussian head。零初始化残差头使模型初始化时严格复现 Network A feature。
    """

    allow_missing_checkpoint = True
    ddp_broadcast_buffers = False

    def __init__(
        self,
        feature_channels: int = 192,
        error_channels: int = 205,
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
        self.feature_channels = int(feature_channels)
        self.error_channels = int(error_channels)
        self.bottleneck_channels = int(bottleneck_channels)
        if self.bottleneck_channels % 8:
            raise ValueError("bottleneck_channels must be divisible by 8")
        self.dense_chunk_size = max(1, int(dense_chunk_size))
        self.use_checkpoint = bool(use_checkpoint)
        self.checkpoint_mode = str(checkpoint_mode)
        if self.checkpoint_mode not in {"full", "dense_only"}:
            raise ValueError(f"Unsupported checkpoint_mode={self.checkpoint_mode!r}")
        self.allow_missing_checkpoint = bool(allow_missing_checkpoint)
        self.compute_dtype = torch.float16 if use_fp16 else torch.float32
        self.error_encoder = nn.Sequential(
            LayerNorm32(self.error_channels),
            nn.Linear(self.error_channels, self.feature_channels),
            nn.SiLU(),
            nn.Linear(self.feature_channels, self.feature_channels),
        )
        self.input_projection = nn.Sequential(
            LayerNorm32(self.feature_channels * 2),
            nn.Linear(self.feature_channels * 2, self.feature_channels),
            nn.SiLU(),
            nn.Linear(self.feature_channels, self.feature_channels),
        )
        block_args = {
            "use_checkpoint": self.use_checkpoint,
            "checkpoint_mode": self.checkpoint_mode,
        }
        self.input_block = SparseConvNeXtBlock3d(
            self.feature_channels, mlp_ratio=float(mlp_ratio), **block_args
        )
        self.downsample = SparseResBlockS2C3d(
            self.feature_channels, self.bottleneck_channels, **block_args
        )
        self.bottleneck = nn.ModuleList(
            (
                SparseConvNeXtBlock3d(
                    self.bottleneck_channels, mlp_ratio=float(mlp_ratio), **block_args
                )
                for _ in range(int(bottleneck_blocks))
            )
        )
        self.upsample = SparseResBlockC2S3d(
            self.bottleneck_channels,
            self.feature_channels,
            pred_subdiv=False,
            **block_args,
        )
        self.output_block = SparseConvNeXtBlock3d(
            self.feature_channels, mlp_ratio=float(mlp_ratio), **block_args
        )
        self.residual_head = nn.Sequential(
            LayerNorm32(self.feature_channels),
            nn.Linear(self.feature_channels, self.feature_channels),
        )
        for stack in (self.error_encoder, self.input_projection):
            for layer in stack.modules():
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)
        if use_fp16:
            self.apply(convert_module_to_f16)

    def _run_dense(self, module, *values):
        if not values or any((value.shape[0] != values[0].shape[0] for value in values)):
            raise ValueError("Dense inputs must have the same non-empty row dimension")
        outputs = []
        split_values = [value.split(self.dense_chunk_size, dim=0) for value in values]
        for chunks in zip(*split_values):
            chunks = tuple((chunk.to(self.compute_dtype) for chunk in chunks))
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                output = torch.utils.checkpoint.checkpoint(module, *chunks, use_reentrant=False)
            else:
                output = module(*chunks)
            outputs.append(output)
        return torch.cat(outputs, dim=0)

    @staticmethod
    def _fresh_conv_cache(tensor):
        """复用稀疏几何映射，但隔离 flex_gemm 卷积邻域缓存。"""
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

    def forward(self, network_a_features, error_features, return_residual=False):
        if not isinstance(network_a_features, sp.SparseTensor):
            raise TypeError("network_a_features must be a SparseTensor")
        expected = (network_a_features.feats.shape[0], self.error_channels)
        if error_features.shape != expected:
            raise RuntimeError(
                f"error_features must be row-aligned {expected}, got {tuple(error_features.shape)}"
            )
        if network_a_features.feats.shape[1] != self.feature_channels:
            raise RuntimeError(
                f"Expected Network-A C={self.feature_channels}, got {network_a_features.feats.shape[1]}"
            )
        error_embedding = self._run_dense(self.error_encoder, error_features)
        fused = self._run_dense(
            self.input_projection,
            torch.cat(
                [network_a_features.feats.to(self.compute_dtype), error_embedding],
                dim=-1,
            ),
        )
        seed = sp.SparseTensor(fused, network_a_features.coords)
        skip = self.input_block(self._fresh_conv_cache(seed))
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
        refined = network_a_features.replace(network_a_features.feats + residual)
        return (refined, residual) if return_residual else refined

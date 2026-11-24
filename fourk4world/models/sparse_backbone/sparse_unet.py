from typing import *
from contextlib import contextmanager
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from ...modules.utils import convert_module_to_f16, zero_module
from ...modules import sparse as sp
from ...modules.norm import LayerNorm32


def _copy_cache_structure(value):
    """Copy cache containers without duplicating their tensor payloads."""
    if isinstance(value, dict):
        return {key: _copy_cache_structure(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_cache_structure(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_cache_structure(item) for item in value)
    return value


@contextmanager
def _isolated_sparse_caches(sparse_inputs, snapshots):
    """Give one checkpoint execution private, deterministic spatial caches.

    Sparse operators populate ``SparseTensor._spatial_cache`` during forward.
    Without isolation, non-reentrant checkpoint recomputation sees caches that
    were absent in the original forward and can execute a different autograd
    path (for example, cached vs newly-built flex_gemm neighbor maps).
    """
    previous = [value._spatial_cache for value in sparse_inputs]
    try:
        for value, snapshot in zip(sparse_inputs, snapshots):
            value._spatial_cache = _copy_cache_structure(snapshot)
        yield
    finally:
        for value, cache in zip(sparse_inputs, previous):
            value._spatial_cache = cache


def _checkpoint_sparse(function, *args):
    """Checkpoint a sparse function with identical cache state on recompute."""
    sparse_inputs = [value for value in args if isinstance(value, sp.SparseTensor)]
    snapshots = [_copy_cache_structure(value._spatial_cache) for value in sparse_inputs]

    def context_fn():
        return (
            _isolated_sparse_caches(sparse_inputs, snapshots),
            _isolated_sparse_caches(sparse_inputs, snapshots),
        )

    return torch.utils.checkpoint.checkpoint(
        function,
        *args,
        use_reentrant=False,
        context_fn=context_fn,
    )


# encoder用的，voxel变小每次2^3倍，降采样时特征通道数与输入的特征通道数保持不变（平均or最大池化）


# decoder用的，上采样：voxel变多每次2^3倍，上采样时feature通道数与输入一样（每个新生成的voxel复制父voxel的特征）


###################### 上面的暂时用不到 #########################


# encoder用的，voxel变小每次2^3倍，降采样时特征通道数是输入的特征通道数的8倍（直接stack）
# 卷积时直接feature数目降为原本的1/8，然后8个体素聚合成一个大体素时特征就可以直接stack
# 流程： （norm+激活卷积）+下采样+（norm+激活卷积）
class SparseResBlockS2C3d(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: Optional[int] = None,
        use_checkpoint: bool = False,
        checkpoint_mode: Literal["full", "dense_only"] = "full",
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_checkpoint = use_checkpoint
        self.checkpoint_mode = checkpoint_mode
        if checkpoint_mode not in {"full", "dense_only"}:
            raise ValueError(f"Unsupported checkpoint_mode={checkpoint_mode!r}")

        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels // 8, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))
        self.skip_connection = lambda x: x.replace(
            x.feats.reshape(x.feats.shape[0], out_channels, channels * 8 // out_channels).mean(
                dim=-1
            )
        )
        self.updown = sp.SparseSpatial2Channel(2)

    def _norm1_activate(self, feats: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm1(feats))

    def _norm2_activate(self, feats: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm2(feats))

    def _dense_stage(self, function, feats: torch.Tensor) -> torch.Tensor:
        """Checkpoint only stateless dense work, never sparse geometry ops."""
        if (
            self.use_checkpoint
            and self.checkpoint_mode == "dense_only"
            and self.training
            and torch.is_grad_enabled()
        ):
            return torch.utils.checkpoint.checkpoint(
                function,
                feats,
                use_reentrant=False,
            )
        return function(feats)

    def _forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        # h/x的维度由channels - out_channels/8(conv后) - out_channels(spatial压缩2倍，特征扩大2^3倍)，最后输出out_channels维度的特征
        h = x.replace(self._dense_stage(self._norm1_activate, x.feats))
        h = self.conv1(h)
        h = self.updown(h)
        h = h.replace(self._dense_stage(self._norm2_activate, h.feats))
        h = self.conv2(h)

        # 残差连接
        x = self.updown(x)
        h = h + self.skip_connection(x)
        return h

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if (
            self.use_checkpoint
            and self.checkpoint_mode == "full"
            and self.training
            and torch.is_grad_enabled()
        ):
            return _checkpoint_sparse(self._forward, x)
        return self._forward(x)


# decoder用的，上采样：voxel变多每次2^3倍，上采样时feature通道数是输入的1/8（特征在维度上8等分进行分配）
# pred_subdiv在预测mesh/几何的时候要同时预测fine体素的占据情况，8个子voxel的占据情况，然后只有feature>0的才认为存在voxel，该voxel在会被赋予feature的1/8
# 在预测材质等信息时，该信息已经事先有pred_subdiv计算在cache中
# 整个过程为：(激活norm+conv) + 上采样 + (激活norm+conv).
# 上采样时需要计算子voxel的占据情况通过linear的方式
class SparseResBlockC2S3d(nn.Module):
    def __init__(
        self,
        channels: int,
        out_channels: Optional[int] = None,
        use_checkpoint: bool = False,
        pred_subdiv: bool = True,
        checkpoint_mode: Literal["full", "dense_only"] = "full",
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_checkpoint = use_checkpoint
        self.checkpoint_mode = checkpoint_mode
        if checkpoint_mode not in {"full", "dense_only"}:
            raise ValueError(f"Unsupported checkpoint_mode={checkpoint_mode!r}")
        self.pred_subdiv = pred_subdiv

        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels * 8, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))
        self.skip_connection = lambda x: x.replace(
            x.feats.repeat_interleave(out_channels // (channels // 8), dim=1)
        )
        if pred_subdiv:
            self.to_subdiv = sp.SparseLinear(channels, 8)
        self.updown = sp.SparseChannel2Spatial(2)

    def _norm1_activate(self, feats: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm1(feats))

    def _norm2_activate(self, feats: torch.Tensor) -> torch.Tensor:
        return F.silu(self.norm2(feats))

    def _dense_stage(self, function, feats: torch.Tensor) -> torch.Tensor:
        """Checkpoint only stateless dense work, never sparse geometry ops."""
        if (
            self.use_checkpoint
            and self.checkpoint_mode == "dense_only"
            and self.training
            and torch.is_grad_enabled()
        ):
            return torch.utils.checkpoint.checkpoint(
                function,
                feats,
                use_reentrant=False,
            )
        return function(feats)

    def _forward(self, x: sp.SparseTensor, subdiv: sp.SparseTensor = None) -> sp.SparseTensor:
        if self.pred_subdiv:
            subdiv = self.to_subdiv(x)
        h = x.replace(self._dense_stage(self._norm1_activate, x.feats))
        h = self.conv1(h)
        subdiv_binarized = subdiv.replace(subdiv.feats > 0) if subdiv is not None else None
        h = self.updown(h, subdiv_binarized)
        h = h.replace(self._dense_stage(self._norm2_activate, h.feats))
        h = self.conv2(h)
        # 残差连接
        x = self.updown(x, subdiv_binarized)
        h = h + self.skip_connection(x)
        if self.pred_subdiv:
            return h, subdiv
        else:
            return h

    def forward(self, x: sp.SparseTensor, subdiv: sp.SparseTensor = None) -> sp.SparseTensor:
        if (
            self.use_checkpoint
            and self.checkpoint_mode == "full"
            and self.training
            and torch.is_grad_enabled()
        ):
            return _checkpoint_sparse(self._forward, x, subdiv)
        return self._forward(x, subdiv)


# NeXt 来自ConvNeXt论文，是对传统CNN的现代化改进，把ResNet结构用Transformer风格改造。
# 其实就是卷积+norm+mlp
class SparseConvNeXtBlock3d(nn.Module):
    def __init__(
        self,
        channels: int,
        mlp_ratio: float = 4.0,
        use_checkpoint: bool = False,
        mlp_chunk_size: int = 16384,
        checkpoint_mode: Literal["full", "dense_only"] = "full",
    ):
        super().__init__()
        self.channels = channels
        self.use_checkpoint = use_checkpoint
        self.checkpoint_mode = checkpoint_mode
        if checkpoint_mode not in {"full", "dense_only"}:
            raise ValueError(f"Unsupported checkpoint_mode={checkpoint_mode!r}")
        self.mlp_chunk_size = int(mlp_chunk_size)
        if self.mlp_chunk_size <= 0:
            raise ValueError("mlp_chunk_size must be positive")

        self.norm = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.conv = sp.SparseConv3d(channels, channels, 3)
        self.mlp = nn.Sequential(
            nn.Linear(channels, int(channels * mlp_ratio)),
            nn.SiLU(),
            zero_module(nn.Linear(int(channels * mlp_ratio), channels)),
        )

    def _dense_chunk(self, feats: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.norm(feats))

    def _dense_forward(self, feats: torch.Tensor) -> torch.Tensor:
        """Checkpoint and materialize the pointwise tail one voxel chunk at a time."""
        output = torch.empty_like(feats)
        start = 0
        for chunk in feats.split(self.mlp_chunk_size, dim=0):
            if (
                self.use_checkpoint
                and self.checkpoint_mode == "dense_only"
                and self.training
                and torch.is_grad_enabled()
            ):
                chunk_output = torch.utils.checkpoint.checkpoint(
                    self._dense_chunk,
                    chunk,
                    use_reentrant=False,
                )
            else:
                chunk_output = self._dense_chunk(chunk)
            end = start + chunk.shape[0]
            output[start:end] = chunk_output
            start = end
        return output

    def _forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        h = self.conv(x)
        return h.replace(self.mlp(self.norm(h.feats))) + x

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if (
            self.use_checkpoint
            and self.checkpoint_mode == "full"
            and self.training
            and torch.is_grad_enabled()
        ):
            return _checkpoint_sparse(self._forward, x)
        # In dense-only mode flex_gemm executes exactly once while the pure
        # Tensor tail is recomputed during backward.
        h = self.conv(x)
        h_feats = self._dense_forward(h.feats)
        return h.replace(h_feats) + x


class SparseUNetEncoder(nn.Module):
    """
    Sparse encoder-decoder backbone.
    """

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
        super().__init__()
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.num_blocks = num_blocks
        self.dtype = torch.float16 if use_fp16 else torch.float32

        # 输入转化为model_channels的第一个特征维度
        self.input_layer = sp.SparseLinear(in_channels, model_channels[0])
        # 输出转化为latent特征维度的2倍
        self.to_latent = sp.SparseLinear(model_channels[-1], 2 * latent_channels)

        self.blocks = nn.ModuleList([])
        # [0, 4, 8, 16, 4]
        for i in range(len(num_blocks)):
            self.blocks.append(nn.ModuleList([]))
            for j in range(num_blocks[i]):
                self.blocks[-1].append(
                    globals()[block_type[i]](
                        model_channels[i],
                        **block_args[i],
                    )
                )
            if i < len(num_blocks) - 1:
                self.blocks[-1].append(
                    globals()[down_block_type[i]](
                        model_channels[i],
                        model_channels[i + 1],
                        **block_args[i],
                    )
                )

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.blocks.apply(convert_module_to_f16)


    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)


class SparseUNetDecoder(nn.Module):
    """
    Sparse encoder-decoder backbone.
    """

    def __init__(
        self,
        out_channels: int,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
        pred_subdiv: bool = True,
    ):
        super().__init__()
        self.out_channels = out_channels
        self.model_channels = model_channels
        self.num_blocks = num_blocks
        self.use_fp16 = use_fp16
        self.pred_subdiv = pred_subdiv
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.low_vram = False

        self.output_layer = sp.SparseLinear(model_channels[-1], out_channels)
        self.from_latent = sp.SparseLinear(latent_channels, model_channels[0])

        self.blocks = nn.ModuleList([])
        #  [4, 16, 8, 4, 0] len = 5, i=1,2,3,4
        # 4con+up 16con+up 8con+up 4con+up
        for i in range(len(num_blocks)):
            self.blocks.append(nn.ModuleList([]))
            for j in range(num_blocks[i]):
                self.blocks[-1].append(
                    globals()[block_type[i]](
                        model_channels[i],
                        **block_args[i],
                    )
                )
            if i < len(num_blocks) - 1:
                self.blocks[-1].append(
                    globals()[up_block_type[i]](
                        model_channels[i],
                        model_channels[i + 1],
                        pred_subdiv=pred_subdiv,
                        **block_args[i],
                    )
                )

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.blocks.apply(convert_module_to_f16)


    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

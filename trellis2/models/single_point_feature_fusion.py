"""融合已经对齐到同一个 point 的多来源图像特征。

本文件中的模块只改变 feature channel，不改变 point 数量，也不执行
point-to-voxel 聚合。所有输入的第 ``i`` 行必须描述同一个 observation。
"""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class ContextFeatureResidual(nn.Module):
    """把同一 point 的上下文化描述符作为 residual 注入视觉特征。"""

    allow_missing_checkpoint = True

    def __init__(
        self,
        in_channels: int = 128,
        out_channels: int = 192,
        hidden_channels: int = 192,
        dropout: float = 0.0,
        chunk_size: int = 32768,
        use_fp16: bool = False,
        use_checkpoint: bool = True,
        zero_init_output: bool = True,
        allow_missing_checkpoint: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.chunk_size = int(chunk_size)
        self.use_checkpoint = bool(use_checkpoint)
        self.allow_missing_checkpoint = bool(allow_missing_checkpoint)
        self.proj = nn.Sequential(
            nn.LayerNorm(self.in_channels),
            nn.Linear(self.in_channels, int(hidden_channels)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_channels), self.out_channels),
        )
        if zero_init_output:
            nn.init.zeros_(self.proj[-1].weight)
            nn.init.zeros_(self.proj[-1].bias)
        if use_fp16:
            self.convert_to_fp16()

    def convert_to_fp16(self):
        self.half()

    def convert_to_fp32(self):
        self.float()

    def forward(self, visual, context):
        if visual.ndim != 2 or visual.shape[1] != self.out_channels:
            raise RuntimeError(
                f"Expected visual [N,{self.out_channels}], got {tuple(visual.shape)}"
            )
        if context.ndim != 2 or context.shape != (visual.shape[0], self.in_channels):
            raise RuntimeError(
                f"Expected context [{visual.shape[0]},{self.in_channels}], got {tuple(context.shape)}"
            )
        dtype = self.proj[0].weight.dtype
        chunk_size = self.chunk_size if self.chunk_size > 0 else max(visual.shape[0], 1)
        residuals = []
        for start in range(0, context.shape[0], chunk_size):
            chunk = context[start : start + chunk_size].to(dtype=dtype)
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                residuals.append(checkpoint(self.proj, chunk, use_reentrant=False))
            else:
                residuals.append(self.proj(chunk))
        residual = (
            torch.cat(residuals, dim=0)
            if residuals
            else context.new_empty((0, self.out_channels), dtype=dtype)
        )
        return visual.to(dtype=dtype) + residual


class CnnDinoConcatFusion(nn.Module):
    """Concatenate point-aligned CNN/DINO descriptors and project once."""

    allow_missing_checkpoint = True

    def __init__(
        self,
        cnn_channels=192,
        dino_channels=192,
        out_channels=192,
        hidden_channels=192,
        dropout=0.0,
        chunk_size=32768,
        use_checkpoint=False,
        use_fp16=False,
        allow_missing_checkpoint=True,
    ):
        super().__init__()
        self.cnn_channels = int(cnn_channels)
        self.dino_channels = int(dino_channels)
        self.out_channels = int(out_channels)
        self.chunk_size = int(chunk_size)
        self.use_checkpoint = bool(use_checkpoint)
        self.allow_missing_checkpoint = bool(allow_missing_checkpoint)
        input_channels = self.cnn_channels + self.dino_channels
        self.proj = nn.Sequential(
            nn.LayerNorm(input_channels),
            nn.Linear(input_channels, int(hidden_channels)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_channels), self.out_channels),
        )
        if use_fp16:
            self.convert_to_fp16()

    def convert_to_fp16(self):
        self.half()

    def convert_to_fp32(self):
        self.float()

    def _forward_chunk(self, cnn, dino):
        return self.proj(torch.cat([cnn, dino], dim=-1))

    def forward(self, cnn_features, dino_features):
        if cnn_features.ndim != 2 or cnn_features.shape[1] != self.cnn_channels:
            raise RuntimeError(
                f"Expected CNN [N,{self.cnn_channels}], got {tuple(cnn_features.shape)}"
            )
        if dino_features.ndim != 2 or dino_features.shape[1] != self.dino_channels:
            raise RuntimeError(
                f"Expected DINO [N,{self.dino_channels}], got {tuple(dino_features.shape)}"
            )
        if cnn_features.shape[0] != dino_features.shape[0]:
            raise RuntimeError("CNN and DINO point counts must match")
        dtype = next(self.parameters()).dtype
        outputs = []
        chunk_size = max(1, self.chunk_size)
        for start in range(0, cnn_features.shape[0], chunk_size):
            end = min(start + chunk_size, cnn_features.shape[0])
            cnn = cnn_features[start:end].to(dtype=dtype)
            dino = dino_features[start:end].to(dtype=dtype)
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                outputs.append(checkpoint(self._forward_chunk, cnn, dino, use_reentrant=False))
            else:
                outputs.append(self._forward_chunk(cnn, dino))
        if outputs:
            return torch.cat(outputs, dim=0)
        return cnn_features.new_empty((0, self.out_channels), dtype=dtype)


class HighResolutionPointFeatureFusion(nn.Module):
    """把同一个高分辨率 point 的局部和上下文特征编码为 192 维。

    ``local_features`` 与 ``context_features`` 的行严格对齐。模块不读取
    ``owner/rank``，point-to-voxel 聚合由 ``multiviewfusion.py`` 负责。
    """

    allow_missing_checkpoint = True
    ddp_broadcast_buffers = False

    def __init__(
        self,
        local_channels: int = 64,
        context_channels: int = 80,
        hidden_channels: int = 192,
        out_channels: int = 192,
        dropout: float = 0.0,
        chunk_size: int = 32768,
        use_fp16: bool = True,
        use_checkpoint: bool = True,
        allow_missing_checkpoint: bool = True,
    ):
        super().__init__()
        self.local_channels = int(local_channels)
        self.context_channels = int(context_channels)
        self.out_channels = int(out_channels)
        self.chunk_size = int(chunk_size)
        self.use_checkpoint = bool(use_checkpoint)
        self.allow_missing_checkpoint = bool(allow_missing_checkpoint)
        if (
            min(
                self.local_channels,
                self.context_channels,
                int(hidden_channels),
                self.out_channels,
            )
            <= 0
        ):
            raise ValueError("Feature channel counts must all be positive")
        self.local_norm = nn.LayerNorm(self.local_channels)
        self.context_norm = nn.LayerNorm(self.context_channels)
        self.mlp = nn.Sequential(
            nn.Linear(self.local_channels + self.context_channels, int(hidden_channels)),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(int(hidden_channels), self.out_channels),
        )
        if use_fp16:
            self.convert_to_fp16()

    def convert_to_fp16(self):
        self.half()

    def convert_to_fp32(self):
        self.float()

    def _forward_chunk(self, local_features, context_features):
        dtype = self.mlp[0].weight.dtype
        local = self.local_norm(local_features.to(dtype=dtype))
        context = self.context_norm(context_features.to(dtype=dtype))
        return self.mlp(torch.cat([local, context], dim=-1))

    def forward(self, local_features, context_features):
        if local_features.ndim != 2 or local_features.shape[1] != self.local_channels:
            raise RuntimeError(
                f"HighResolutionPointFeatureFusion expects local_features [T,{self.local_channels}], got {tuple(local_features.shape)}"
            )
        if context_features.ndim != 2 or context_features.shape[1] != self.context_channels:
            raise RuntimeError(
                f"HighResolutionPointFeatureFusion expects context_features [T,{self.context_channels}], got {tuple(context_features.shape)}"
            )
        if local_features.shape[0] != context_features.shape[0]:
            raise RuntimeError(
                f"local_features and context_features must describe the same points, got T={local_features.shape[0]} and T={context_features.shape[0]}"
            )
        if local_features.device != context_features.device:
            raise RuntimeError(
                f"local_features and context_features must be on the same device, got {local_features.device} and {context_features.device}"
            )
        point_count = local_features.shape[0]
        dtype = self.mlp[0].weight.dtype
        if point_count == 0:
            return local_features.new_empty((0, self.out_channels), dtype=dtype)
        chunk_size = self.chunk_size if self.chunk_size > 0 else point_count
        outputs = []
        for start in range(0, point_count, chunk_size):
            local = local_features[start : start + chunk_size]
            context = context_features[start : start + chunk_size]
            if self.use_checkpoint and self.training and torch.is_grad_enabled():
                output = checkpoint(self._forward_chunk, local, context, use_reentrant=False)
            else:
                output = self._forward_chunk(local, context)
            outputs.append(output)
        return torch.cat(outputs, dim=0)

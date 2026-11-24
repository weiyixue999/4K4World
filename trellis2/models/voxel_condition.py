"""Residual conditioning of a fused voxel feature by explicit cell state."""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


class VoxelConditionResidual(nn.Module):
    """Return ``query + MLP([query, condition])`` without changing width.

    The output projection is zero initialized so enabling the module preserves
    the unconditioned QueryFusion result at initialization.
    """

    def __init__(
        self,
        query_channels=192,
        condition_channels=8,
        hidden_channels=192,
        chunk_size=32768,
        use_fp16=True,
    ):
        super().__init__()
        self.query_channels = int(query_channels)
        self.condition_channels = int(condition_channels)
        self.chunk_size = max(1, int(chunk_size))
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.mlp = nn.Sequential(
            nn.Linear(
                self.query_channels + self.condition_channels,
                int(hidden_channels),
            ),
            nn.SiLU(),
            nn.Linear(int(hidden_channels), self.query_channels),
        )
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        if use_fp16:
            self.mlp.to(dtype=self.dtype)

    def forward(self, query_feature, condition):
        if query_feature.shape[-1] != self.query_channels:
            raise RuntimeError(
                f"Expected query C={self.query_channels}, got {query_feature.shape[-1]}"
            )
        if condition.shape[:-1] != query_feature.shape[:-1]:
            raise RuntimeError(
                "Voxel condition/query leading shapes differ: "
                f"{tuple(condition.shape)} vs {tuple(query_feature.shape)}"
            )
        if condition.shape[-1] != self.condition_channels:
            raise RuntimeError(
                f"Expected condition C={self.condition_channels}, got {condition.shape[-1]}"
            )
        outputs = []
        for start in range(0, query_feature.shape[0], self.chunk_size):
            end = min(start + self.chunk_size, query_feature.shape[0])
            query_chunk = query_feature[start:end]
            inputs = torch.cat(
                [
                    query_chunk,
                    condition[start:end].to(dtype=query_feature.dtype),
                ],
                dim=-1,
            ).to(dtype=self.dtype)
            if self.training:
                residual = checkpoint(self.mlp, inputs, use_reentrant=False)
            else:
                residual = self.mlp(inputs)
            outputs.append(query_chunk + residual.to(dtype=query_feature.dtype))
        return torch.cat(outputs, dim=0)

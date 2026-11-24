"""把同一 voxel 内的多个 point/view observations 聚合为 voxel feature。

本文件只处理 point-to-voxel 这一维度的归约：普通/加权 mean、mean-max
以及 query fusion。不同 backbone 在同一个 point 上的 channel 融合属于
``single_point_feature_fusion.py``，不应放在这里。
"""

import torch
import torch.nn as nn
import torch.utils.checkpoint


def scatter_mean_by_owner(features, owner, voxel_count, weights=None):
    """按 observation owner 计算每个 voxel 的（可加权）均值。

    Args:
        features: ``[T,C]``，逐 point/observation 特征。
        owner: ``[T]``，每个 observation 对应的 voxel 行号。
        voxel_count: 输出 voxel 数 ``M``。
        weights: 可选 ``[T]`` 或 ``[T,1]`` 非负权重。

    Returns:
        ``(voxel_features, visible)``，形状分别为 ``[M,C]`` 和 ``[M]``。
    """
    if features.ndim != 2:
        raise RuntimeError(f"features must be [T,C], got {tuple(features.shape)}")
    owner = owner.to(device=features.device, dtype=torch.long).reshape(-1)
    if owner.numel() != features.shape[0]:
        raise RuntimeError(f"owner must have T={features.shape[0]} rows, got {owner.numel()}")
    voxel_count = int(voxel_count)
    if voxel_count < 0:
        raise ValueError(f"voxel_count must be non-negative, got {voxel_count}")
    sums = features.new_zeros((voxel_count, features.shape[-1]))
    if weights is None:
        sums.index_add_(0, owner, features)
        counts = torch.bincount(owner, minlength=voxel_count)
        visible = counts > 0
        sums.div_(counts.clamp_min(1).to(features.dtype).unsqueeze(1))
        return (sums, visible)
    weights = weights.to(device=features.device, dtype=features.dtype)
    if weights.ndim == 1:
        weights = weights.unsqueeze(1)
    if weights.shape != (features.shape[0], 1):
        raise RuntimeError(
            f"weights must be [T] or [T,1], got {tuple(weights.shape)} for features {tuple(features.shape)}"
        )
    sums.index_add_(0, owner, features * weights)
    weight_sums = features.new_zeros((voxel_count, 1))
    weight_sums.index_add_(0, owner, weights)
    visible = weight_sums[:, 0] > 0
    sums.div_(weight_sums.clamp_min(torch.finfo(features.dtype).eps))
    return (sums, visible)


class MeanFeatureFusion(nn.Module):
    """Project one already-averaged point feature per voxel to encoder width.

    The trainer performs the confidence/ownership-aware scatter mean without
    materializing a padded ``[voxel, point, channel]`` tensor.  This module is
    intentionally only the small learnable projection that follows that mean.
    Its ``input_proj`` layout matches the projection prefix of the historical
    QueryFeatureFusion checkpoint, so those weights remain reusable.
    """

    allow_missing_checkpoint = True

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 192,
        hidden_channels: int = 192,
        dropout: float = 0.0,
        chunk_size: int = 32768,
        use_fp16: bool = False,
        allow_missing_checkpoint: bool = True,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.hidden_channels = int(hidden_channels)
        self.chunk_size = int(chunk_size)
        self.allow_missing_checkpoint = bool(allow_missing_checkpoint)
        self.input_proj = nn.Sequential(
            nn.LayerNorm(self.in_channels),
            nn.Linear(self.in_channels, self.hidden_channels),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_channels, self.out_channels),
        )
        if use_fp16:
            self.convert_to_fp16()

    def convert_to_fp16(self):
        self.half()

    def convert_to_fp32(self):
        self.float()

    def forward(self, features):
        if features.ndim != 2 or features.shape[-1] != self.in_channels:
            raise RuntimeError(
                f"MeanFeatureFusion expects averaged [N,Cin] features, got {tuple(features.shape)} with Cin={self.in_channels}"
            )
        chunk_size = self.chunk_size if self.chunk_size > 0 else features.shape[0]
        parameter_dtype = self.input_proj[0].weight.dtype
        return torch.cat(
            [
                self.input_proj(features[start : start + chunk_size].to(parameter_dtype))
                for start in range(0, features.shape[0], chunk_size)
            ],
            dim=0,
        )


def aggregate_voxel_observations(
    observations,
    features,
    *,
    fusion=None,
    fusion_name="point_fusion",
    average=False,
    weights=None,
):
    """把 flat observations 聚合成与 ``observations.coords`` 对齐的 voxel 特征。

    mean 路径直接 scatter，不产生 padded tensor；学习式聚合路径只按 voxel
    分块构造 ``[Mc,Pmax,C]``，从而限制峰值显存。
    """
    if average:
        return scatter_mean_by_owner(
            features,
            observations.owner,
            observations.voxel_count,
            weights=weights,
        )[0]
    if fusion is None:
        raise RuntimeError(f"{fusion_name} is required for voxel feature fusion")

    fusion_module = fusion.module if hasattr(fusion, "module") else fusion
    expected = getattr(fusion_module, "in_channels", None)
    if expected is not None and int(expected) != features.shape[-1]:
        raise RuntimeError(
            f"{fusion_name} expects {expected} channels but observations produced "
            f"{features.shape[-1]}."
        )
    return _fuse_observations_in_chunks(
        features,
        observations.owner,
        observations.rank,
        observations.voxel_count,
        observations.max_points_per_voxel,
        fusion,
        int(getattr(fusion_module, "chunk_size", 32768)),
    )


def _fuse_observations_in_chunks(
    features,
    owner,
    rank,
    voxel_count,
    max_points_per_voxel,
    fusion,
    chunk_size,
):
    """分块 pack flat observations，并执行学习式 point-to-voxel fusion。"""
    chunk_size = max(1, int(chunk_size))
    outputs = []
    point_outputs = []
    returns_point_features = None
    for voxel_start in range(0, int(voxel_count), chunk_size):
        voxel_end = min(voxel_start + chunk_size, int(voxel_count))
        point_start = int(
            torch.searchsorted(
                owner, torch.tensor(voxel_start, device=owner.device)
            ).item()
        )
        point_end = int(
            torch.searchsorted(
                owner, torch.tensor(voxel_end, device=owner.device)
            ).item()
        )
        local_owner = owner[point_start:point_end] - voxel_start
        local_rank = rank[point_start:point_end]
        dense = torch.zeros(
            (
                voxel_end - voxel_start,
                int(max_points_per_voxel),
                features.shape[-1],
            ),
            dtype=features.dtype,
            device=features.device,
        )
        valid = torch.zeros(
            (voxel_end - voxel_start, int(max_points_per_voxel)),
            dtype=torch.bool,
            device=features.device,
        )
        dense[local_owner, local_rank] = features[point_start:point_end]
        valid[local_owner, local_rank] = True
        result = fusion(dense, valid)
        result_is_tuple = isinstance(result, tuple)
        if returns_point_features is None:
            returns_point_features = result_is_tuple
        elif returns_point_features != result_is_tuple:
            raise RuntimeError("Point fusion changed its return type between chunks")
        if result_is_tuple:
            fused_chunk, dense_point_features = result
            outputs.append(fused_chunk)
            point_outputs.append(dense_point_features[local_owner, local_rank])
        else:
            outputs.append(result)
    fused = torch.cat(outputs, dim=0)
    if returns_point_features:
        return fused, torch.cat(point_outputs, dim=0)
    return fused


"""Geometry shared by frustum-voxel construction and Gaussian composition.

This module owns the mapping between metric camera-space points and the
projective sparse lattice ``[plane, row, col]``.  It deliberately contains no
Dataset, feature extraction, fusion, or training logic.
"""

from __future__ import annotations

import torch

from .utils import PlaneSampler
from .folded import project as folded_project, unproject as folded_unproject


def build_planes_depth(args, device, plane_intrinsic=None):
    """Return increasing metric depths for the configured frustum planes.

    ``plane_intrinsic`` is the pixel-space ``[fx, fy, cx, cy]`` intrinsic at
    the frustum-plane resolution.  It is required by ``pixel_footprint`` and
    unused by the historical hybrid sampling mode.
    """
    mode = str(getattr(args, "plane_sampling_mode", "hybrid_uniform_disparity")).lower()
    if mode == "hybrid_uniform_disparity":
        disparity = PlaneSampler.hybrid_increasing(
            args.near_scale,
            args.far_scale,
            args.first_level_scale,
            args.first_level_num_plane,
            args.num_plane - args.first_level_num_plane,
            delta_M=args.delta_M,
        )
        return torch.flip(torch.reciprocal(disparity), dims=[0]).to(
            device=device, dtype=torch.float32
        )

    if mode == "pixel_footprint":
        if plane_intrinsic is None:
            raise ValueError(
                "plane_intrinsic is required when plane_sampling_mode='pixel_footprint'"
            )
        intrinsic = torch.as_tensor(plane_intrinsic, device=device, dtype=torch.float32).reshape(-1)
        if intrinsic.numel() != 4:
            raise ValueError(
                f"plane_intrinsic must contain [fx, fy, cx, cy], got shape={tuple(intrinsic.shape)}"
            )
        return PlaneSampler.pixel_footprint_depths(
            near=args.near_scale,
            num_planes=args.num_plane,
            fx_pixel=intrinsic[0],
            fy_pixel=intrinsic[1],
            device=device,
        )

    raise ValueError(f"Unsupported plane_sampling_mode={mode!r}")


def points_to_voxels(points, normalized_intrinsic, planes_depth, args):
    """Map camera-space points to their nearest frustum-voxel coordinates.

    Args:
        points: ``[N,3]`` XYZ points in the base-camera coordinate system.
        normalized_intrinsic: ``[3,3]`` intrinsic normalized by plane width
            and height, matching the historical ``K_plane`` convention.
        planes_depth: Increasing metric depths with shape ``[num_plane]``.
        args: Object exposing ``plane_w``, ``plane_h`` and ``num_plane``.

    Returns:
        ``coords``: valid integer coordinates ``[M,3]`` ordered as
        ``[plane,row,col]``.
        ``valid_points``: boolean mask ``[N]`` selecting the source points
        represented by ``coords``.
    """
    intrinsic = normalized_intrinsic.to(points.device).float()
    fx = intrinsic[0, 0] * args.plane_w
    fy = intrinsic[1, 1] * args.plane_h
    cx = intrinsic[0, 2] * args.plane_w
    cy = intrinsic[1, 2] * args.plane_h

    folded = getattr(args, "folded_frustum", False)
    if folded:
        depth, projected_row, projected_col, finite_depth = folded_project(
            points, torch.stack([fx, fy, cx, cy]), args.plane_w // 3
        )
    else:
        depth = points[:, 2]
        finite_depth = torch.isfinite(depth) & (depth > 1e-6)
    depth = depth[finite_depth].contiguous()

    sorted_depth, sorted_indices = torch.sort(planes_depth)
    insertion = torch.searchsorted(sorted_depth, depth).clamp(0, sorted_depth.numel() - 1)
    left = (insertion - 1).clamp(0, sorted_depth.numel() - 1)
    right = insertion
    nearest = torch.where(
        (depth - sorted_depth[left]).abs() <= (depth - sorted_depth[right]).abs(),
        left,
        right,
    )
    plane = sorted_indices[nearest].long()
    if folded:
        col = torch.round(projected_col[finite_depth]).long()
        row = torch.round(projected_row[finite_depth]).long()
    else:
        finite_points = points[finite_depth]
        col = torch.round(finite_points[:, 0] / depth * fx + cx).long()
        row = torch.round(finite_points[:, 1] / depth * fy + cy).long()
    inside = (
        (plane >= 0)
        & (plane < args.num_plane)
        & (row >= 0)
        & (row < args.plane_h)
        & (col >= 0)
        & (col < args.plane_w)
    )

    coords = torch.stack([plane[inside], row[inside], col[inside]], dim=1).int()
    valid_points = torch.zeros(finite_depth.shape[0], dtype=torch.bool, device=points.device)
    valid_points[finite_depth.nonzero(as_tuple=False).flatten()[inside]] = True
    return coords, valid_points


def voxel_coords_to_xyz(
    coords,
    normalized_intrinsic,
    args,
    device,
    plane_intrinsic=None,
):
    """Decode ``[plane,row,col]`` centers to base-camera metric XYZ."""
    planes_depth = build_planes_depth(args, device, plane_intrinsic)
    coords = coords.to(device=device)
    intrinsic = normalized_intrinsic.to(device=device, dtype=torch.float32)
    fx = intrinsic[0, 0] * args.plane_w
    fy = intrinsic[1, 1] * args.plane_h
    cx = intrinsic[0, 2] * args.plane_w
    cy = intrinsic[1, 2] * args.plane_h
    plane = coords[:, 0].long().clamp(0, planes_depth.numel() - 1)
    row = coords[:, 1].float()
    col = coords[:, 2].float()
    depth = planes_depth[plane]
    if getattr(args, "folded_frustum", False):
        return folded_unproject(depth, row, col, torch.stack([fx, fy, cx, cy]), args.plane_w // 3)
    x = (col - cx) / fx.clamp_min(1e-8) * depth
    y = (row - cy) / fy.clamp_min(1e-8) * depth
    return torch.stack([x, y, depth], dim=1).float()


__all__ = ["build_planes_depth", "points_to_voxels", "voxel_coords_to_xyz"]

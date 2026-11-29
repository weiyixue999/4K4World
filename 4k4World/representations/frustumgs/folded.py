"""Three hinged perspective facets with a shared optical center.

The central facet is unchanged. Side facets are reflected across the central
boundary rays; whole vertical edges coincide at every depth, including for
an off-center principal point. Coordinates are a single [depth,row,col] grid.
"""
import math
import torch


def facet_parameters(intrinsic, width):
    """Return intrinsics, seam angles, and per-facet yaw/principal points.

    ``intrinsic`` is [fx, fy, cx, cy] in the unfolded grid; ``width`` is
    one facet's width. Facets are ordered left, center, right.
    """
    fx, fy, shifted_cx, cy = intrinsic.unbind(-1)
    cx = shifted_cx - width
    left = torch.atan(-cx / fx)
    right = torch.atan((width - cx) / fx)
    if not bool((fx > 0) & (fy > 0) & (cx > 0) & (cx < width)):
        raise ValueError('Folded frustum requires positive focal lengths and cx inside the base image')
    if not bool((2 * left - right > -math.pi) & (2 * right - left < math.pi)):
        raise ValueError('Folded frustum coverage must not cross the backward angular seam')
    angles = torch.stack([2 * left, left * 0, 2 * right])
    centers = torch.stack([width - cx, cx, width - cx])
    return fx, fy, cy, left, right, angles, centers


def rotation(angle):
    """Rotation from facet-local coordinates into the base camera frame."""
    c, s = torch.cos(angle), torch.sin(angle)
    z, o = c * 0, c * 0 + 1
    return torch.stack([c, z, s, z, o, z, -s, z, c]).reshape(3, 3)


def project(points, intrinsic, width):
    """Return local depth, grid row/column, and angular/depth validity.

    Row bounds are checked by the caller, which knows the grid height.
    """
    fx, fy, cy, left, right, angles, centers = facet_parameters(intrinsic, width)
    yaw = torch.atan2(points[..., 0], points[..., 2])
    tile = torch.where(yaw < left, 0, torch.where(yaw >= right, 2, 1))
    c, s = torch.cos(angles[tile]), torch.sin(angles[tile])
    x = c * points[..., 0] - s * points[..., 2]
    depth = s * points[..., 0] + c * points[..., 2]
    safe = depth.clamp_min(1e-8)
    local_col = fx * x / safe + centers[tile]
    row = fy * points[..., 1] / safe + cy
    col = local_col + tile * width
    valid = (torch.isfinite(points).all(-1) & (depth > 1e-6)
             & (yaw >= 2 * left - right) & (yaw < 2 * right - left))
    return depth, row, col, valid


def unproject(depth, row, col, intrinsic, width):
    """Map local facet depth and unfolded grid coordinates to base-frame XYZ."""
    fx, fy, cy, _, _, angles, centers = facet_parameters(intrinsic, width)
    tile = torch.div(col, width, rounding_mode='floor').long().clamp(0, 2)
    x = (col - tile * width - centers[tile]) / fx * depth
    y = (row - cy) / fy * depth
    c, s = torch.cos(angles[tile]), torch.sin(angles[tile])
    return torch.stack([c * x + s * depth, y, -s * x + c * depth], dim=-1)

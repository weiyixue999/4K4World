"""Common utilities for frustum RGB-D datasets.

The dataset class should describe the data flow; this file owns reusable image,
depth, intrinsic, point-cloud, render-mask and scene-scale helpers.
"""

from __future__ import annotations

from io import BytesIO

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def normalize_spherical_pose_scale(frames, target_radius=4.5):
    """Normalize orbit radius, falling back to path length for a distant focus."""
    centers = np.stack([frame["c2w"][:3, 3] for frame in frames]).astype(np.float64)
    directions = np.stack([frame["c2w"][:3, 2] for frame in frames]).astype(np.float64)
    directions /= np.linalg.norm(directions, axis=1, keepdims=True).clip(1e-12)
    # Contexts may arrive unordered; wrap yaw around the first view before sorting.
    yaw = np.arctan2(directions[:, 0], directions[:, 2])
    yaw = np.arctan2(np.sin(yaw - yaw[0]), np.cos(yaw - yaw[0]))
    length = float(np.linalg.norm(np.diff(centers[np.argsort(yaw)], axis=0), axis=1).sum())
    if length <= 1e-8:
        print("[pose-scale] skipped: context trajectory has no measurable translation")
        return 1.0
    projectors = np.eye(3, dtype=np.float64)[None] - directions[:, :, None] * directions[:, None, :]
    system = projectors.sum(axis=0)
    if np.linalg.cond(system) > 1e8:
        print("[pose-scale] skipped: camera axes do not constrain an orbit center")
        return 1.0
    focus = np.linalg.lstsq(system, np.einsum("nij,nj->i", projectors, centers), rcond=None)[0]
    radius = float(np.linalg.norm(centers - focus[None], axis=1).mean())
    if not np.isfinite(radius) or radius <= 1e-8:
        print("[pose-scale] skipped: camera orbit has no measurable radius")
        return 1.0
    if radius / length > 4.0:
        scale = np.float32(3.0 / length)
        print(f"[pose-scale] R/L={radius / length:.6g} > 4; trajectory length {length:.6g} -> 3; translation scale={scale:.6g}")
    else:
        scale = np.float32(target_radius / radius)
        print(f"[pose-scale] orbit radius {radius:.6g} -> {target_radius:g}; translation scale={scale:.6g}")
    for frame in frames:
        frame["c2w"][:3, 3] *= scale
    return float(scale)


def pixel_intrinsic(normalized_intrinsic, height, width):
    """Convert normalized ``[fx,fy,cx,cy]`` into pixel intrinsic at ``height,width``."""
    fx, fy, cx, cy = np.asarray(normalized_intrinsic, dtype=np.float32)
    return np.array(
        [fx * width, fy * height, cx * width, cy * height],
        dtype=np.float32,
    )


def target_image_size(image_path, max_image_side, rotate_clockwise=False):
    """Return resized RGB size ``(H,W)`` with longest side bounded by config."""
    source = BytesIO(image_path) if isinstance(image_path, bytes) else image_path
    with Image.open(source) as image:
        width, height = image.size
    if rotate_clockwise:
        width, height = height, width
    scale = 1.0
    if max_image_side > 0 and max(height, width) > max_image_side:
        scale = max_image_side / float(max(height, width))
    target_h = max(2, int(round(height * scale)))
    target_w = max(2, int(round(width * scale)))
    target_h -= target_h % 2
    target_w -= target_w % 2
    return target_h, target_w


def load_resized_image(
    path,
    normalized_intrinsic,
    target_h,
    target_w,
    rotate_clockwise=False,
):
    """Load RGB as ``[3,H,W]`` float tensor and return its pixel intrinsic."""
    source = BytesIO(path) if isinstance(path, bytes) else path
    image = Image.open(source).convert("RGB")
    if rotate_clockwise:
        image = image.transpose(Image.Transpose.ROTATE_270)
    if image.size != (target_w, target_h):
        image = image.resize((target_w, target_h), Image.Resampling.LANCZOS)
    array = np.asarray(image, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    return tensor, pixel_intrinsic(normalized_intrinsic, target_h, target_w)


def adaptive_depth_size(depth_shape, image_h, image_w):
    """Keep native depth size unless it exceeds current RGB size.

    Depth is never enlarged. Its normalized intrinsic remains unchanged; callers
    rebuild the pixel intrinsic from the returned ``(Hd,Wd)``.
    """
    if len(depth_shape) != 2:
        raise RuntimeError(f"Depth must be HxW, got {tuple(depth_shape)}")
    depth_h, depth_w = map(int, depth_shape)
    image_h, image_w = int(image_h), int(image_w)
    if min(depth_h, depth_w, image_h, image_w) <= 0:
        raise RuntimeError(f"Invalid sizes: depth={depth_h}x{depth_w}, image={image_h}x{image_w}")
    scale = min(1.0, image_h / depth_h, image_w / depth_w)
    target_h = min(image_h, max(1, int(round(depth_h * scale))))
    target_w = min(image_w, max(1, int(round(depth_w * scale))))
    return target_h, target_w


def resize_depth(depth, size):
    """Resize metric depth with nearest sampling."""
    tensor = torch.from_numpy(np.ascontiguousarray(depth)).view(1, 1, *depth.shape)
    return (
        F.interpolate(tensor, size=size, mode="nearest")
        .view(*size)
        .numpy()
        .astype(np.float32, copy=False)
    )


def resize_confidence(confidence, size):
    """Resize confidence map with bilinear sampling."""
    tensor = torch.from_numpy(np.ascontiguousarray(confidence)).view(1, 1, *confidence.shape)
    return (
        F.interpolate(tensor, size=tuple(size), mode="bilinear", align_corners=False)
        .view(*size)
        .numpy()
        .astype(np.float32, copy=False)
    )


def depth_edge(depth, atol=None, rtol=None, kernel_size=3, mask=None):
    """Return pixels whose local linear-depth range exceeds a tolerance."""
    shape = depth.shape
    depth = depth.reshape(-1, 1, *shape[-2:])
    if mask is not None:
        mask = mask.reshape(-1, 1, *shape[-2:]).bool()
    if mask is None:
        local_max = F.max_pool2d(depth, kernel_size, 1, kernel_size // 2)
        local_min = -F.max_pool2d(-depth, kernel_size, 1, kernel_size // 2)
    else:
        local_max = F.max_pool2d(
            torch.where(mask, depth, -torch.inf), kernel_size, 1, kernel_size // 2
        )
        local_min = -F.max_pool2d(
            torch.where(mask, -depth, -torch.inf), kernel_size, 1, kernel_size // 2
        )
    diff = local_max - local_min
    edge = torch.zeros_like(depth, dtype=torch.bool)
    if atol is not None:
        edge |= diff > atol
    if rtol is not None:
        edge |= (diff / depth).nan_to_num_() > rtol
    return edge.reshape(*shape)


def depth_to_camera_points(depth, intrinsics):
    """Unproject axial depth to camera-space ``[...,H,W,3]`` points."""
    if intrinsics.shape[-1] != 4:
        raise ValueError(f"intrinsics must end in fx,fy,cx,cy, got {intrinsics.shape}")
    if tuple(intrinsics.shape[:-1]) != tuple(depth.shape[:-2]):
        raise ValueError(
            f"intrinsics batch {intrinsics.shape[:-1]} != depth batch {depth.shape[:-2]}"
        )
    height, width = depth.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype),
        torch.arange(width, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    fx, fy, cx, cy = intrinsics.to(device=depth.device, dtype=depth.dtype).unbind(-1)
    for _ in range(2):
        fx, fy, cx, cy = (value.unsqueeze(-1) for value in (fx, fy, cx, cy))
    z = depth
    return torch.stack(
        ((xx - cx) / fx.clamp_min(1e-8) * z, (yy - cy) / fy.clamp_min(1e-8) * z, z),
        dim=-1,
    )


def points_to_normals(points, mask=None):
    """Estimate point-map normals with centered horizontal/vertical tangents."""
    if points.shape[-1] != 3:
        raise ValueError(f"points must be [...,H,W,3], got {points.shape}")
    valid = torch.isfinite(points).all(dim=-1)
    if mask is not None:
        if tuple(mask.shape) != tuple(points.shape[:-1]):
            raise ValueError(f"mask shape {mask.shape} != points shape {points.shape[:-1]}")
        valid &= mask.bool()
    normals = torch.zeros_like(points)
    normal_valid = torch.zeros_like(valid)
    if points.shape[-3] < 3 or points.shape[-2] < 3:
        return normals, normal_valid
    tangent_x = points[..., 1:-1, 2:, :] - points[..., 1:-1, :-2, :]
    tangent_y = points[..., 2:, 1:-1, :] - points[..., :-2, 1:-1, :]
    interior = torch.cross(tangent_x, tangent_y, dim=-1)
    norm = torch.linalg.vector_norm(interior, dim=-1)
    interior_valid = (
        valid[..., 1:-1, 1:-1]
        & valid[..., 1:-1, 2:]
        & valid[..., 1:-1, :-2]
        & valid[..., 2:, 1:-1]
        & valid[..., :-2, 1:-1]
        & torch.isfinite(interior).all(dim=-1)
        & (norm > 1e-8)
    )
    interior = interior / norm.clamp_min(1e-8).unsqueeze(-1)
    normals[..., 1:-1, 1:-1, :] = torch.where(
        interior_valid.unsqueeze(-1), interior, torch.zeros_like(interior)
    )
    normal_valid[..., 1:-1, 1:-1] = interior_valid
    return normals, normal_valid


def normal_edge(normals, *, tol_deg=10.0, kernel_size=3, mask=None):
    """Mark normals that disagree with any valid local neighbour."""
    if normals.shape[-1] != 3:
        raise ValueError(f"normals must be [...,H,W,3], got {normals.shape}")
    if kernel_size < 3 or kernel_size % 2 != 1:
        raise ValueError("kernel_size must be an odd integer >= 3")
    valid = torch.isfinite(normals).all(dim=-1)
    if mask is not None:
        if tuple(mask.shape) != tuple(normals.shape[:-1]):
            raise ValueError(f"mask shape {mask.shape} != normals shape {normals.shape[:-1]}")
        valid &= mask.bool()
    cosine_threshold = float(np.cos(np.deg2rad(float(tol_deg))))
    edge = torch.zeros_like(valid)
    radius = kernel_size // 2
    height, width = normals.shape[-3:-1]
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dy < 0 or (dy == 0 and dx <= 0):
                continue
            center_y = slice(max(0, -dy), min(height, height - dy))
            center_x = slice(max(0, -dx), min(width, width - dx))
            other_y = slice(max(0, dy), min(height, height + dy))
            other_x = slice(max(0, dx), min(width, width + dx))
            center = normals[..., center_y, center_x, :]
            other = normals[..., other_y, other_x, :]
            pair_valid = valid[..., center_y, center_x] & valid[..., other_y, other_x]
            disagreement = ((center * other).sum(dim=-1).abs() < cosine_threshold) & pair_valid
            edge[..., center_y, center_x] |= disagreement
            edge[..., other_y, other_x] |= disagreement
    return edge & valid


def depth_normal_edge(
    points, depth=None, *, rtol=0.03, normal_tol_deg=10.0, kernel_size=3, mask=None
):
    """Return geometry breaks supported by both depth and normal changes."""
    if points.shape[-1] != 3:
        raise ValueError(f"points must be [...,H,W,3], got {points.shape}")
    if depth is None:
        depth = points[..., 2]
    if tuple(depth.shape) != tuple(points.shape[:-1]):
        raise ValueError(f"depth shape {depth.shape} != points shape {points.shape[:-1]}")
    valid = torch.isfinite(points).all(dim=-1) & torch.isfinite(depth) & (depth > 0)
    if mask is not None:
        valid &= mask.bool()
    depth_edges = depth_edge(depth.float(), rtol=rtol, kernel_size=kernel_size, mask=valid) & valid
    normals, normal_mask = points_to_normals(points.float(), valid)
    normal_edges = normal_edge(
        normals, tol_deg=normal_tol_deg, kernel_size=kernel_size, mask=normal_mask
    )
    return depth_edges & normal_edges


def filter_depth_confidence_with_rgb_edges(
    confidence,
    depths,
    intrinsics,
    images,
    *,
    depth_rtol,
    normal_tol_deg,
    kernel_size=3,
    canny_low=50,
    canny_high=150,
    canny_dilation_pixels=1,
):
    """Reject geometry breaks corroborated by a nearby RGB Canny edge."""
    depths = np.asarray(depths, dtype=np.float32)
    confidence = np.asarray(confidence, dtype=np.float32)
    intrinsics = np.asarray(intrinsics, dtype=np.float32)
    if depths.ndim != 3 or confidence.shape != depths.shape:
        raise ValueError(f"depth/confidence must match [V,H,W]: {depths.shape}, {confidence.shape}")
    if intrinsics.shape != (depths.shape[0], 4):
        raise ValueError(f"intrinsics must be [V,4], got {intrinsics.shape}")
    if kernel_size < 3 or kernel_size % 2 != 1:
        raise ValueError("kernel_size must be an odd integer >= 3")
    if not 0 <= canny_low < canny_high <= 255:
        raise ValueError("Canny thresholds must satisfy 0 <= low < high <= 255")
    if canny_dilation_pixels < 0:
        raise ValueError("canny_dilation_pixels must be non-negative")
    valid = np.isfinite(depths) & (depths > 0.0)
    depth_tensor = torch.from_numpy(np.ascontiguousarray(depths))
    geometry_edge = depth_normal_edge(
        depth_to_camera_points(depth_tensor, torch.from_numpy(np.ascontiguousarray(intrinsics))),
        depth_tensor,
        rtol=float(depth_rtol),
        normal_tol_deg=float(normal_tol_deg),
        kernel_size=int(kernel_size),
        mask=torch.from_numpy(valid),
    ).numpy()
    if torch.is_tensor(images):
        images = images.detach().cpu().numpy()
    images = np.asarray(images)
    if images.ndim != 4 or images.shape[0] != depths.shape[0]:
        raise ValueError(f"images must be [V,3,H,W] or [V,H,W,3], got {images.shape}")
    if images.shape[1] == 3:
        images = np.moveaxis(images, 1, -1)
    elif images.shape[-1] != 3:
        raise ValueError(f"images must have three RGB channels, got {images.shape}")
    depth_h, depth_w = depths.shape[-2:]
    canny_edges = np.zeros_like(valid)
    dilation_kernel = None
    if canny_dilation_pixels:
        diameter = 2 * int(canny_dilation_pixels) + 1
        dilation_kernel = np.ones((diameter, diameter), dtype=np.uint8)
    for view_index, image in enumerate(images):
        image = np.nan_to_num(image, nan=0.0, posinf=1.0, neginf=0.0)
        if np.issubdtype(image.dtype, np.floating):
            image = np.clip(image, 0.0, 1.0) * 255.0
        image_u8 = np.ascontiguousarray(np.clip(image, 0, 255).astype(np.uint8))
        if image_u8.shape[:2] != (depth_h, depth_w):
            image_u8 = cv2.resize(image_u8, (depth_w, depth_h), interpolation=cv2.INTER_AREA)
        edge = cv2.Canny(
            cv2.cvtColor(image_u8, cv2.COLOR_RGB2GRAY), int(canny_low), int(canny_high)
        )
        if dilation_kernel is not None:
            edge = cv2.dilate(edge, dilation_kernel, iterations=1)
        canny_edges[view_index] = edge > 0
    filtered = np.ascontiguousarray(confidence.copy(), dtype=np.float32)
    filtered[geometry_edge & canny_edges] = -1.0
    return filtered


def filter_pi3x_depth_confidence(
    confidence,
    depths,
    intrinsics=None,
    *,
    min_confidence,
    edge_rtol,
    edge_normal_tol_deg=5.0,
    inclusive=False,
):
    """Apply confidence and geometry-edge rejection using ``-1`` as sentinel."""
    confidence = np.asarray(confidence, dtype=np.float32)
    depths = np.asarray(depths, dtype=np.float32)
    valid_depth = np.isfinite(depths) & (depths > 0)
    depth_tensor = torch.from_numpy(depths)
    valid_tensor = torch.from_numpy(valid_depth)
    if edge_normal_tol_deg is None:
        edge = depth_edge(depth_tensor, rtol=float(edge_rtol), mask=valid_tensor)
    else:
        if intrinsics is None:
            raise ValueError("intrinsics are required for normal-assisted filtering")
        edge = depth_normal_edge(
            depth_to_camera_points(
                depth_tensor,
                torch.from_numpy(np.ascontiguousarray(intrinsics, dtype=np.float32)),
            ),
            depth_tensor,
            rtol=float(edge_rtol),
            normal_tol_deg=float(edge_normal_tol_deg),
            mask=valid_tensor,
        )
    confidence_valid = (
        confidence >= float(min_confidence) if inclusive else confidence > float(min_confidence)
    )
    keep = valid_depth & np.isfinite(confidence) & confidence_valid & ~edge.numpy()
    filtered = np.ascontiguousarray(confidence.copy(), dtype=np.float32)
    filtered[~keep] = -1.0
    return filtered


def build_dense_world_points(depths, intrinsics, c2ws, base_normalized_intrinsic):
    """Back-project depth maps and keep only points inside the base frustum.

    Returns:
        pcd:
            ``[V,Hd,Wd,3]`` float32 points in the base/world coordinate system.
        frustum_mask:
            ``[V,Hd,Wd,1]`` bool mask of valid depth and base-frustum membership.
    """
    all_points = []
    all_masks = []
    base_fx, base_fy, base_cx, base_cy = base_normalized_intrinsic
    for depth, intrinsic, c2w in zip(depths, intrinsics, c2ws):
        height, width = depth.shape
        fx, fy, cx, cy = intrinsic
        yy, xx = np.meshgrid(
            np.arange(height, dtype=np.float32),
            np.arange(width, dtype=np.float32),
            indexing="ij",
        )
        valid_depth = np.isfinite(depth) & (depth > 0)
        z = np.where(valid_depth, depth, 0).astype(np.float32)
        camera = np.stack(
            [
                (xx - cx) / max(float(fx), 1e-8) * z,
                (yy - cy) / max(float(fy), 1e-8) * z,
                z,
            ],
            axis=-1,
        )
        world = camera @ c2w[:3, :3].T + c2w[:3, 3]
        world_z = world[..., 2]
        z_safe = np.maximum(world_z, 1e-8)
        u_norm = base_fx * world[..., 0] / z_safe + base_cx
        v_norm = base_fy * world[..., 1] / z_safe + base_cy
        keep = (
            valid_depth
            & np.isfinite(world).all(axis=-1)
            & (world_z > 0)
            & (u_norm >= 0)
            & (u_norm < 1)
            & (v_norm >= 0)
            & (v_norm < 1)
        )
        world[~keep] = 0
        all_points.append(world.astype(np.float32))
        all_masks.append(keep[..., None])
    return np.stack(all_points), np.stack(all_masks)


def build_online_render_masks(geometric_frustum_mask, *, image_h, image_w):
    """Convert depth-grid base-frustum membership into RGB loss masks."""
    mask = torch.from_numpy(np.ascontiguousarray(geometric_frustum_mask[..., 0])).bool()
    if mask.ndim != 3:
        raise RuntimeError(
            "Expected geometric_frustum_mask [N,Hd,Wd,1], got "
            f"{tuple(geometric_frustum_mask.shape)}"
        )
    kernel = torch.ones((1, 1, 3, 3), dtype=torch.float32)
    kernel[..., 1, 1] = 0.0
    neighbor_count = F.conv2d(mask[:, None].float(), kernel, padding=1)[:, 0]
    strict_mask = mask & (neighbor_count >= 5.0)
    return F.interpolate(
        strict_mask[:, None].float(),
        size=(int(image_h), int(image_w)),
        mode="nearest",
    ).bool()


def analyze_depth_quantiles(temp_z, scale_ratio=15.0):
    """Choose the 0--15% near candidate covering most points in its span."""
    if torch.is_tensor(temp_z):
        z = temp_z.detach().cpu().numpy()
    else:
        z = np.asarray(temp_z)
    scale_ratio = float(scale_ratio)
    if scale_ratio <= 1.0:
        raise ValueError("scale_ratio must be > 1")
    positions = [float(np.quantile(z, p / 100.0)) for p in range(16)]
    counts = [int(np.sum((z >= near) & (z <= scale_ratio * near))) for near in positions]
    index = int(np.argmax(counts))
    return positions[index], f"{index}%", counts[index]


def compute_scene_scale(z, scene_scale_ratio):
    """Compute scene normalization from valid base-frustum point depths."""
    z = np.asarray(z, dtype=np.float64)
    z = z[np.isfinite(z) & (z > 0)]
    z1, zmax = float(z.min()), float(z.max())
    ratio = zmax / max(z1, 1e-12)
    if ratio < scene_scale_ratio:
        target, percentile, count = z1, "min", int(z.size)
    else:
        target, percentile, count = analyze_depth_quantiles(z, scene_scale_ratio)
    return 1.0 / max(float(target), 1e-12), {
        "z1": z1,
        "zmax": zmax,
        "ratio": ratio,
        "z_target": float(target),
        "percentile": percentile,
        "scene_scale_ratio": float(scene_scale_ratio),
        "points_in_scale_interval": int(count),
    }

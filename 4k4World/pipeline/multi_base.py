"""Merge three ordinary-frustum reconstructions in the middle camera's frame."""

import math

import torch
from gsplat.cuda._torch_impl import _eval_sh_bases_fast

from ..utils.data_utils import recursive_to_device


GAUSSIAN_FIELDS = ("_xyz", "_features_dc", "_features_rest", "_opacity", "_covariance_precomp")


def select_bases(yaws):
    """Return middle, left endpoint, right endpoint in horizontal view order."""
    if len(yaws) < 3:
        raise ValueError("Three-base reconstruction requires at least three input views")
    order = sorted(range(len(yaws)), key=lambda i: (yaws[i], i))
    return order[len(order) // 2], order[0], order[-1]


def inside_frustum(points, camera, intrinsic, width, height, near, far):
    """Test Gaussian centers against a finite camera frustum (not visibility)."""
    local = (points - camera[:3, 3]) @ camera[:3, :3]
    depth = local[:, 2]
    fx, fy, cx, cy = intrinsic
    col = fx * local[:, 0] / depth.clamp_min(1e-8) + cx
    row = fy * local[:, 1] / depth.clamp_min(1e-8) + cy
    return (torch.isfinite(local).all(-1) & (depth > 0) & (depth >= near) & (depth <= far)
            & (col >= 0) & (col < width) & (row >= 0) & (row < height))


def rotate_sh(features, rotation):
    """Rotate real SH coefficients so world-space view-dependent color is preserved.

    Solve a small basis change per SH band on deterministic sphere samples.
    Use the renderer's own basis convention; fit in float64, apply in float32.
    """
    count = features.shape[1]
    degree = math.isqrt(count) - 1
    if (degree + 1) ** 2 != count or degree > 3:
        raise ValueError("Expected complete SH bands up to degree three")
    i = torch.arange(64, device=features.device, dtype=torch.float64)
    z = 1 - 2 * (i + 0.5) / len(i)
    radius = (1 - z.square()).sqrt()
    phi = i * (math.pi * (3 - math.sqrt(5)))
    directions = torch.stack([radius * phi.cos(), radius * phi.sin(), z], -1)
    target = _eval_sh_bases_fast(count, directions)
    source = _eval_sh_bases_fast(count, directions @ rotation.double())
    result = features.clone()
    for band in range(1, degree + 1):
        start, end = band ** 2, (band + 1) ** 2
        change = torch.linalg.lstsq(target[:, start:end], source[:, start:end]).solution
        result[:, start:end] = change.to(features.dtype) @ features[:, start:end]
    return result


def transform_gaussians(model, camera, scale):
    """Apply a similarity transform to centers, covariances and SH, in place."""
    rotation = camera[:3, :3]
    model._xyz = (model._xyz * scale) @ rotation.T + camera[:3, 3]
    covariance = model._covariance6_to_matrix(model._covariance_precomp)
    covariance = (rotation @ covariance @ rotation.T) * scale.square()
    model._covariance_precomp = covariance[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]]
    features = rotate_sh(model.get_features, rotation)
    model._features_dc, model._features_rest = features[:, :1], features[:, 1:]


@torch.no_grad()
def reconstruct_three_bases(engine, dataset, index, reconstruct):
    """Infer middle/left/right, removing coverage owned by earlier frusta."""
    samplers = [engine.image_2k_sampler]
    if engine.output_resolution == "4k":
        samplers.append(engine.image_4k_sampler)
    engine._cnn_feature_map_cache = {}
    engine._cnn_feature_cache_hits = engine._cnn_feature_cache_misses = 0
    for sampler in samplers:
        sampler.feature_cache = {}
    try:
        with dataset.cache_scene_inputs():
            return _reconstruct_three_bases(engine, dataset, index, reconstruct)
    finally:
        engine._cnn_feature_map_cache = None
        for sampler in samplers:
            sampler.feature_cache = None


def _reconstruct_three_bases(engine, dataset, index, reconstruct):
    record = dataset.records[index]
    bases = select_bases(record.context_yaw_degrees)
    parts, frusta, runs = [], [], []
    middle_batch = None
    for priority, base in enumerate(bases):
        print(f"[three-base] {priority + 1}/3: base {base} ({record.frames[base]['original_filename']})", flush=True)
        batch = recursive_to_device(dataset.collate_fn([dataset.get_scene(index, base)]), "cuda")
        requested_iterations = engine.refinement_iterations
        engine.refinement_iterations = requested_iterations if priority == 0 else 0
        try:
            prediction = reconstruct(engine, batch)
        finally:
            engine.refinement_iterations = requested_iterations
        voxel_count = len(prediction.raw.feats)
        iterations = prediction.refinement_iterations
        del prediction
        if middle_batch is None:
            middle_batch = batch
        camera = middle_batch["x_c2w"][0, base].float()
        # Local base coordinates -> middle coordinates: s * R * point + t.
        scale = (middle_batch["x_world_scale"] / batch["x_world_scale"]).reshape(())
        # Check both frames and the dataset's complete normalization scale.
        aligned = batch["x_c2w"][0, :, :3, 3] * scale @ camera[:3, :3].T + camera[:3, 3]
        torch.testing.assert_close(aligned, middle_batch["x_c2w"][0, :, :3, 3], rtol=2e-4, atol=2e-4)
        aligned_rotations = camera[:3, :3] @ batch["x_c2w"][0, :, :3, :3]
        torch.testing.assert_close(aligned_rotations, middle_batch["x_c2w"][0, :, :3, :3], rtol=2e-4, atol=2e-4)
        model = engine.fg_model
        if priority:
            transform_gaussians(model, camera, scale)
        keep = torch.ones(len(model._xyz), device=model._xyz.device, dtype=torch.bool)
        for frustum in frusta:
            keep &= ~inside_frustum(model._xyz, **frustum)
        parts.append({field: getattr(model, field)[keep].cpu() for field in GAUSSIAN_FIELDS})
        k = model.K_plane
        frusta.append(dict(camera=camera.clone(), intrinsic=torch.stack([k[0, 0], k[1, 1], k[0, 2], k[1, 2]]),
                           width=engine.plane_w, height=engine.plane_h,
                           near=model.planes_depth.min() * scale, far=model.planes_depth.max() * scale))
        runs.append(dict(base_index=base, base_image=record.frames[base]["original_filename"],
                         voxels=voxel_count, gaussians=len(keep), kept=int(keep.sum()),
                         scale_to_middle=float(scale), iterations=iterations))
        print(f"[three-base] retained {runs[-1]['kept']}/{len(keep)} Gaussians", flush=True)
        del batch
    for field in GAUSSIAN_FIELDS:
        setattr(engine.fg_model, field, torch.cat([part[field] for part in parts]).to("cuda"))
    engine.fg_model._scaling = engine.fg_model._rotation = None
    return middle_batch, dict(three_base=True, base_runs=runs,
                              voxels=sum(run["voxels"] for run in runs),
                              gaussians=sum(run["kept"] for run in runs), iterations=runs[0]["iterations"],
                              frustum_filter="Gaussian center; finite voxel frustum; middle, left, right priority")

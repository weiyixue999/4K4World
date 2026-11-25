"""JIT loader and gsplat projection bridge for CUDA error attribution."""

from __future__ import annotations

import math
from pathlib import Path

import torch
from gsplat.cuda._wrapper import fully_fused_projection, isect_offset_encode, isect_tiles
from torch.utils.cpp_extension import load


_EXTENSION = None


def tile_side(channels):
    if channels == 3:
        return 16
    return 4 if channels == 112 else 8


def extension():
    """Compile one specialization for each feature-map tile size, once per process."""
    global _EXTENSION
    if _EXTENSION is not None:
        return _EXTENSION
    source = str(Path(__file__).with_name("stream.cu"))
    kernels = {
        side: load(
            name=f"_4k4world_attribution_v7_tile{side}",
            sources=[source],
            extra_cuda_cflags=["-O3", "-lineinfo", f"-DTILE_SIDE={side}"],
            extra_cflags=["-O3"],
            verbose=False,
        )
        for side in (4, 8, 16)
    }

    class Extension:
        @staticmethod
        def accumulate(metadata, error, mask, gaussian_count, alpha_threshold, output):
            channels = error.shape[0]
            if not 0 <= alpha_threshold < 1 / 255:
                raise ValueError("CUDA attribution requires 0 <= alpha_threshold < 1/255")
            chunk = 4 if channels == 3 else 8
            side = tile_side(channels)
            values, _ = kernels[side].fused(
                metadata["means2d"].contiguous(),
                metadata["conics"].contiguous(),
                metadata["opacities"].contiguous(),
                metadata["gaussian_ids"].contiguous(),
                metadata["isect_offsets"].contiguous(),
                metadata["flatten_ids"].contiguous(),
                error.float().contiguous(),
                mask.float().contiguous(),
                gaussian_count,
                alpha_threshold,
                chunk,
                output,
            )
            return values

    _EXTENSION = Extension()
    return _EXTENSION


def project(
    data,
    view_matrix,
    camera_matrix,
    height,
    width,
    channels,
    *,
    near_plane,
    far_plane,
    radius_clip,
):
    """Project, tile, and depth-sort the current Gaussian set for one feature map."""
    covariance = data["covariance"]
    if covariance is not None:
        covariance = covariance[..., [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]].contiguous()
    batch_ids, camera_ids, gaussian_ids, radii, means2d, depths, conics, _ = (
        fully_fused_projection(
            data["means"],
            covariance,
            data["quaternions"],
            data["scales"],
            view_matrix[None],
            camera_matrix[None],
            width,
            height,
            eps2d=0.3,
            packed=True,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            sparse_grad=False,
            calc_compensations=False,
            camera_model="pinhole",
            opacities=data["opacities"],
        )
    )
    side = tile_side(channels)
    tile_width, tile_height = math.ceil(width / side), math.ceil(height / side)
    _, intersections, flatten_ids = isect_tiles(
        means2d,
        radii,
        depths,
        side,
        tile_width,
        tile_height,
        segmented=False,
        packed=True,
        n_images=1,
        image_ids=batch_ids + camera_ids,
        gaussian_ids=gaussian_ids,
    )
    return {
        "means2d": means2d,
        "conics": conics,
        "opacities": data["opacities"][gaussian_ids],
        "gaussian_ids": gaussian_ids,
        "isect_offsets": isect_offset_encode(intersections, 1, tile_width, tile_height),
        "flatten_ids": flatten_ids,
    }

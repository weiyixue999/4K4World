"""Create a posed inference scene from an image folder."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation

from .frustumGS.thirdparty.camera_estimation import ESTIMATORS


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def optical_yaws(c2w):
    reference = Rotation.from_matrix(c2w[:, :3, :3]).mean().as_matrix()
    directions = c2w[:, :3, 2] @ reference
    return np.degrees(np.arctan2(directions[:, 0], directions[:, 2]))


def select_base(c2w, images, requested=None):
    if requested is not None:
        requested = Path(requested).name
        matches = [index for index, path in enumerate(images) if path.name == requested]
        if not matches:
            raise ValueError(f"Base image is not present in the input: {requested}")
        return matches[0]
    yaws = optical_yaws(c2w)
    return int(np.argmin(np.abs(yaws - np.median(yaws))))


def prepare_scene(
    images_dir, output, *, method="colmap", base=None, device="cuda", threads=4, work_dir=None
):
    images_dir, output = Path(images_dir).resolve(), Path(output).resolve()
    images = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) < 2:
        raise ValueError("Inference requires at least two overlapping views")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="4k4world_cameras_") as temporary:
            return _prepare(images, output, method, base, device, threads, Path(temporary))
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        raise FileExistsError(f"Work directory is not empty: {work_dir}")
    return _prepare(images, output, method, base, device, threads, work_dir)


def _prepare(images, output, method, base, device, threads, work_dir):
    inputs = work_dir / "input"
    inputs.mkdir()
    normalized = []
    for index, path in enumerate(images):
        target = inputs / f"{index:05d}_{path.stem}.png"
        with Image.open(path) as image:
            ImageOps.exif_transpose(image).convert("RGB").save(target)
        normalized.append(target)

    cameras = ESTIMATORS[method](normalized, work_dir, device=device, threads=threads)
    count = len(images)
    if cameras.intrinsics.shape != (count, 3, 3) or cameras.c2w.shape != (count, 4, 4):
        raise ValueError("Camera estimator returned an invalid shape")
    if not np.isfinite(cameras.intrinsics).all() or not np.isfinite(cameras.c2w).all():
        raise ValueError("Camera estimator returned non-finite values")
    if np.any(cameras.intrinsics[:, (0, 1), (0, 1)] <= 0):
        raise ValueError("Estimated focal lengths must be positive")

    base_index = select_base(cameras.c2w, images, base)
    context = output / "context"
    context.mkdir(parents=True)
    frames = {}
    opencv_to_opengl = np.diag([1, -1, -1, 1])
    for index, (image, intrinsic, pose, model, distortion) in enumerate(
        zip(
            cameras.images,
            cameras.intrinsics,
            cameras.c2w,
            cameras.camera_models,
            cameras.distortion,
        )
    ):
        name = normalized[index].name
        shutil.copy2(image, context / name)
        with Image.open(image) as source:
            width, height = source.size
        frames[f"context/{name}"] = {
            "width": width,
            "height": height,
            "intrinsics": {
                "fx": float(intrinsic[0, 0]),
                "fy": float(intrinsic[1, 1]),
                "cx": float(intrinsic[0, 2]),
                "cy": float(intrinsic[1, 2]),
            },
            "c2w": (pose @ opencv_to_opengl).tolist(),
            "camera_model": model,
            "distortion": distortion,
            "original_filename": images[index].name,
        }
    manifest = {
        "base_frame": f"context/{normalized[base_index].name}",
        "pose_estimator": method,
        "pose_convention": "opengl_c2w",
        "frames": frames,
    }
    (output / "scene.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {count} views; base={images[base_index].name}; output={output}")
    return manifest

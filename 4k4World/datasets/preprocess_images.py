"""Create a posed inference scene from an image folder."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from PIL import Image, ImageOps

from .frustumGS.thirdparty.camera_estimation import ESTIMATORS


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}


def prepare_scene(
    images_dir, output, *, method="colmap", device="cuda", threads=4, work_dir=None
):
    images_dir, output = Path(images_dir).resolve(), Path(output).resolve()
    images = sorted(
        path
        for path in images_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if len(images) < 2:
        raise ValueError(f"Inference expects at least two images, got {len(images)}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {output}")
    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="4k4world_cameras_") as temporary:
            return _prepare(images, output, method, device, threads, Path(temporary))
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        raise FileExistsError(f"Work directory is not empty: {work_dir}")
    return _prepare(images, output, method, device, threads, work_dir)


def _prepare(images, output, method, device, threads, work_dir):
    inputs = work_dir / "input"
    inputs.mkdir()
    normalized = []
    for index, path in enumerate(images):
        target = inputs / f"{index:05d}_{path.stem}.png"
        with Image.open(path) as image:
            ImageOps.exif_transpose(image).convert("RGB").save(target)
        normalized.append(target)

    count = len(images)
    start = time.perf_counter()
    print(f"[1/4] Pose estimation: start ({method}, {count} images)", flush=True)
    methods = ("colmap", "da3") if method == "colmap" else (method,)
    for estimator in methods:
        try:
            cameras = ESTIMATORS[estimator](normalized, work_dir, device=device, threads=threads)
            if (len(cameras.images) != count or cameras.intrinsics.shape != (count, 3, 3)
                    or cameras.c2w.shape != (count, 4, 4)):
                raise ValueError("Camera estimator did not return every input view")
            if not np.isfinite(cameras.intrinsics).all() or not np.isfinite(cameras.c2w).all():
                raise ValueError("Camera estimator returned non-finite values")
            if np.any(cameras.intrinsics[:, (0, 1), (0, 1)] <= 0):
                raise ValueError("Estimated focal lengths must be positive")
        except Exception as error:
            if estimator != "colmap":
                raise
            print(f"[pose] COLMAP failed: {error}; retrying all {count} views with DA3", flush=True)
        else:
            method = estimator
            break
    print(f"[1/4] Pose estimation: done ({method}, {time.perf_counter() - start:.2f}s)", flush=True)

    context = output / "context"
    context.mkdir(parents=True)
    frames = {}
    opencv_to_opengl = np.diag([1, -1, -1, 1])
    for index, (image, intrinsic, pose) in enumerate(
        zip(cameras.images, cameras.intrinsics, cameras.c2w)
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
            "original_filename": images[index].name,
        }
    manifest = {
        "pose_estimator": method,
        "pose_convention": "opengl_c2w",
        "frames": frames,
    }
    (output / "scene.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Prepared {count} posed views; output={output}")
    return manifest

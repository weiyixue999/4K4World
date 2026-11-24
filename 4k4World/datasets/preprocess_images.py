"""将普通图片文件夹整理为固定context推理格式，不进行3DGS推理。"""

import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation

from .frustumGS.thirdparty.camera_estimation import ESTIMATORS


def optical_yaws(c2w):
    """相对平均朝向的光轴yaw，避免直接使用世界坐标yaw的±180度断点。"""
    reference = Rotation.from_matrix(c2w[:, :3, :3]).mean().as_matrix()
    directions = c2w[:, :3, 2] @ reference
    return np.degrees(np.arctan2(directions[:, 0], directions[:, 2]))


def prepare_scene(
    images_dir, output, *, method="colmap", base=None, device="cuda", threads=4, work_dir=None
):
    images_dir, output = Path(images_dir).resolve(), Path(output).resolve()
    images = sorted(
        p
        for p in images_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff"}
    )
    if len(images) < 2:
        raise ValueError("至少需要两张有重叠、不同视角的图片")
    if base is not None and base not in {p.name for p in images}:
        raise ValueError(f"指定的base图片不在输入中：{base}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"输出目录非空，不覆盖已有场景：{output}")
    if work_dir is None:
        with tempfile.TemporaryDirectory(prefix="4k4world_cameras_") as temporary:
            return _prepare(images, output, method, base, device, threads, Path(temporary))
    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    if any(work_dir.iterdir()):
        raise FileExistsError(f"工作目录必须为空：{work_dir}")
    return _prepare(images, output, method, base, device, threads, work_dir)


def _prepare(images, output, method, base, device, threads, work_dir):
    # EXIF旋转先实物化，保证估计器与后续dataset看到完全相同的图片方向。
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
    if len(cameras.images) != count:
        raise ValueError("相机估计返回的图片数量与输入不一致")
    if cameras.intrinsics.shape != (count, 3, 3) or cameras.c2w.shape != (count, 4, 4):
        raise ValueError("相机估计结果数量/shape与输入图片不一致")
    if not np.isfinite(cameras.intrinsics).all() or not np.isfinite(cameras.c2w).all():
        raise ValueError("相机估计包含非有限值")
    if not np.allclose(cameras.c2w[:, 3], [0, 0, 0, 1], atol=1e-5):
        raise ValueError("相机位姿的齐次末行必须为[0,0,0,1]")
    if np.any(cameras.intrinsics[:, (0, 1), (0, 1)] <= 0):
        raise ValueError("估计出的焦距必须为正")
    rotations = cameras.c2w[:, :3, :3]
    if not np.allclose(
        rotations.transpose(0, 2, 1) @ rotations, np.eye(3), atol=1e-3
    ) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-3):
        raise ValueError("估计出的旋转矩阵不是有效SO(3)")
    yaws = optical_yaws(cameras.c2w)
    base_idx = next((i for i, p in enumerate(images) if p.name == base), None)
    if base_idx is None:
        base_idx = int(np.argmin(np.abs(yaws - np.median(yaws))))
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
            "camera_model": "PINHOLE",
            "distortion": {"k1": 0, "k2": 0, "p1": 0, "p2": 0, "parameters": []},
            "original_filename": images[index].name,
        }
    manifest = {
        "base_frame": f"context/{normalized[base_idx].name}",
        "pose_estimator": method,
        "pose_convention": "opengl_c2w",
        "base_selection": "manual" if base is not None else "median_optical_axis_yaw",
        "frames": frames,
    }
    (output / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Prepared {count} context views; base={images[base_idx].name}; output={output}", flush=True
    )
    return manifest

"""从未标定图片估计相机；统一返回图片原生尺寸下的K和OpenCV c2w。"""

from dataclasses import dataclass
from pathlib import Path
import importlib

import numpy as np
from PIL import Image


@dataclass
class EstimatedCameras:
    images: list[Path]
    intrinsics: np.ndarray  # [V,3,3]，对应images的实际像素尺寸
    c2w: np.ndarray  # [V,4,4]，OpenCV：右、下、前


def estimate_colmap(images, work_dir, *, device="cuda", threads=4):
    """完整SfM后去畸变；不把仅注册成功的子集偷偷当成完整输入。"""
    import pycolmap

    work_dir = Path(work_dir)
    database = work_dir / "database.db"
    sparse = work_dir / "sparse"
    sparse.mkdir()
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = 1600
    extraction.num_threads = threads
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = threads
    backend = (
        pycolmap.Device.cuda
        if device.startswith("cuda") and pycolmap.has_cuda
        else pycolmap.Device.cpu
    )
    pycolmap.extract_features(
        database_path=database,
        image_path=images[0].parent,
        image_names=[p.name for p in images],
        extraction_options=extraction,
        device=backend,
    )
    pycolmap.match_exhaustive(database, matching_options=matching, device=backend)
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = threads
    options.min_model_size = 2
    reconstructions = pycolmap.incremental_mapping(
        database, images[0].parent, sparse, options=options
    )
    if not reconstructions:
        raise RuntimeError("COLMAP没有重建出相机；请增加图片重叠/视差，或改用da3、pi3x")
    reconstruction = max(reconstructions.values(), key=lambda r: r.num_reg_images())
    registered = {image.name for image in reconstruction.images.values()}
    missing = [p.name for p in images if p.name not in registered]
    if missing:
        raise RuntimeError(f"COLMAP未注册全部输入图片：{missing}；不会静默丢帧")
    best = work_dir / "best_model"
    best.mkdir()
    reconstruction.write(best)
    undistorted = work_dir / "undistorted"
    pycolmap.undistort_images(
        output_path=undistorted,
        input_path=best,
        image_path=images[0].parent,
        num_threads=threads,
    )
    calibrated = pycolmap.Reconstruction(undistorted / "sparse")
    by_name = {image.name: image for image in calibrated.images.values()}
    intrinsics, poses = [], []
    for path in images:
        image = by_name[path.name]
        camera = calibrated.cameras[image.camera_id]
        intrinsics.append(camera.calibration_matrix())
        w2c = np.eye(4)
        w2c[:3] = image.cam_from_world().matrix()
        poses.append(np.linalg.inv(w2c))
    return EstimatedCameras(
        [undistorted / "images" / p.name for p in images],
        np.stack(intrinsics),
        np.stack(poses),
    )


def _neural_inputs(images, long_side=518):
    """统一工作画布，并保留逐图片的裁剪/缩放逆变换。原图不被替换。"""
    with Image.open(images[0]) as first:
        width, height = first.size
    scale = long_side / max(width, height)
    work_w = max(14, int(width * scale) // 14 * 14)
    work_h = max(14, int(height * scale) // 14 * 14)
    ratio = work_w / work_h
    arrays, transforms = [], []
    for path in images:
        with Image.open(path) as source:
            source = source.convert("RGB")
            width, height = source.size
            if width / height > ratio:
                crop_w, crop_h = max(1, round(height * ratio)), height
            else:
                crop_w, crop_h = width, max(1, round(width / ratio))
            left, top = (width - crop_w) // 2, (height - crop_h) // 2
            crop = source.crop((left, top, left + crop_w, top + crop_h))
            arrays.append(np.array(crop.resize((work_w, work_h), Image.Resampling.LANCZOS)))
            # 模型像素 = transform @ 原图像素。
            sx, sy = work_w / crop_w, work_h / crop_h
            transforms.append([[sx, 0, -left * sx], [0, sy, -top * sy], [0, 0, 1]])
    return np.stack(arrays), np.asarray(transforms, dtype=np.float64)


def estimate_pi3x(images, work_dir, *, device="cuda", threads=4):
    """整组图片一次送入unposed PI3X；不使用分块或输入pose先验。"""
    import torch

    del work_dir
    torch.set_num_threads(threads)
    provider_module = importlib.import_module(__package__ + ".pi3x_depth_provider")
    provider = provider_module.Pi3XDepthProvider(
        device=device, num_views=len(images), require_gt_pose=False
    )
    model = provider._load_model()
    from pi3.utils.geometry import recover_intrinsic_from_rays_d

    arrays, transforms = _neural_inputs(images)
    inputs = torch.from_numpy(arrays).permute(0, 3, 1, 2).float().div_(255).to(device)
    amp_dtype = (
        torch.bfloat16
        if device.startswith("cuda") and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    with (
        torch.inference_mode(),
        torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=device.startswith("cuda")),
    ):
        prediction = model(inputs[None])
        intrinsics = recover_intrinsic_from_rays_d(prediction["rays"][0].float())
    native_k = np.linalg.inv(transforms) @ intrinsics.cpu().numpy()
    return EstimatedCameras(images, native_k, prediction["camera_poses"][0].float().cpu().numpy())


def estimate_da3(images, work_dir, *, device="cuda", threads=4):
    """不提供pose/K先验，由DA3共同估计；输出w2c需显式求逆。"""
    import torch

    del work_dir
    torch.set_num_threads(threads)
    provider_module = importlib.import_module(__package__ + ".da3_depth_provider")
    provider = provider_module.DA3DepthProvider(device=device, num_views=len(images))
    arrays, transforms = _neural_inputs(images)
    with torch.inference_mode():
        prediction = provider._load_model().inference(
            list(arrays), process_res=518, process_res_method="upper_bound_resize"
        )
    intrinsics = np.asarray(prediction.intrinsics, dtype=np.float64)
    # DA3返回的K对应其处理画布，先还原到传入的518级画布。
    processed_h, processed_w = prediction.depth.shape[-2:]
    scale = np.diag([arrays.shape[2] / processed_w, arrays.shape[1] / processed_h, 1])
    native_k = np.linalg.inv(transforms) @ scale @ intrinsics
    w2c = np.asarray(prediction.extrinsics, dtype=np.float64)
    if w2c.shape[-2:] == (3, 4):
        w2c = np.concatenate([w2c, np.broadcast_to([[[0, 0, 0, 1]]], (len(images), 1, 4))], axis=1)
    return EstimatedCameras(images, native_k, np.linalg.inv(w2c))


ESTIMATORS = {"colmap": estimate_colmap, "da3": estimate_da3, "pi3x": estimate_pi3x}

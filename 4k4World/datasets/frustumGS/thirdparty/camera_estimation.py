"""Camera estimation adapters used by image-folder inference."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class EstimatedCameras:
    images: tuple[Path, ...]
    intrinsics: np.ndarray
    c2w: np.ndarray
    camera_models: tuple[str, ...]
    distortion: tuple[dict, ...]


def _colmap_distortion(camera):
    params = np.asarray(camera.params, dtype=np.float64)
    model = camera.model.name
    values = {"k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "parameters": []}
    if model == "SIMPLE_RADIAL":
        values["k1"] = float(params[3])
        values["parameters"] = [float(params[3])]
    elif model == "RADIAL":
        values["k1"], values["k2"] = map(float, params[3:5])
        values["parameters"] = list(map(float, params[3:5]))
    elif model == "OPENCV":
        values["k1"], values["k2"], values["p1"], values["p2"] = map(float, params[4:8])
        values["parameters"] = list(map(float, params[4:8]))
    return values


def estimate_colmap(images, work_dir, *, device="cuda", threads=4):
    """Estimate one shared camera and all poses without modifying input images."""
    import pycolmap

    image_sizes = []
    for path in images:
        with Image.open(path) as image:
            image_sizes.append(image.size)
    if len(set(image_sizes)) != 1:
        raise ValueError("COLMAP shared-intrinsic mode requires equal image dimensions")

    work_dir = Path(work_dir)
    database = work_dir / "database.db"
    sparse = work_dir / "sparse"
    sparse.mkdir()
    backend = (
        pycolmap.Device.cuda
        if device.startswith("cuda") and pycolmap.has_cuda
        else pycolmap.Device.cpu
    )

    extraction = pycolmap.FeatureExtractionOptions()
    extraction.max_image_size = 960
    extraction.num_threads = threads
    extraction.sift.max_num_features = 12000
    extraction.sift.peak_threshold = 0.0033
    pycolmap.extract_features(
        database_path=database,
        image_path=images[0].parent,
        image_names=[path.name for path in images],
        camera_mode=pycolmap.CameraMode.SINGLE,
        extraction_options=extraction,
        device=backend,
    )

    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = threads
    matching.guided_matching = True
    verification = pycolmap.TwoViewGeometryOptions()
    verification.ransac.max_error = 1.5
    verification.ransac.random_seed = 0
    pycolmap.match_exhaustive(
        database,
        matching_options=matching,
        verification_options=verification,
        device=backend,
    )

    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = threads
    options.random_seed = 0
    options.min_model_size = 2
    options.mapper.ba_local_num_images = len(images)
    options.mapper.filter_max_reproj_error = 1.5
    options.mapper.abs_pose_max_error = 3.0
    options.mapper.init_max_error = 2.0
    options.triangulation.ignore_two_view_tracks = False
    reconstructions = pycolmap.incremental_mapping(
        database, images[0].parent, sparse, options=options
    )
    if not reconstructions:
        raise RuntimeError("COLMAP could not reconstruct the input views")
    reconstruction = max(reconstructions.values(), key=lambda item: item.num_reg_images())
    by_name = {image.name: image for image in reconstruction.images.values()}
    missing = [path.name for path in images if path.name not in by_name]
    if missing:
        raise RuntimeError(f"COLMAP did not register every input view: {missing}")

    final_ba = pycolmap.BundleAdjustmentOptions()
    final_ba.refine_focal_length = False
    final_ba.refine_principal_point = False
    final_ba.refine_extra_params = False
    final_ba.ceres.solver_options.max_num_iterations = 150
    final_ba.ceres.solver_options.num_threads = threads
    final_ba.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1
    pycolmap.bundle_adjustment(reconstruction, final_ba)

    intrinsics, poses, models, distortions = [], [], [], []
    for path in images:
        image = by_name[path.name]
        camera = reconstruction.cameras[image.camera_id]
        intrinsics.append(camera.calibration_matrix())
        w2c = np.eye(4, dtype=np.float64)
        w2c[:3] = image.cam_from_world().matrix()
        poses.append(np.linalg.inv(w2c))
        models.append(camera.model.name)
        distortions.append(_colmap_distortion(camera))
    return EstimatedCameras(
        tuple(images),
        np.stack(intrinsics),
        np.stack(poses),
        tuple(models),
        tuple(distortions),
    )


def _neural_inputs(images, long_side=518):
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
            sx, sy = work_w / crop_w, work_h / crop_h
            transforms.append([[sx, 0, -left * sx], [0, sy, -top * sy], [0, 0, 1]])
    return np.stack(arrays), np.asarray(transforms, dtype=np.float64)


def _pinhole_metadata(count):
    return ("PINHOLE",) * count, tuple(
        {"k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0, "parameters": []}
        for _ in range(count)
    )


def estimate_pi3x(images, work_dir, *, device="cuda", threads=4):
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
    models, distortion = _pinhole_metadata(len(images))
    return EstimatedCameras(
        tuple(images),
        np.linalg.inv(transforms) @ intrinsics.cpu().numpy(),
        prediction["camera_poses"][0].float().cpu().numpy(),
        models,
        distortion,
    )


def estimate_da3(images, work_dir, *, device="cuda", threads=4):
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
    processed_h, processed_w = prediction.depth.shape[-2:]
    scale = np.diag([arrays.shape[2] / processed_w, arrays.shape[1] / processed_h, 1])
    w2c = np.asarray(prediction.extrinsics, dtype=np.float64)
    if w2c.shape[-2:] == (3, 4):
        bottom = np.broadcast_to([[[0, 0, 0, 1]]], (len(images), 1, 4))
        w2c = np.concatenate([w2c, bottom], axis=1)
    models, distortion = _pinhole_metadata(len(images))
    return EstimatedCameras(
        tuple(images),
        np.linalg.inv(transforms) @ scale @ intrinsics,
        np.linalg.inv(w2c),
        models,
        distortion,
    )


ESTIMATORS = {"colmap": estimate_colmap, "da3": estimate_da3, "pi3x": estimate_pi3x}

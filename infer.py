"""Run 4K4World inference from raw images or a prepared scene."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import tempfile
import time

import imageio.v2 as imageio
import torch
from torchvision.utils import save_image

from runtime import ROOT, build_engine, configure_threads, load_config


Frustum4KInferenceDataset = import_module(
    "4k4World.datasets.frustumGS.frustum_dataset_infer"
).Frustum4KInferenceDataset
recursive_to_device = import_module("4k4World.utils.data_utils").recursive_to_device


def dataset_args(config, depth_model):
    args = dict(config["dataset"]["args"])
    args["unimatch_depth_args"] = dict(args.get("unimatch_depth_args", {}))
    args["unimatch_depth_args"]["return_multiview_feature"] = depth_model == "unimatch"
    return args


def write_video(path, poses, intrinsic, engine, height, width, fps):
    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1) as writer:
        for pose in poses:
            render = engine._render_view(pose, intrinsic, height, width)
            frame = render.image.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
            writer.append_data(frame)


def render_camera(batch, record, view, resolution, image_mode):
    """Keep the original camera aspect ratio when reconstruction RGB is stretched."""
    if image_mode == "crop":
        height, width = batch[f"x_{resolution}_ref_image"].shape[-2:]
        return batch[f"x_{resolution}_image_intrinsic"][0, view], height, width
    frame = record.frames[view]
    long_side = max(batch[f"x_{resolution}_ref_image"].shape[-2:])
    scale = long_side / max(frame["width"], frame["height"])
    width = max(2, round(frame["width"] * scale / 2) * 2)
    height = max(2, round(frame["height"] * scale / 2) * 2)
    intrinsic = batch["x_image_intrinsic"].new_tensor(frame["normalized_intrinsic"])
    intrinsic *= intrinsic.new_tensor([width, height, width, height])
    return intrinsic, height, width


@torch.no_grad()
def reconstruct(engine, batch):
    prediction = engine._forward_refinement(batch)
    features, coords = engine._prediction_scene(prediction, 0)
    engine.fg_model.load_planes2gs(features, coords, sh_degree=3, scales_are_ndc=True)
    return prediction


def run(args, scene_path):
    config = load_config(args.config)
    if args.iterations is not None:
        config["pipeline"]["refinement_iterations"] = args.iterations
    config["pipeline"]["use_multiview_feature"] = args.depth_model == "unimatch"
    geometry = dataset_args(config, args.depth_model)
    geometry["image_mode"] = args.image_mode
    dataset = Frustum4KInferenceDataset(
        scene_path,
        depth_model=args.depth_model,
        base=args.base,
        **geometry,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    engine = build_engine(config)
    records = []
    for index, record in enumerate(dataset.records):
        start = time.perf_counter()
        print(f"[scene] {record.scene_id}", flush=True)
        if args.input_mode == "posed":
            print(f"[1/4] Pose estimation: skipped (provided poses, {record.pose_estimator})", flush=True)
        batch = recursive_to_device(dataset.collate_fn([dataset[index]]), "cuda")
        prediction = reconstruct(engine, batch)
        output = args.output / record.scene_id
        output.mkdir(exist_ok=True)
        engine.fg_model.save_ply(str(output / "gaussians.ply"))
        print(f"[output] Rendering source images{' and videos' if not args.skip_video else ''}: {output}", flush=True)

        poses = batch["x_c2w"][0].float()
        base = int(batch["x_ref_view_idx"].reshape(-1)[0])
        resolution = engine.output_resolution
        intrinsic, height, width = render_camera(
            batch, record, base, resolution, args.image_mode
        )
        for view, pose in enumerate(poses):
            view_intrinsic, view_h, view_w = render_camera(
                batch, record, view, resolution, args.image_mode
            )
            image = engine._render_view(pose, view_intrinsic, view_h, view_w).image
            save_image(image, output / f"source_{view:02d}.png")

        if not args.skip_video:
            interpolate_poses = import_module("4k4World.utils.video_utils").interpolate_poses
            order = sorted(range(len(poses)), key=lambda view: record.context_yaw_degrees[view])
            write_video(
                output / "interpolation.mp4",
                interpolate_poses(poses[order], args.frames),
                intrinsic,
                engine,
                height,
                width,
                args.fps,
            )
            spiral, _ = engine.camera_utils.spiral_cameras(poses, base, frame_count=args.frames)
            write_video(
                output / "spiral.mp4",
                spiral,
                intrinsic,
                engine,
                height,
                width,
                args.fps,
            )

        torch.cuda.synchronize()
        row = {
            "scene": record.scene_id,
            "base_image": record.frames[record.base_index]["original_filename"],
            "voxels": len(prediction.raw.feats),
            "iterations": prediction.refinement_iterations,
            "image_hw": [height, width],
            "pose_model": record.pose_estimator,
            "depth_model": args.depth_model,
            "image_mode": args.image_mode,
            "pose_translation_scale": float(batch["x_pose_scale"].reshape(-1)[0]),
            "seconds": time.perf_counter() - start,
        }
        attributer = engine.error_attributer
        if prediction.refinement_iterations and hasattr(attributer, "last_scene_backend"):
            row["error_attribution_backend"] = attributer.last_scene_backend
            row["error_attribution_cnn_batch"] = attributer.last_scene_cnn_batch
        records.append(row)
        print(json.dumps(row), flush=True)
        del prediction, batch
        torch.cuda.empty_cache()
    (args.output / "inference.json").write_text(json.dumps(records, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/4k.json")
    parser.add_argument("--input-mode", choices=["unposed", "posed"], default="unposed")
    parser.add_argument(
        "--image-mode", choices=["crop", "resize"], default="resize",
        help="crop: center-crop to 1.875:1; resize: stretch for reconstruction, render at the original aspect ratio",
    )
    parser.add_argument("--pose-model", choices=["colmap", "da3", "pi3x"], default="colmap")
    parser.add_argument("--depth-model", choices=["unimatch", "pi3x", "da3"], default="unimatch")
    parser.add_argument(
        "--iterations", type=int, choices=range(4), default=None,
        help="Error-refinement iterations; defaults to the config (4K: 2, 2K: 0)",
    )
    parser.add_argument("--base", help="Optional base-image path; default is the median-yaw view")
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()
    configure_threads(args.threads)
    args.input = args.input.expanduser().resolve()

    if args.input_mode == "posed":
        run(args, args.input)
        return
    prepare_scene = import_module("4k4World.datasets.preprocess_images").prepare_scene
    with tempfile.TemporaryDirectory(prefix="4k4world_scene_") as temporary:
        scene = Path(temporary) / args.input.name
        prepare_scene(
            args.input,
            scene,
            method=args.pose_model,
            threads=args.threads,
        )
        run(args, scene)


if __name__ == "__main__":
    main()

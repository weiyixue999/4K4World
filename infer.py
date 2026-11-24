"""Reconstruct a posed scene with ReSplat, PI3X or DA3 online depth."""

from __future__ import annotations

import argparse
from importlib import import_module
import json
from pathlib import Path
import time

from runtime import ROOT, load_config, build_engine, configure_threads
import torch
import imageio.v2 as imageio
from torchvision.utils import save_image

Frustum4KInferenceDataset = import_module(
    "4k4World.datasets.frustumGS.frustum_dataset_infer"
).Frustum4KInferenceDataset
recursive_to_device = import_module("4k4World.utils.data_utils").recursive_to_device


def dataset_args(config, depth_model):
    args = dict(config["dataset"]["args"])
    args["dataset_preprocess_args"] = {"dl3dv_selected_4k": {"depth_source": depth_model}}
    args["resplat_depth_args"] = dict(args.get("resplat_depth_args", {}))
    args["resplat_depth_args"]["return_multiview_feature"] = depth_model == "resplat"
    return args


def write_video(path, poses, intrinsic, engine, height, width, fps):
    """Stream frames directly to ffmpeg, keeping GPU memory bounded."""
    with imageio.get_writer(path, fps=fps, codec="libx264", macro_block_size=1) as writer:
        for pose in poses:
            render = engine._render_view(pose, intrinsic, height, width)
            array = render.image.mul(255).round().byte().permute(1, 2, 0).cpu().numpy()
            writer.append_data(array)


@torch.no_grad()
def reconstruct(engine, batch):
    prediction = engine._forward_refinement(batch)
    features, coords = engine._prediction_scene(prediction, 0)
    engine.fg_model.load_planes2gs(features, coords, sh_degree=3, scales_are_ndc=True)
    return prediction


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/4k.json")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="A compact scene, manifest, or directory of scenes",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth-model", choices=["resplat", "pi3x", "da3"], default="resplat")
    parser.add_argument(
        "--iterations", type=int, default=None, help="Override the config refinement count"
    )
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--skip-video", action="store_true")
    args = parser.parse_args()
    configure_threads()
    config = load_config(args.config)
    if args.iterations is not None:
        config["pipeline"]["refinement_iterations"] = args.iterations
    config["pipeline"]["use_multiview_feature"] = args.depth_model == "resplat"
    dataset = Frustum4KInferenceDataset(
        args.input, preprocess_args=dataset_args(config, args.depth_model)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    engine = build_engine(config)
    records = []
    for index, record in enumerate(dataset.evaluation_records):
        start = time.perf_counter()
        batch = recursive_to_device(dataset.collate_fn([dataset[index]]), "cuda")
        with torch.no_grad():
            prediction = reconstruct(engine, batch)
            output = args.output / record.scene_id
            output.mkdir(exist_ok=True)
            engine.fg_model.save_ply(str(output / "gaussians.ply"))
            poses = batch["x_c2w"][0].float()
            base = int(batch["x_ref_view_idx"].reshape(-1)[0])
            to_base = torch.linalg.inv(poses[base])
            poses = to_base[None] @ poses
            intrinsic = batch["x_4k_image_intrinsic"][0, base]
            height, width = batch["x_4k_ref_image"].shape[-2:]
            for view, pose in enumerate(poses):
                image = engine._render_view(
                    pose, batch["x_4k_image_intrinsic"][0, view], height, width
                ).image
                save_image(image, output / f"source_{view:02d}.png")
            if not args.skip_video:
                interpolate_poses = import_module("4k4World.utils.video_utils").interpolate_poses

                yaw = record.context_yaw_degrees
                ordered = poses[sorted(range(len(poses)), key=lambda j: yaw[j])]
                write_video(
                    output / "interpolation.mp4",
                    interpolate_poses(ordered, args.frames),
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
                "voxels": len(prediction.raw.feats),
                "iterations": prediction.refinement_iterations,
                "image_hw": [height, width],
                "depth_model": args.depth_model,
                "seconds": time.perf_counter() - start,
            }
            records.append(row)
            print(json.dumps(row), flush=True)
            del prediction, batch
            torch.cuda.empty_cache()
    (args.output / "inference.json").write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()

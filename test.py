"""Fixed-view evaluation using the supplied final target masks."""

import argparse
import json
import math
from pathlib import Path

from runtime import ROOT, build_engine, configure_threads, load_config
from infer import dataset_args, reconstruct
import torch
from torchvision.utils import save_image
from trellis2.datasets.frustumGS.frustum_depth2voxel_dataset_test import (
    FrustumDepth2Voxel4KTestDataset,
)
from trellis2.utils.data_utils import recursive_to_device
from trellis2.utils.loss_utils import lpips, ssim


def aggregate(rows):
    count = sum(r["mask_pixels"] for r in rows)
    if count == 0:
        return None
    weights = [r["mask_pixels"] / count for r in rows]
    mse = sum(w * r["mse"] for w, r in zip(weights, rows))
    return {
        "frames": len(rows),
        "mask_pixels": count,
        "psnr": -10 * math.log10(max(mse, 1e-12)),
        **{k: sum(w * r[k] for w, r in zip(weights, rows)) for k in ("ssim", "lpips")},
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs/4k.json")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--depth-model", choices=["resplat", "pi3x", "da3"], default="resplat")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--save-images", action="store_true")
    args = parser.parse_args()
    configure_threads()
    config = load_config(args.config)
    config["trainer"]["args"]["refinement_iterations"] = args.iterations
    config["trainer"]["args"]["use_multiview_feature"] = args.depth_model == "resplat"
    dataset = FrustumDepth2Voxel4KTestDataset(
        args.input, preprocess_args=dataset_args(config, args.depth_model)
    )
    args.output.mkdir(parents=True, exist_ok=True)
    engine = build_engine(config, dataset, args.output)
    scenes = {}
    for index, record in enumerate(dataset.evaluation_records):
        batch = recursive_to_device(dataset.collate_fn([dataset[index]]), "cuda")
        prediction = reconstruct(engine, batch)
        poses = batch["x_c2w"][0]
        base = int(batch["x_ref_view_idx"].reshape(-1)[0])
        to_base = torch.linalg.inv(poses[base])
        rows = []
        for j, name in enumerate(record.target_frame_names):
            gt = batch["x_4k_target_ref_image"][0, j]
            gt = gt.float() / 255 if not gt.is_floating_point() else gt.float()
            mask = batch["x_target_evaluation_mask"][0, j].bool()
            pixels = int(mask.sum())
            if not pixels:
                continue
            height, width = gt.shape[-2:]
            pred = engine._render_view(
                to_base @ batch["x_target_c2w"][0, j],
                batch["x_4k_target_image_intrinsic"][0, j],
                height,
                width,
            ).image
            mse = float(((pred - gt).square() * mask).sum() / (3 * pixels))
            p, g = (pred * mask)[None], (gt * mask)[None]
            rows.append(
                {
                    "frame": name,
                    "mask_pixels": pixels,
                    "mse": mse,
                    "psnr": -10 * math.log10(max(mse, 1e-12)),
                    "ssim": float(ssim(p, g)),
                    "lpips": float(lpips(p, g)),
                }
            )
            if args.save_images:
                folder = args.output / "images" / record.scene_id
                folder.mkdir(parents=True, exist_ok=True)
                save_image(pred, folder / name)
                save_image(pred * mask, folder / f"{Path(name).stem}_masked.png")
        scenes[record.scene_id] = {"target": aggregate(rows), "frames": rows}
        print(record.scene_id, scenes[record.scene_id]["target"], flush=True)
        (args.output / "per_scene.json").write_text(json.dumps(scenes, indent=2) + "\n")
        del prediction, batch
        torch.cuda.empty_cache()
    valid = [s["target"] for s in scenes.values() if s["target"] is not None]
    summary = {
        "valid_miniscenes": len(valid),
        "target_frames": sum(s["frames"] for s in valid),
        "aggregation": "Pixel-weighted MSE within each miniscene; equal mean across miniscenes",
        "color_correction": False,
        "image_hw": [2048, 3840],
        **{k: sum(s[k] for s in valid) / len(valid) for k in ("psnr", "ssim", "lpips")},
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

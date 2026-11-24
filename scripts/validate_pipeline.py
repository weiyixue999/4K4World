"""Validate release/reference equivalence on one identical, cached real batch.

Run prepare, reference, release and compare in separate processes so Python
module caches and CUDA allocation history cannot mix the two implementations.
"""

import argparse
import json
import os
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["prepare", "reference", "release", "compare", "train"])
    p.add_argument("--scene", type=Path)
    p.add_argument("--reference-root", type=Path)
    p.add_argument("--tag", default=None)
    p.add_argument("--training-steps", type=int, default=1)
    p.add_argument("--directory", type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    if args.mode == "reference":
        sys.path.insert(0, str(args.reference_root))
    else:
        sys.path.insert(0, str(root))
    import torch
    import torch.distributed as dist

    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")

    torch.set_num_threads(4)
    import cv2

    cv2.setNumThreads(4)
    args.directory.mkdir(parents=True, exist_ok=True)
    if args.mode == "prepare":
        from runtime import load_config
        from infer import dataset_args
        from trellis2.datasets.frustumGS.frustum_dataset_infer import (
            Frustum4KInferenceDataset,
        )

        config = load_config(root / "configs/4k.json")
        ds = Frustum4KInferenceDataset(args.scene, preprocess_args=dataset_args(config, "resplat"))
        batch = ds.collate_fn([ds[0]])
        torch.save(batch, args.directory / "batch.pt")
        print("Cached real batch", flush=True)
        return
    if args.mode == "compare":
        a = torch.load(args.directory / "reference.pt", weights_only=True)
        b = torch.load(args.directory / "release.pt", weights_only=True)
        report = {}
        for key in a:
            if key == "coords":
                report["coordinates_exact"] = torch.equal(a[key], b[key])
                assert report["coordinates_exact"]
                continue
            delta = (a[key].float() - b[key].float()).abs()
            report[key] = {
                "max_abs_difference": float(delta.max()),
                "mean_abs_difference": float(delta.mean()),
                "shape": list(a[key].shape),
            }
            if key == "image":
                agreement = float(-10 * torch.log10(delta.square().mean().clamp_min(1e-12)))
                report[key]["agreement_psnr_db"] = agreement
                assert agreement > 60, (
                    "Rendered outputs differ beyond sparse-kernel numerical variation"
                )
            elif key == "raw":
                assert float(delta.mean()) < 0.001
        report["passed"] = True
        (args.directory / "equivalence.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        return
    config = json.loads((root / "configs/4k.json").read_text())
    from trellis2 import models, trainers
    from trellis2.utils.data_utils import recursive_to_device

    GaussianErrorRefinerTrainer4K = trainers.GaussianErrorRefinerTrainer4K
    loaded = {}
    for key, entry in config["models"].items():
        kw = dict(entry["args"])
        if "local_checkpoint" in kw:
            kw["local_checkpoint"] = str(root / kw["local_checkpoint"])
        name = entry["name"]
        if args.mode == "reference" and key in {"encoder", "decoder"}:
            # Discover the research checkout's public architecture name without
            # keeping its legacy namespace in the release runtime registry.
            name = next(n for n in models.__all__ if n.startswith("FrustumGaussianSkip") and n.endswith(key.capitalize()))
        model = getattr(models, name)(**kw)
        model.load_state_dict(
            torch.load(root / config["checkpoints"][key], map_location="cpu", weights_only=True),
            strict=True,
        )
        loaded[key] = model.cuda()
    init = dict(config["trainer"]["args"])
    init.update(config["fgmodel"])
    init.update(config["render"])
    init.update(
        output_dir=str(args.directory),
        load_dir=None,
        step=None,
        finetune_ckpt={},
        inference_only=True,
        random_refinement_iterations=False,
        refinement_iterations=3,
        preview_interval=0,
        preview_on_start=False,
    )
    engine = GaussianErrorRefinerTrainer4K(loaded, [], **init)
    for model in loaded.values():
        model.requires_grad_(False).eval()
    engine.training_models = engine.models
    batch = recursive_to_device(torch.load(args.directory / "batch.pt", weights_only=False), "cuda")
    if args.mode == "train":
        # Real frozen backbone + all 5 context error maps + three differentiable
        # sparse refinements. One full-resolution target supervises the step.
        engine.inference_only = False
        engine.preview_interval = 0
        module = loaded["gaussian_error_voxel_refiner"]
        module.requires_grad_(True).train()
        for key in (
            "x_4k_target_ref_image",
            "x_4k_target_image_intrinsic",
            "x_4k_target_render_mask",
            "x_target_c2w",
        ):
            source = {
                "x_4k_target_ref_image": "x_4k_ref_image",
                "x_4k_target_image_intrinsic": "x_4k_image_intrinsic",
                "x_4k_target_render_mask": "x_4k_render_mask",
                "x_target_c2w": "x_c2w",
            }[key]
            batch[key] = batch[source][:, :1]
        # Use the real FP32-master optimizer path, matching train.py.
        engine.init_models_and_more()
        engine.dataset = [0]
        engine.prepare_dataloader()
        before = next(module.parameters()).detach().float().cpu().clone()
        gradients = []

        def inspect_gradient(gradient):
            gradients.append((bool(torch.isfinite(gradient).all()), float(gradient.abs().max())))

        hooks = [parameter.register_hook(inspect_gradient) for parameter in module.parameters()]
        for _ in range(args.training_steps):
            logs = engine.run_step([batch])
        for hook in hooks:
            hook.remove()
        assert gradients and all(finite for finite, _ in gradients)
        assert any(maximum > 0 for _, maximum in gradients)
        assert all(
            p.grad is None
            for name, m in loaded.items()
            if name != "gaussian_error_voxel_refiner"
            for p in m.parameters()
        )
        changed = not torch.equal(before, next(module.parameters()).detach().float().cpu())
        assert changed
        assert all(bool(torch.isfinite(p).all()) for p in module.parameters())
        report = {
            "logs": logs,
            "gradient_tensors": len(gradients),
            "refiner_updated": changed,
            "frozen_models_have_no_gradients": True,
            "iterations": 3,
            "target_full_hw": [2048, 3840],
            "render_crop_hw": list(engine.render_crop_size),
            "all_context_views": 5,
            "steps": args.training_steps,
            "world_size": engine.world_size,
        }
        (args.directory / "ckpts").mkdir(exist_ok=True)
        if engine.is_master:
            engine.save(non_blocking=False)
        if dist.is_initialized():
            dist.barrier()
        report["checkpoint_saved"] = (
            args.directory / "ckpts/gaussian_error_voxel_refiner_step0000000.pt"
        ).is_file()
        if engine.is_master:
            (args.directory / "training.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
        if dist.is_initialized():
            dist.destroy_process_group()
        return
    with torch.no_grad():
        pred = engine._forward_refinement(batch)
        features, coords = engine._prediction_scene(pred, 0)
        engine.fg_model.load_planes2gs(features, coords, sh_degree=3, scales_are_ndc=True)
        base = int(batch["x_ref_view_idx"].reshape(-1)[0])
        image = engine._render_view(
            torch.eye(4, device="cuda"),
            batch["x_4k_image_intrinsic"][0, base],
            2048,
            3840,
        ).image
        result = {
            "coords": pred.raw.coords.cpu(),
            "raw": pred.raw.feats.cpu(),
            "image": image.cpu(),
        }
        torch.save(result, args.directory / f"{args.tag or args.mode}.pt")
    print(args.mode, "completed", len(pred.raw.feats), flush=True)


if __name__ == "__main__":
    main()

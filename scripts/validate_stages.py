"""Check stage ownership and run one cached real batch without touching source assets."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from runtime import build_models, configure_threads, load_config
from trellis2 import trainers
from trellis2.utils.data_utils import recursive_to_device


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["960p", "2k", "4k", "error_4k"], required=True)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    configure_threads()
    config = load_config(ROOT / f"configs/train_{args.stage}.json")
    models = build_models(config)
    options = {**config["trainer"]["args"], **config["fgmodel"], **config["render"]}
    options.update(output_dir=str(args.output), load_dir=None, step=None, inference_only=True,
                   finetune_ckpt=None, render_preview_interval=0, preview_interval=0,
                   preview_on_start=False, validation_interval=0, i_sample=0)
    args.output.mkdir(parents=True, exist_ok=True)
    trainer = getattr(trainers, config["trainer"]["name"])(models, [], **options)
    expected = {
        "960p": {"cnn_feature", "cnn_dino_fusion", "context_feature_residual", "point_fusion", "voxel_condition", "encoder", "decoder"},
        "2k": {"highres_local_feature", "highres_point_fusion", "highres_voxel_refiner", "highres_gaussian_head"},
        "4k": {"image_4k_point_fusion", "image_4k_voxel_refiner", "image_4k_gaussian_head"},
        "error_4k": {"gaussian_error_voxel_refiner"},
    }[args.stage]
    actual = {name for name, model in models.items() if any(p.requires_grad for p in model.parameters())}
    assert actual == expected, (actual, expected)
    report = {"trainer": type(trainer).__name__, "trainable_modules": sorted(actual),
              "frozen_modules": sorted(set(models) - actual)}
    batch = recursive_to_device(torch.load(args.batch, weights_only=False), "cuda")
    # Keep the actual pixel scale/cameras, but supervise just one context camera.
    for prefix in ("", "2k_", "4k_"):
        for suffix in ("ref_image", "image_intrinsic", "render_mask"):
            context = f"x_{prefix}{suffix}"
            target = f"x_{prefix}target_{suffix}"
            if context in batch:
                batch[target] = batch[context][:, :1]
    batch["x_target_c2w"] = batch["x_c2w"][:, :1]
    if args.train:
        trainer.inference_only = False
        trainer.init_models_and_more()
        trainer.dataset = [0]
        # run_step receives the cached batch directly; no loader is consumed.
        if args.stage != "960p":
            trainer.prepare_dataloader()
        saved = {name: next(p for p in models[name].parameters() if p.requires_grad).detach().float().cpu().clone() for name in actual}
        gradients = {}
        hooks = []
        for name in actual:
            def inspect(grad, name=name):
                finite, maximum = gradients.get(name, (True, 0.))
                gradients[name] = (finite and bool(torch.isfinite(grad).all()), max(maximum, float(grad.abs().max())))
            hooks.extend(p.register_hook(inspect) for p in models[name].parameters() if p.requires_grad)
        report["logs"] = trainer.run_step([batch])
        for hook in hooks:
            hook.remove()
        assert gradients and all(finite for finite, maximum in gradients.values())
        assert all(maximum > 0 for finite, maximum in gradients.values())
        assert set(gradients) == actual, (set(gradients), actual)
        report["gradient_summary"] = gradients
        report["updated_modules"] = [name for name in actual if not torch.equal(saved[name], next(p for p in models[name].parameters() if p.requires_grad).detach().float().cpu())]
        assert all(p.grad is None for name in set(models) - actual for p in models[name].parameters())
    else:
        with torch.no_grad():
            if args.stage == "960p":
                report["losses"], _ = trainer.training_losses(**batch)
            else:
                method = {"2k": "_forward_refined_gaussians", "4k": "_forward_4k_gaussians", "error_4k": "_forward_refinement"}[args.stage]
                prediction = getattr(trainer, method)(batch)
                raw = prediction.raw
                report["raw_shape"] = list(raw.feats.shape)
                assert bool(torch.isfinite(raw.feats).all())
    def serializable(value):
        if torch.is_tensor(value):
            return value.detach().cpu().tolist()
        raise TypeError(type(value))
    (args.output / "result.json").write_text(json.dumps(report, indent=2, default=serializable) + "\n")
    print(json.dumps(report, indent=2, default=serializable), flush=True)


if __name__ == "__main__":
    main()

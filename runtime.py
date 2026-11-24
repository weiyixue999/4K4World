"""Configuration and strict checkpoint loading shared by train and inference."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import torch
from trellis2 import models, trainers

ROOT = Path(__file__).resolve().parent


def load_config(path):
    """Asset paths are relative to the release root, independently of cwd."""
    config = json.loads(Path(path).read_text())
    for entry in config["models"].values():
        args = entry.get("args", {})
        if args.get("local_checkpoint"):
            args["local_checkpoint"] = str(ROOT / args["local_checkpoint"])
    for name, path in config["checkpoints"].items():
        if path is not None:
            config["checkpoints"][name] = str(ROOT / path)
    config["dataset"]["args"]["scene_scale_ratio"] = config["fgmodel"]["first_level_scale"]
    return config


def build_models(config, device="cuda"):
    """Strictly load supplied states; null explicitly requests fresh initialization."""
    result = {}
    for key, entry in config["models"].items():
        model = getattr(models, entry["name"])(**entry.get("args", {}))
        checkpoint = config["checkpoints"][key]
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
        model._loaded_from_checkpoint = checkpoint is not None
        result[key] = model.to(device)
        print(f"[checkpoint] {key}: {'strict load OK' if checkpoint else 'fresh initialization'}", flush=True)
    return result


def build_engine(config, dataset, output_dir, *, inference=True, model_dict=None):
    model_dict = model_dict or build_models(config)
    args = dict(config["trainer"]["args"])
    args.update(config["fgmodel"])
    args.update(config.get("render", {}))
    args.update(
        output_dir=str(output_dir),
        load_dir=None,
        step=None,
        inference_only=inference,
        finetune_ckpt=None,
    )
    engine = getattr(trainers, config["trainer"]["name"])(model_dict, dataset, **args)
    if inference:
        for model in model_dict.values():
            model.requires_grad_(False).eval()
        engine.training_models = engine.models
    return engine


def configure_threads(count=4):
    import cv2

    torch.set_num_threads(count)
    cv2.setNumThreads(count)

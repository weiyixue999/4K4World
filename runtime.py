"""Configuration and strict checkpoint loading for inference."""

from __future__ import annotations

import json
from importlib import import_module
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import torch

models = import_module("4k4World.models")
ReconstructionPipeline = import_module(
    "4k4World.pipeline.frustum.reconstruction"
).ReconstructionPipeline

ROOT = Path(__file__).resolve().parent


def load_config(path):
    """Asset paths are relative to the release root, independently of cwd."""
    config = json.loads(Path(path).read_text())
    for name, path in config["checkpoints"].items():
        if path is not None:
            config["checkpoints"][name] = str(ROOT / path)
    for name, entry in config["models"].items():
        if entry["name"] == "DinoV2MultiLayerFeatureExtractor":
            entry.setdefault("args", {})["local_checkpoint"] = config["checkpoints"][name]
    config["dataset"]["args"]["scene_scale_ratio"] = config["pipeline"]["first_level_scale"]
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
        result[key] = model.requires_grad_(False).eval().to(device)
        print(
            f"[checkpoint] {key}: {'strict load OK' if checkpoint else 'fresh initialization'}",
            flush=True,
        )
    return result


def build_engine(config):
    return ReconstructionPipeline(build_models(config), **config["pipeline"])


def configure_threads(count=4):
    import cv2

    torch.set_num_threads(count)
    cv2.setNumThreads(count)

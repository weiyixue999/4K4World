#!/usr/bin/env python3
"""Fail fast on the runtime pieces required by 4K4World inference."""

from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path
import shutil
import sys


REQUIRED_IMPORTS = (
    "ninja",
    "pycolmap",
    "torch",
    "torchvision",
    "flex_gemm",
    "gsplat",
    "cv2",
    "PIL",
    "numpy",
    "scipy",
    "einops",
    "timm",
    "transformers",
    "yaml",
    "easydict",
    "safetensors",
    "kornia",
    "imageio",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).parents[2])
    args = parser.parse_args()
    root = args.project_root.resolve()
    sys.path.insert(0, str(root))

    failures = []
    versions = {}
    for name in REQUIRED_IMPORTS:
        try:
            module = importlib.import_module(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception as exc:  # report every missing dependency in one pass
            failures.append(f"import {name}: {exc!r}")

    if shutil.which("ninja") is None:
        failures.append("ninja executable is not available on PATH")

    import torch

    if not torch.cuda.is_available():
        failures.append("torch.cuda.is_available() is False")
    else:
        try:
            x = torch.randn(64, 64, device="cuda", dtype=torch.float16)
            y = x @ x
            torch.cuda.synchronize()
            if not torch.isfinite(y).all():
                failures.append("CUDA fp16 matmul produced non-finite output")
        except Exception as exc:
            failures.append(f"CUDA fp16 smoke test: {exc!r}")
        try:
            importlib.import_module("4k4World.models.cuda_attribution.kernel").extension()
        except Exception as exc:
            failures.append(f"CUDA attribution extension build: {exc!r}")

    required_files = (
        root / "third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth",
        root / "configs/4k.json",
    )
    for path in required_files:
        if not path.is_file():
            failures.append(f"missing file: {path}")

    try:
        Frustum4KInferenceDataset = importlib.import_module(
            "4k4World.datasets.frustumGS.frustum_dataset_infer"
        ).Frustum4KInferenceDataset
        ReconstructionPipeline = importlib.import_module(
            "4k4World.pipeline.frustum.reconstruction"
        ).ReconstructionPipeline
        del Frustum4KInferenceDataset, ReconstructionPipeline
    except Exception as exc:
        failures.append(f"import 4K inference dataset/pipeline: {exc!r}")

    print(
        json.dumps(
            {
                "python_packages": versions,
                "torch": torch.__version__,
                "torch_cuda_runtime": torch.version.cuda,
                "cuda_available": torch.cuda.is_available(),
                "gpu_count": torch.cuda.device_count(),
                "gpus": [
                    torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())
                ],
            },
            indent=2,
        )
    )
    if failures:
        raise SystemExit("4K environment verification failed:\n- " + "\n- ".join(failures))
    print("4K environment verification passed.")


if __name__ == "__main__":
    main()

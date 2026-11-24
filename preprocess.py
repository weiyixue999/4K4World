"""Estimate cameras and save a reusable 4K4World inference scene."""

import argparse
from importlib import import_module
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pose-model", choices=["colmap", "da3", "pi3x"], default="colmap")
    parser.add_argument("--base", help="Optional base-image path")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--work-dir", type=Path)
    args = parser.parse_args()
    prepare_scene = import_module("4k4World.datasets.preprocess_images").prepare_scene
    prepare_scene(
        args.images,
        args.output,
        method=args.pose_model,
        base=args.base,
        device=args.device,
        threads=args.threads,
        work_dir=args.work_dir,
    )


if __name__ == "__main__":
    main()

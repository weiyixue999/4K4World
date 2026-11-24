"""Estimate cameras from images and create a posed inference scene."""

import argparse
from importlib import import_module
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True, help="Input image directory")
    parser.add_argument("--output", type=Path, required=True, help="New compact scene directory")
    parser.add_argument("--method", choices=["colmap", "da3", "pi3x"], default="colmap")
    parser.add_argument(
        "--base", help="Optional original image filename; otherwise median optical-axis yaw"
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Neural estimator device; COLMAP falls back to CPU if necessary",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--work-dir", type=Path, help="Optional empty directory to retain SfM/intermediate files"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    prepare_scene = import_module("4k4World.datasets.preprocess_images").prepare_scene
    prepare_scene(
        args.images,
        args.output,
        method=args.method,
        base=args.base,
        device=args.device,
        threads=args.threads,
        work_dir=args.work_dir,
    )


if __name__ == "__main__":
    main()

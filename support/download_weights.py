#!/usr/bin/env python3
"""Download the released 4K4World inference configuration and model weights."""

from __future__ import annotations

import argparse
from pathlib import Path

REPO_ID = "WEIYIXUE/4K4World"
FILES = [
    "config.json",
    "checkpoint_manifest.json",
    "weights/reconstruction/*",
    "third_party/weights/unimatch/*",
    "third_party_checkpoints.json",
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1],
        help="Destination checkout (default: the checkout containing this script).",
    )
    parser.add_argument("--revision", default="main", help="Hugging Face revision to download.")
    args = parser.parse_args()
    from huggingface_hub import snapshot_download

    snapshot_download(
        repo_id=REPO_ID,
        revision=args.revision,
        allow_patterns=FILES,
        local_dir=str(args.root.expanduser().resolve()),
    )
    print("4K4World configuration and weights are ready.")


if __name__ == "__main__":
    main()

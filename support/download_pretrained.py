#!/usr/bin/env python3
"""Download third-party pretrained models used by 4K4World inference."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import sys

# Pin the upstream versions whose identities were checked against this release.
# Licenses and attribution: support/licenses/THIRD_PARTY_MODELS.md.
MODELS = {
    "unimatch": {
        "repo": "haofeixu/resplat",
        "revision": "c69ad72a49b8358ac46599cf74468090425ed9c7",
        "files": [
            (
                "resplat-base-dl3dv-512x960-view8-8179ed87.pth",
                "third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth",
                "8179ed879d9f1d88abd2f3374af61ca6ccdfe6121c822f87cdf55ba8cbcfff59",
            ),
        ],
    },
    "da3": {
        "repo": "depth-anything/DA3-LARGE-1.1",
        "revision": "0e109ae307c5982f319a67cf6f9f99ccdc0ec97c",
        "files": [
            (
                "config.json",
                "third_party/weights/da3/DA3-LARGE-1.1/config.json",
                "744dcaf53859490ed92fc6cb98d68d3daf624b8c54533aaf604bdb53f06321f5",
            ),
            (
                "model.safetensors",
                "third_party/weights/da3/DA3-LARGE-1.1/model.safetensors",
                "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64",
            ),
        ],
    },
    "pi3x": {
        "repo": "yyfz233/Pi3X",
        "revision": "bb1deea4d7423de5b30691739cb451a3f57dc1d5",
        "files": [
            (
                "model.safetensors",
                "third_party/weights/pi3x/pi3x_model.safetensors",
                "69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a",
            ),
        ],
    },
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_models(root: Path, models: list[str], *, dry_run: bool = False) -> None:
    # Import lazily so --help and --dry-run need no installed dependencies.
    download = None
    for name in dict.fromkeys(models):
        model = MODELS[name]
        for filename, relative_path, expected_hash in model["files"]:
            target = root / relative_path
            print(f"[{name}] {model['repo']} / {filename}\n  -> {target}", flush=True)
            if dry_run:
                continue
            if target.is_file():
                print("  Checking existing file...", flush=True)
                if file_sha256(target) == expected_hash:
                    print("  Already present and verified; skipped.", flush=True)
                    continue
                print("  Existing file differs; downloading a verified replacement.", flush=True)
            if download is None:
                try:
                    from huggingface_hub import hf_hub_download
                except ImportError as error:
                    raise RuntimeError(
                        "Install the downloader with: python -m pip install huggingface_hub"
                    ) from error
                download = hf_hub_download
            # Stage separately so a failed download never replaces a working file.
            staging = root / "third_party/weights/.downloads" / name
            source = Path(download(
                repo_id=model["repo"],
                filename=filename,
                revision=model["revision"],
                local_dir=str(staging),
            ))
            if file_sha256(source) != expected_hash:
                raise RuntimeError(f"SHA256 mismatch for {filename}; destination was not replaced.")
            target.parent.mkdir(parents=True, exist_ok=True)
            source.replace(target)
            print("  Downloaded and verified.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--models", nargs="+", choices=tuple(MODELS),
        help="Models to download (default: unimatch da3).",
    )
    selection.add_argument("--all", action="store_true", help="Download all three models.")
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1],
        help="4K4World repository root; defaults to this script's repository.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the plan without downloading.")
    args = parser.parse_args()
    models = list(MODELS) if args.all else args.models or ["unimatch", "da3"]
    try:
        download_models(args.root.expanduser().resolve(), models, dry_run=args.dry_run)
    except (OSError, RuntimeError) as error:
        print(f"Download failed: {error}", file=sys.stderr)
        return 1
    print("Download plan ready." if args.dry_run else "Selected pretrained models are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

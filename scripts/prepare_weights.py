"""Copy checkpoints into the release without changing the source files."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Research checkout root")
    parser.add_argument("--experiment", default="basemodel_4k_error_refiner")
    parser.add_argument("--step", type=int, default=11500)
    parser.add_argument("--refiner-suffix", default="_", help="Error-refiner checkpoint suffix; '_' selects the earliest supplied version")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = json.loads((root / "configs/4k.json").read_text())
    sources = {}
    for key, target in config["checkpoints"].items():
        sources[target] = args.source / args.experiment / "ckpts" / f"{key}_step{args.step:07d}.pt"
        if key == "gaussian_error_voxel_refiner":
            sources[target] = sources[target].with_name(sources[target].name + args.refiner_suffix)
    for folder in ("resplat", "pi3x", "da3"):
        for p in (args.source / "third_party/weights" / folder).rglob("*"):
            if p.is_file():
                sources[str(p.relative_to(args.source))] = p
    manifest = {}
    for target, source in sources.items():
        dest = root / target
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        digest = hashlib.sha256()
        with dest.open("rb") as f:
            for block in iter(lambda: f.read(8 << 20), b""):
                digest.update(block)
        manifest[target] = {"sha256": digest.hexdigest(), "bytes": dest.stat().st_size, "source_filename": source.name}
        print(target, flush=True)
    (root / "validation/checkpoint_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

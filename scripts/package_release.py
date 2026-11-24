"""Create a source-only archive, excluding weights, outputs and local validation."""

import argparse
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    excluded = {
        "weights",
        "validation",
        "outputs",
        "__pycache__",
        ".git",
        ".ruff_cache",
        ".venv",
        ".external",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.output, "w", ZIP_DEFLATED, compresslevel=9) as archive:
        # Use the repository's release boundary, not every local research file.
        entries = subprocess.check_output(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=root,
        ).decode().split("\0")
        for relative_name in sorted(set(filter(None, entries))):
            path = root / relative_name
            if not path.is_file() or path.resolve() == args.output.resolve():
                continue
            relative = path.relative_to(root)
            if any(part in excluded for part in relative.parts):
                continue
            if path.suffix in {
                ".pt",
                ".pth",
                ".safetensors",
                ".onnx",
                ".pyc",
                ".mp4",
                ".ply",
                ".zip",
            }:
                continue
            archive.write(path, Path("GEN3D_release") / relative)
    print(args.output, args.output.stat().st_size)


if __name__ == "__main__":
    main()

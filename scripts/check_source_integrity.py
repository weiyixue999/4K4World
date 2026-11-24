"""Verify that extraction did not modify the research checkout."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-root", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "validation/source_manifest.json").read_text())
    changed = []
    for relative, expected in manifest.items():
        path = args.reference_root / relative
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            changed.append(relative)
    report = {"checked_files": len(manifest), "changed_files": changed, "passed": not changed}
    (root / "validation/source_integrity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    assert not changed


if __name__ == "__main__":
    main()

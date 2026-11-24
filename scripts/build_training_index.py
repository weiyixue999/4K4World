"""One-time selected-scene indexing; training startup only reads this JSON."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    scenes = sorted(
        {
            p.parent.relative_to(root).as_posix()
            for pattern in ("*/transforms.json", "*/*/transforms.json")
            for p in root.glob(pattern)
        }
    )
    payload = {
        "version": 1,
        "require_stored_depth": False,
        "require_pi3x_metadata": False,
        "scenes": scenes,
    }
    path = root / ".gen3d_dl3dv_selected_index_v1.json"
    path.write_text(json.dumps(payload, separators=(",", ":")) + "\n")
    print(path, len(scenes))


if __name__ == "__main__":
    main()

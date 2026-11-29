"""Inference-only scene reader and RGB-D tensor builder."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from .rgbd import FrustumDepth2Voxel4KDatasetBasic


@dataclass(frozen=True)
class InferenceRecord:
    scene_id: str
    scene_dir: Path
    frames: tuple[dict, ...]
    base_index: int
    context_yaw_degrees: tuple[float, ...]
    pose_estimator: str = "provided"


def _manifest_paths(path):
    path = Path(path).expanduser().resolve()
    if path.is_file():
        return [path]
    if (path / "scene.json").is_file():
        return [path / "scene.json"]
    manifests = sorted(path.glob("*/scene.json"))
    if not manifests:
        raise FileNotFoundError(f"No scene.json found under {path}")
    return manifests


def _middle_yaw_index(c2w):
    from scipy.spatial.transform import Rotation

    reference = Rotation.from_matrix(c2w[:, :3, :3]).mean().as_matrix()
    directions = c2w[:, :3, 2] @ reference
    yaws = np.arctan2(directions[:, 0], directions[:, 2])
    return int(np.argmin(np.abs(yaws - np.median(yaws))))


def _relative_yaws(c2w, base_index):
    directions = np.einsum("ij,vj->vi", c2w[base_index, :3, :3].T, c2w[:, :3, 2])
    return tuple(np.degrees(np.arctan2(directions[:, 0], directions[:, 2])).tolist())


def _load_record(manifest_path, requested_base=None):
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("pose_convention", "opencv_c2w") != "opencv_c2w":
        raise ValueError(f"{manifest_path}: pose_convention must be opencv_c2w")
    frames, names = [], []
    for relative_path, metadata in manifest["frames"].items():
        if Path(relative_path).parent.as_posix() != "context":
            continue
        intrinsic = metadata["intrinsics"]
        width, height = float(metadata["width"]), float(metadata["height"])
        image_path = manifest_path.parent / relative_path
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        frames.append(
            {
                "frame_id": Path(relative_path).stem,
                "image_path": image_path,
                "image_2k_path": image_path,
                "image_4k_path": image_path,
                "width": int(width),
                "height": int(height),
                "c2w": np.asarray(metadata["c2w"], dtype=np.float32),
                "normalized_intrinsic": np.asarray(
                    [
                        intrinsic["fx"] / width,
                        intrinsic["fy"] / height,
                        intrinsic["cx"] / width,
                        intrinsic["cy"] / height,
                    ],
                    dtype=np.float32,
                ),
                "rotate_clockwise": False,
                "original_filename": metadata.get("original_filename", Path(relative_path).name),
            }
        )
        names.append(relative_path)
    if len(frames) < 2:
        raise ValueError(f"{manifest_path}: expected at least two context views, got {len(frames)}")

    c2w = np.stack([frame["c2w"] for frame in frames])
    if requested_base is None:
        base_index = _middle_yaw_index(c2w)
    else:
        requested = Path(requested_base).name
        matches = [
            index
            for index, (name, frame) in enumerate(zip(names, frames))
            if requested in {Path(name).name, frame["original_filename"]}
        ]
        if not matches:
            raise ValueError(f"{manifest_path}: base image not found: {requested_base}")
        base_index = matches[0]
    return InferenceRecord(
        scene_id=manifest_path.parent.name,
        scene_dir=manifest_path.parent,
        frames=tuple(frames),
        base_index=base_index,
        context_yaw_degrees=_relative_yaws(c2w, base_index),
        pose_estimator=manifest.get("pose_estimator", "provided"),
    )


class Frustum4KInferenceDataset(FrustumDepth2Voxel4KDatasetBasic):
    """Load posed context views and build the three-level inference pyramid."""

    DATASET_TYPE = "dl3dv_selected_4k"
    DATASET_TYPES = (DATASET_TYPE,)

    def __init__(self, path, *, depth_model="unimatch", base=None, **geometry):
        self.records = tuple(_load_record(item, base) for item in _manifest_paths(path))
        geometry = dict(geometry)
        by_type = dict(geometry.pop("dataset_preprocess_args", {}))
        source = dict(by_type.get(self.DATASET_TYPE, {}))
        source["depth_source"] = depth_model
        geometry["dataset_preprocess_args"] = {self.DATASET_TYPE: source}
        super().__init__(
            (),
            dataset_types=self.DATASET_TYPES,
            allow_empty_instances=True,
            **geometry,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return self.get_scene(index)

    def get_scene(self, index, base_index=None):
        """Build a scene with an optional base, keeping the source record immutable."""
        record = self.records[index]
        frames = []
        for source in record.frames:
            frame = dict(source)
            frame["c2w"] = source["c2w"].copy()
            frame["normalized_intrinsic"] = source["normalized_intrinsic"].copy()
            frames.append(frame)
        selection = {
            "context_frames": frames,
            "context_base_idx": record.base_index if base_index is None else int(base_index),
        }
        return self.read_instance(
            {"type": self.DATASET_TYPE, "path": record.scene_dir},
            prepared_selection=selection,
            load_targets=False,
        )


__all__ = ["Frustum4KInferenceDataset", "InferenceRecord"]

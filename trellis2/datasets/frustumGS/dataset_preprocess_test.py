"""Fixed-protocol evaluation preprocessors, independent of training.

Read benchmark manifests, cameras and fixed views. Image sizes, RGB/depth
processing and scoring masks belong to the test Dataset.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from .dataset_utils import normalize_spherical_pose_scale


BENCHMARK_SOURCE_GROUP_NAMES = ("base", "yaw_15", "yaw_30", "yaw_45", "all")
BENCHMARK_TARGET_GROUP_NAMES = ("yaw_15", "yaw_30", "yaw_45", "all")


@dataclass(frozen=True)
class BenchmarkSceneRecord:
    """Fixed context/target request for benchmark evaluation."""

    dataset_type: str
    scene_id: str
    original_scene_id: str
    manifest_path: Path
    context_frame_names: tuple[str, ...]
    context_source_indices: tuple[int, ...]
    target_frame_names: tuple[str, ...]
    target_source_indices: tuple[int, ...]
    base_frame_name: str
    clip_view_count: int
    context_yaw_degrees: tuple[float, ...]
    target_yaw_degrees: tuple[float, ...]
    groups: Mapping[str, Any]
    context_frames: tuple[Mapping[str, Any], ...]
    target_frames: tuple[Mapping[str, Any], ...]
    # Absolute scoring-mask paths, independent of the input manifest format.
    target_mask_paths: tuple[Path, ...] = ()

    def __post_init__(self):
        context_count = len(self.context_frame_names)
        target_count = len(self.target_frame_names)
        context_lengths = {
            context_count,
            len(self.context_source_indices),
            len(self.context_yaw_degrees),
            len(self.context_frames),
        }
        target_lengths = {
            target_count,
            len(self.target_source_indices),
            len(self.target_yaw_degrees),
            len(self.target_frames),
        }
        if context_count == 0:
            raise ValueError("Benchmark context must be non-empty")
        if len(context_lengths) != 1 or len(target_lengths) != 1:
            raise ValueError("Incomplete benchmark context/target record")
        if self.base_frame_name not in self.context_frame_names:
            raise ValueError("Benchmark base frame is absent from context")
        if set(self.context_frame_names).intersection(self.target_frame_names):
            raise ValueError("Benchmark context and target overlap")

        if not self.target_mask_paths:
            object.__setattr__(
                self,
                "target_mask_paths",
                tuple(
                    self.manifest_path.parent / "mask" / f"{Path(name).stem}.png"
                    for name in self.target_frame_names
                ),
            )
        if len(self.target_mask_paths) != target_count:
            raise ValueError("Each target frame must have one scoring mask")

    @staticmethod
    def _copy_frame(frame):
        copied = dict(frame)
        copied["c2w"] = np.asarray(frame["c2w"], dtype=np.float32).copy()
        copied["normalized_intrinsic"] = np.asarray(
            frame["normalized_intrinsic"], dtype=np.float32
        ).copy()
        return copied

    def prepared_selection(self) -> dict[str, Any]:
        """Materialize fixed views directly from the benchmark manifest."""
        context = [self._copy_frame(frame) for frame in self.context_frames]
        target = [self._copy_frame(frame) for frame in self.target_frames]
        return {
            "view_selection_mode": "fixed_benchmark",
            "context_frames": context,
            "context_base_idx": self.context_frame_names.index(self.base_frame_name),
            "target_frames": target,
            "context_source_indices": list(self.context_source_indices),
            "clip_bounds": (0, max(int(self.clip_view_count) - 1, 0)),
            "target_equals_context": False,
            "load_disk_render_masks": False,
        }


class BenchmarkPreprocessor:
    """Independent benchmark protocol reader and fixed-view scene lookup."""

    _FIXED_ARGS = {
        "dataset_types",
        "exclude_scene_paths",
        "extra_scene_dataset_type",
        "extra_scene_paths",
        "max_scenes",
        "max_views",
        "num_feature_views",
        "num_render_views",
        "random_clip",
        "random_clip_dataset_types",
        "resplat_eval_views_root",
        "root_dataset_types",
        "roots",
        "scene_path_contains",
        "training_benchmark_manifest",
    }

    def __init__(
        self,
        protocol_path: str | Path,
        *,
        strict=True,
        dataset_type="dl3dv",
        pose_scale_policy=None,
    ):
        self.protocol_path = Path(protocol_path).expanduser().resolve()
        self.strict = bool(strict)
        self.dataset_type = str(dataset_type)
        self.configure()
        if self.dataset_type not in {
            "dl3dv",
            "dl3dv_selected_2k",
            "dl3dv_selected_4k",
            "dtu_2k",
            "spherical_2k",
        }:
            raise ValueError(
                "Benchmark dataset_type must be 'dl3dv', "
                "'dl3dv_selected_2k', 'dl3dv_selected_4k', 'dtu_2k', or 'spherical_2k'; "
                f"got {self.dataset_type!r}"
            )
        if self.protocol_path.is_dir() or self.protocol_path.name == "evaluation_manifest.json":
            protocol = self._read_scene_directory(self.protocol_path)
        elif self.protocol_path.is_file():
            protocol = json.loads(self.protocol_path.read_text(encoding="utf-8"))
        else:
            raise FileNotFoundError(f"Benchmark input not found: {self.protocol_path}")
        scenes = protocol.get("scenes")
        if not isinstance(scenes, dict) or not scenes:
            raise RuntimeError(f"Evaluation protocol has no scene mapping: {self.protocol_path}")
        declared_count = int(protocol.get("scene_count", len(scenes)))
        if declared_count != len(scenes):
            raise RuntimeError(
                f"Protocol scene_count={declared_count}, but contains {len(scenes)} scenes"
            )
        self.protocol = protocol
        # Retain source metadata for the existing downstream depth-scale policy.
        if protocol.get("dataset_type") in {"spherical_2k", "dtu_2k"}:
            self.dataset_type = protocol["dataset_type"]
        self.pose_scale_policy = (
            protocol.get("pose_scale_policy", "native")
            if pose_scale_policy is None
            else str(pose_scale_policy)
        )
        if self.pose_scale_policy not in {"native", "orbit_radius"}:
            raise ValueError(f"Unknown pose_scale_policy: {self.pose_scale_policy!r}")
        self._records = tuple(
            self._load_record(scene_id, scenes[scene_id]) for scene_id in sorted(scenes)
        )
        self._records_by_scene = {record.manifest_path.parent: record for record in self._records}

    @staticmethod
    def _read_scene_directory(path):
        """Derive view metadata from self-contained compact scene manifests.

        Manifest insertion order is the stored view order, just as with the
        legacy protocol. No parent protocol or source dataset is consulted.
        """
        if path.is_file():
            manifests = [path]
        elif (path / "evaluation_manifest.json").is_file():
            manifests = [path / "evaluation_manifest.json"]
        else:
            manifests = sorted(path.glob("*/evaluation_manifest.json"))
        if not manifests:
            raise ValueError(f"No evaluation_manifest.json found in {path}")
        scenes = {}
        conversion = np.diag([1.0, -1.0, -1.0])
        for manifest_path in manifests:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            frames = manifest["frames"]
            base_path = manifest["base_frame"]
            base_rotation = np.asarray(frames[base_path]["c2w"])[:3, :3] @ conversion
            splits = {"source": [], "target": []}
            for folder, split in (("context", "source"), ("target", "target")):
                for key, camera in frames.items():
                    if Path(key).parent.as_posix() != folder:
                        continue
                    direction = (
                        base_rotation.T @ (np.asarray(camera["c2w"])[:3, :3] @ conversion)
                    )[:, 2]
                    splits[split].append(
                        {
                            "index": sum(map(len, splits.values())),
                            "filename": Path(key).name,
                            "is_base": key == base_path,
                            "split": split,
                            "yaw_degrees_from_base": float(
                                np.degrees(np.arctan2(direction[0], direction[2]))
                            ),
                            "pitch_degrees_from_base": float(
                                np.degrees(
                                    np.arctan2(
                                        -direction[1],
                                        np.hypot(direction[0], direction[2]),
                                    )
                                )
                            ),
                        }
                    )
            base = next(frame for frame in splits["source"] if frame["is_base"])
            groups = {}
            for group, entries in (
                ("source", splits["source"]),
                ("target_only", splits["target"]),
                ("target_with_base", [base, *splits["target"]]),
            ):
                groups[group] = {"all": [frame["filename"] for frame in entries]}
                for threshold in (15, 30, 45):
                    groups[group][f"yaw_{threshold}"] = [
                        frame["filename"]
                        for frame in entries
                        if abs(frame["yaw_degrees_from_base"]) <= threshold
                    ]
            groups["source"]["base"] = [base["filename"]]
            scene_id = manifest_path.parent.name
            scenes[scene_id] = {
                "scene_id": scene_id,
                "manifest": str(manifest_path.resolve()),
                "base": base,
                "frames": splits,
                "groups": groups,
            }
        return {"scenes": scenes, "scene_count": len(scenes)}

    def configure(self, view_depth_source="resplat", **kwargs):
        self.view_depth_source = str(view_depth_source)
        return self

    def discover(self, root):
        return sorted(self._records_by_scene)

    def read_scene(self, scene_dir, **kwargs):
        selection = self._records_by_scene[Path(scene_dir).resolve()].prepared_selection()
        return selection["context_frames"] + selection["target_frames"], selection[
            "context_base_idx"
        ]

    def prepare_views(self, scene_dir, **kwargs):
        return self._records_by_scene[Path(scene_dir).resolve()].prepared_selection()

    def prepare_dataset_args(self, preprocess_args):
        geometry_args = dict(preprocess_args or {})
        ignored = tuple(sorted(self._FIXED_ARGS.intersection(geometry_args)))
        for name in ignored:
            geometry_args.pop(name)
        by_type = dict(geometry_args.get("dataset_preprocess_args") or {})
        source_args = dict(by_type.get(self.dataset_type) or {})
        # ReSplat remains the formal-evaluation default, while an explicitly
        # configured online provider may be used for depth ablations.
        source_args.setdefault("depth_source", "resplat")
        source_args.update(
            {
                "dl3dv_require_stored_depth": False,
                "dl3dv_require_pi3x_metadata": False,
            }
        )
        if self.dataset_type in {"dl3dv_selected_2k", "dl3dv_selected_4k"}:
            # Formal protocols own their target list.  A training-only
            # context=target override must never replace those fixed targets.
            source_args["target_equals_context"] = False
        by_type[self.dataset_type] = source_args
        geometry_args["dataset_preprocess_args"] = by_type
        return geometry_args, ignored

    @property
    def target_mask_size(self):
        resolution = self.protocol.get("target_mask_policy", {}).get("resolution")
        return None if resolution is None else tuple(resolution)

    def dataset_init_kwargs(self):
        return {
            "roots": (),
            "dataset_types": (self.dataset_type,),
            "root_dataset_types": (),
            "max_scenes": 0,
            "extra_scene_paths": (),
            "extra_scene_dataset_type": None,
            "allow_empty_instances": True,
        }

    def build_records(self, instances):
        return self._records

    @staticmethod
    def _frame_names(entries):
        return tuple(str(entry["filename"]) for entry in entries)

    def _load_record(self, scene_id, protocol_scene):
        if str(protocol_scene.get("scene_id")) != scene_id:
            raise RuntimeError(
                f"Protocol scene key {scene_id!r} disagrees with its scene_id "
                f"{protocol_scene.get('scene_id')!r}"
            )
        manifest_path = Path(protocol_scene["manifest"]).expanduser()
        if not manifest_path.is_absolute():
            manifest_path = self.protocol_path.parent / manifest_path
        manifest_path = manifest_path.resolve()
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Benchmark manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        compact = "frames" in manifest
        if compact:
            # Geometry lives in the manifest; ordering and angle groups live
            # exclusively in the root evaluation protocol.
            expected = {
                f"{folder}/{entry['filename']}"
                for split, folder in (("source", "context"), ("target", "target"))
                for entry in protocol_scene["frames"][split]
            }
            if set(manifest["frames"]) != expected:
                raise RuntimeError(f"{scene_id}: manifest images differ from protocol")
            base_path = Path(manifest["base_frame"])
            if base_path.as_posix() != f"context/{protocol_scene['base']['filename']}":
                raise RuntimeError(f"{scene_id}: invalid manifest base frame")
            expanded = {"base_frame": base_path.name}
            for split, folder in (("source", "context"), ("target", "target")):
                entries = []
                for index, metadata in enumerate(protocol_scene["frames"][split]):
                    name = metadata["filename"]
                    frame = manifest["frames"][f"{folder}/{name}"]
                    intrinsic = frame["intrinsics"]
                    distortion = frame["distortion"]
                    camera = {
                        "width": frame["width"],
                        "height": frame["height"],
                        "fl_x": intrinsic["fx"],
                        "fl_y": intrinsic["fy"],
                        "cx": intrinsic["cx"],
                        "cy": intrinsic["cy"],
                        "camera_model": frame["camera_model"],
                        "distortion_params": distortion["parameters"],
                        **{key: distortion[key] for key in ("k1", "k2", "p1", "p2")},
                    }
                    entries.append(
                        {
                            "filename": name,
                            "camera": camera,
                            "transform_matrix": frame["c2w"],
                            "index": int(metadata.get("index", index)),
                        }
                    )
                expanded[folder] = entries
            expanded["num_source_frames"] = 1 + max(
                entry["index"] for entry in expanded["context"] + expanded["target"]
            )
            manifest = expanded
        context = list(manifest.get("context", ()))
        target = list(manifest.get("target", ()))
        if not context:
            raise ValueError(f"{scene_id}: benchmark context must be non-empty")
        context_names = self._frame_names(context)
        target_names = self._frame_names(target)
        if len(set(context_names)) != len(context_names) or len(set(target_names)) != len(
            target_names
        ):
            raise RuntimeError(f"{scene_id}: duplicate context or target frame")
        if set(context_names).intersection(target_names):
            raise RuntimeError(f"{scene_id}: context and target frames overlap")

        protocol_context = list(protocol_scene["frames"]["source"])
        protocol_target = list(protocol_scene["frames"]["target"])
        if context_names != self._frame_names(protocol_context):
            raise RuntimeError(f"{scene_id}: protocol context order differs from manifest")
        if target_names != self._frame_names(protocol_target):
            raise RuntimeError(f"{scene_id}: protocol target order differs from manifest")

        base_name = str(protocol_scene["base"]["filename"])
        if base_name != str(manifest.get("base_frame")) or context_names.count(base_name) != 1:
            raise RuntimeError(f"{scene_id}: base frame must occur exactly once in context")
        context_yaw = tuple(
            float(entry.get("yaw_degrees_from_base", 0.0)) for entry in protocol_context
        )
        target_yaw = tuple(
            float(entry.get("yaw_degrees_from_base", 0.0)) for entry in protocol_target
        )
        groups = protocol_scene["groups"]
        if self.strict:
            self._validate_protocol(
                scene_id,
                groups,
                context_names,
                target_names,
                base_name,
            )
        if self.strict and not compact:
            for label, manifest_entries, protocol_entries in (
                ("context", context, protocol_context),
                ("target", target, protocol_target),
            ):
                for manifest_entry, protocol_entry in zip(manifest_entries, protocol_entries):
                    if (
                        abs(
                            float(manifest_entry["yaw_degrees_from_base"])
                            - float(protocol_entry["yaw_degrees_from_base"])
                        )
                        > 1e-5
                    ):
                        raise RuntimeError(
                            f"{scene_id}: {label} yaw differs between manifest "
                            f"and protocol for {manifest_entry['filename']}"
                        )

        benchmark_scene = manifest_path.parent
        # Cameras describe the native RGB. NVS may have different intrinsics
        # per frame; DL3DV normally shares one camera across the scene.
        opengl_to_opencv = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)

        def make_frame(entry, image_path):
            camera = entry.get("camera", manifest.get("camera"))
            if camera is None:
                raise RuntimeError(f"{scene_id}: missing camera for {entry['filename']}")
            width = float(camera.get("width", camera.get("w")))
            height = float(camera.get("height", camera.get("h")))
            if width <= 0 or height <= 0:
                raise ValueError(f"{scene_id}: invalid native camera size")
            # width/height are the calibration canvas, not necessarily the
            # decoded RGB size. Normalization makes a pure RGB resize scale
            # fx/cx by W_rgb/W_calib and fy/cy by H_rgb/H_calib.
            normalized_intrinsic = np.asarray(
                [
                    float(camera["fl_x"]) / width,
                    float(camera["fl_y"]) / height,
                    float(camera["cx"]) / width,
                    float(camera["cy"]) / height,
                ],
                dtype=np.float32,
            )
            distortion = camera.get("distortion_params", [])
            if camera.get("camera_model") == "SIMPLE_RADIAL" and distortion:
                distortion = np.asarray(
                    [float(distortion[0]), 0.0, 0.0, 0.0, 0.0], dtype=np.float64
                )
            else:
                distortion = None
            c2w = np.asarray(entry["transform_matrix"], dtype=np.float32)
            c2w = c2w @ opengl_to_opencv
            return {
                "frame_id": Path(entry["filename"]).stem,
                "image_path": image_path,
                "image_2k_path": image_path,
                "image_2k_is_dummy": False,
                "image_4k_path": image_path,
                "image_4k_is_dummy": False,
                "c2w": c2w.astype(np.float32),
                "normalized_intrinsic": normalized_intrinsic.copy(),
                "rotate_clockwise": False,
                "render_mask_path": None,
                "distortion": distortion,
            }

        context_paths = tuple(benchmark_scene / "context" / name for name in context_names)
        target_paths = tuple(benchmark_scene / "target" / name for name in target_names)
        context_frames = tuple(
            make_frame(entry, path) for entry, path in zip(context, context_paths)
        )
        target_frames = tuple(make_frame(entry, path) for entry, path in zip(target, target_paths))
        if self.pose_scale_policy == "orbit_radius":
            normalize_spherical_pose_scale(context_frames + target_frames)
        return BenchmarkSceneRecord(
            dataset_type=self.dataset_type,
            scene_id=scene_id,
            original_scene_id=str(manifest.get("original_scene_id", scene_id)),
            manifest_path=manifest_path,
            context_frame_names=context_names,
            context_source_indices=tuple(int(entry["index"]) for entry in context),
            target_frame_names=target_names,
            target_source_indices=tuple(int(entry["index"]) for entry in target),
            base_frame_name=base_name,
            clip_view_count=int(manifest["num_source_frames"]),
            context_yaw_degrees=context_yaw,
            target_yaw_degrees=target_yaw,
            groups=groups,
            context_frames=context_frames,
            target_frames=target_frames,
        )

    @staticmethod
    def _validate_protocol(
        scene_id,
        groups,
        context_names,
        target_names,
        base_name,
    ):
        """Validate membership without assuming a source or camera trajectory."""
        allowed = {
            "source": set(context_names),
            "target_only": set(target_names),
            "target_with_base": set(target_names) | {base_name},
        }
        for split, names in allowed.items():
            for group, members in groups.get(split, {}).items():
                if len(members) != len(set(members)) or not set(members) <= names:
                    raise ValueError(f"{scene_id}: invalid members in {split}/{group}")
        if list(groups.get("source", {}).get("base", ())) != [base_name]:
            raise ValueError(f"{scene_id}: source/base must identify the context base")


__all__ = [
    "BENCHMARK_SOURCE_GROUP_NAMES",
    "BENCHMARK_TARGET_GROUP_NAMES",
    "BenchmarkSceneRecord",
    "BenchmarkPreprocessor",
]

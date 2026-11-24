"""Training Dataset entry points: scene discovery, filtering and view sampling.

RGB/depth/camera processing is shared with evaluation through dataset_basic.
Existing public class names remain compatible with experiment configurations.
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any
import torch
from .dataset_preprocess import DATASET_PREPROCESSORS, build_dataset_preprocessor
from .frustum_depth2voxel_dataset_basic import (
    FrustumDepth2VoxelDatasetBasic,
    FrustumDepth2Voxel2KDatasetBasic,
    FrustumDepth2Voxel4KDatasetBasic,
)


class FrustumDepth2VoxelDataset(FrustumDepth2VoxelDatasetBasic):
    """Discover training scenes and feed selected views to the shared core."""

    DATASET_TYPES = tuple(DATASET_PREPROCESSORS)
    _build_preprocessor = staticmethod(build_dataset_preprocessor)

    def __init__(
        self,
        *args,
        resplat_eval_views_root=None,
        training_benchmark_manifest=None,
        **kwargs,
    ):
        self.resplat_eval_views_root = (
            None
            if resplat_eval_views_root is None
            else Path(resplat_eval_views_root).expanduser().resolve()
        )
        self.benchmark_manifests = (
            []
            if self.resplat_eval_views_root is None
            else sorted(self.resplat_eval_views_root.glob("*/evaluation_manifest.json"))
        )
        self.training_benchmark_manifest = (
            None
            if training_benchmark_manifest is None
            else Path(training_benchmark_manifest).expanduser().resolve()
        )
        super().__init__(*args, **kwargs)

    def _initialize_instances(self, max_scenes, allow_empty_instances):
        self.instances: list[dict[str, Any]] = []
        seen: set[tuple[str, str]] = set()
        for root_index, root in enumerate(self.roots):
            root_types = (
                (self.root_dataset_types[root_index],)
                if self.root_dataset_types is not None
                else self.dataset_types
            )
            for dataset_type in root_types:
                for path in self.preprocessors[dataset_type].discover(root):
                    key = (dataset_type, str(path))
                    if key not in seen:
                        self.instances.append({"type": dataset_type, "path": path})
                        seen.add(key)
        for path in self.extra_scene_paths:
            if not (path / "transforms.json").is_file():
                raise RuntimeError(f"extra scene has no transforms.json: {path}")
            key = (self.extra_scene_dataset_type, str(path))
            if key not in seen:
                self.instances.append({"type": self.extra_scene_dataset_type, "path": path})
                seen.add(key)
        self.instances.sort(key=lambda item: (item["type"], str(item["path"])))
        if self.min_image_short_side > 0:
            eligible = []
            rejected = []
            for item in self.instances:
                size = self.preprocessors[item["type"]].probe_image_size(item["path"])
                if size is not None and min(size) >= self.min_image_short_side:
                    eligible.append(item)
                else:
                    rejected.append((item, size))
            self.instances = eligible
            print(
                f"[FrustumDepth2VoxelDataset] image-size filter: min_short_side={self.min_image_short_side}, kept={len(eligible)}, rejected={len(rejected)}"
            )
            for item, size in rejected[:10]:
                print(f"  - rejected type={item['type']} size={size} path={item['path']}")
        if self.scene_path_contains:
            self.instances = [
                item
                for item in self.instances
                if any((token in str(item["path"]) for token in self.scene_path_contains))
            ]
        if self.exclude_scene_paths:
            before = len(self.instances)
            excluded = set(self.exclude_scene_paths)
            self.instances = [
                item
                for item in self.instances
                if str(Path(item["path"]).expanduser().resolve()) not in excluded
            ]
            removed = before - len(self.instances)
            if removed:
                print(f"[FrustumDepth2VoxelDataset] excluded bad scene paths: removed={removed}")
        online_types = {"resplat", "pi3x", "da3"}
        if any(
            (
                preprocessor.view_depth_source in online_types
                for preprocessor in self.preprocessors.values()
            )
        ):
            before = len(self.instances)
            compatible_instances = []
            rejected_rotate_clockwise = []
            rejected_unavailable = []
            for item in self.instances:
                preprocessor = self.preprocessors[item["type"]]
                if preprocessor.view_depth_source not in {"resplat"}:
                    compatible_instances.append(item)
                    continue
                if preprocessor.resplat_compatible_without_scan:
                    compatible_instances.append(item)
                    continue
                try:
                    scene_frames, _ = preprocessor.read_scene(item["path"])
                except (OSError, FileNotFoundError):
                    rejected_unavailable.append(item)
                    continue
                if any((bool(frame.get("rotate_clockwise", False)) for frame in scene_frames)):
                    rejected_rotate_clockwise.append(item)
                else:
                    compatible_instances.append(item)
            self.instances = compatible_instances
            removed = before - len(self.instances)
            if removed:
                print(
                    "[FrustumDepth2VoxelDataset] filtered rotate_clockwise scenes for depth_source=resplat: removed={removed}"
                )
                for item in rejected_rotate_clockwise[:10]:
                    print(f"  - rejected rotate_clockwise path={item['path']}")
            if rejected_unavailable:
                print(
                    f"[FrustumDepth2VoxelDataset] filtered unavailable scenes for depth_source=resplat: removed={len(rejected_unavailable)}"
                )
        if max_scenes > 0:
            self.instances = self.instances[: int(max_scenes)]
        if self.training_benchmark_manifest is not None:
            with self.training_benchmark_manifest.open("r", encoding="utf-8") as file:
                training_manifest = json.load(file)
            source = Path(training_manifest["source"]).expanduser().resolve()
            self.instances = [
                {
                    "type": "dl3dv_selected",
                    "path": source,
                    "training_benchmark_manifest": self.training_benchmark_manifest,
                }
            ]
        if not self.instances and (not allow_empty_instances):
            raise RuntimeError(
                f"No {self.dataset_types} mini-scenes found under {[str(root) for root in self.roots]}"
            )
        if self.estimate_loads:
            self.loads = [
                self.preprocessors[item["type"]].estimate_load(
                    item["path"], self.preprocessors[item["type"]].view_max_views
                )
                for item in self.instances
            ]
        else:
            self.loads = [
                max(int(self.preprocessors[item["type"]].view_max_views), 1)
                for item in self.instances
            ]
        print(
            f"[FrustumDepth2VoxelDataset] datasets={self.dataset_types}, root_dataset_types={self.root_dataset_types}, mini_scenes={len(self.instances)}, depth_sources={sorted({p.view_depth_source for p in self.preprocessors.values()})}"
        )

    def __getitem__(self, index):
        index = int(index) % len(self.instances)
        instance = self.instances[index]
        if "training_benchmark_manifest" in instance:
            return self._read_benchmark_manifest(
                instance["training_benchmark_manifest"], context_as_target=True
            )
        return self.read_instance(instance)

    def get_deterministic_item(self, index, seed=0):
        """Read manifest context views, or fall back to a path-stable clip."""
        index = int(index) % len(self.instances)
        instance = self.instances[index]
        if self.resplat_eval_views_root is not None:
            manifest_path = (
                self.resplat_eval_views_root
                / Path(instance["path"]).name
                / "evaluation_manifest.json"
            )
            if manifest_path.is_file():
                with manifest_path.open("r", encoding="utf-8") as file:
                    manifest = json.load(file)
                context = manifest.get("context", [])
                if len(context) < 2:
                    raise RuntimeError(
                        f"Evaluation requires at least 2 context views in {manifest_path}, got {len(context)}"
                    )
                return self.read_instance(
                    instance,
                    fixed_context_frame_ids=[Path(entry["filename"]).stem for entry in context],
                    fixed_context_source_indices=[int(entry["index"]) for entry in context],
                    fixed_clip_view_count=max((int(entry["index"]) for entry in context)) + 1,
                )
        path_digest = hashlib.sha256(str(instance["path"]).encode("utf-8")).digest()
        path_seed = int.from_bytes(path_digest[:8], "little", signed=False)
        generator = torch.Generator(device="cpu")
        generator.manual_seed((int(seed) + path_seed) % (2**63 - 1))
        return self.read_instance(instance, clip_generator=generator)

    def get_benchmark_item(self, index):
        """Build one held-out sample from explicit context/target manifest views."""
        return self._read_benchmark_manifest(
            self.benchmark_manifests[int(index)], context_as_target=False
        )

    def _read_benchmark_manifest(self, manifest_path, *, context_as_target):
        """Read exact manifest cameras for evaluation or single-scene overfitting.

        ``context_as_target=True`` makes the same explicit context cameras serve
        as both reconstruction input and render supervision.  This is useful for
        a controlled overfit test and deliberately does not sample replacement
        target views from the source sequence.
        """
        manifest_path = Path(manifest_path)
        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
        context = manifest["context"]
        target = context if context_as_target else manifest["target"]
        if len(context) < 2:
            raise RuntimeError(
                f"Evaluation requires at least 2 context views in {manifest_path}, got {len(context)}"
            )
        source = Path(manifest["source"]).expanduser().resolve()
        benchmark_scene = manifest_path.parent
        base_frame = manifest.get("base_frame")
        source_view_count = int(
            manifest.get(
                "num_source_frames",
                max((int(entry["index"]) for entry in context + target)) + 1,
            )
        )
        benchmark_dataset_type = "dl3dv_selected" if base_frame is not None else "dl3dv"
        return self.read_instance(
            {"type": benchmark_dataset_type, "path": source},
            fixed_context_frame_ids=[Path(entry["filename"]).stem for entry in context],
            fixed_context_image_paths=[
                benchmark_scene / "context" / entry["filename"] for entry in context
            ],
            fixed_context_source_indices=[int(entry["index"]) for entry in context],
            fixed_target_frame_ids=[Path(entry["filename"]).stem for entry in target],
            fixed_target_image_paths=[
                benchmark_scene / ("context" if context_as_target else "target") / entry["filename"]
                for entry in target
            ],
            fixed_base_frame_id=Path(base_frame).stem if base_frame is not None else None,
            fixed_clip_view_count=source_view_count,
        )


class FrustumDepth2Voxel2KDataset(FrustumDepth2Voxel2KDatasetBasic, FrustumDepth2VoxelDataset):
    """Training scenes with aligned 960P/2K RGB."""


class FrustumDepth2Voxel4KDataset(FrustumDepth2Voxel4KDatasetBasic, FrustumDepth2Voxel2KDataset):
    """Training scenes with aligned 960P/2K/4K RGB."""

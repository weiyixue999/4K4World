"""Checkpoint helpers shared by training and standalone evaluation."""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Mapping
from typing import Any

import torch

from .dist_utils import read_file_dist


_STEP_PATTERN = re.compile(r"_step(\d+)\.pt$")


def checkpoint_path(
    load_dir: str | os.PathLike,
    model_name: str,
    step: int,
    *,
    ema_rate: float | str | None = None,
) -> str:
    suffix = "" if ema_rate is None else f"_ema{ema_rate}"
    return os.path.join(
        os.fspath(load_dir),
        "ckpts",
        f"{model_name}{suffix}_step{int(step):07d}.pt",
    )


def resolve_model_checkpoint_step(
    load_dir: str | os.PathLike,
    model_names: list[str] | tuple[str, ...],
    requested_step: int | str,
) -> int:
    """Resolve ``latest`` to the newest step shared by all required models."""
    if str(requested_step).lower() != "latest":
        return int(requested_step)

    common_steps: set[int] | None = None
    for model_name in model_names:
        paths = glob.glob(os.path.join(os.fspath(load_dir), "ckpts", f"{model_name}_step*.pt"))
        steps = set()
        for path in paths:
            match = _STEP_PATTERN.search(path)
            if match is not None:
                steps.add(int(match.group(1)))
        common_steps = steps if common_steps is None else common_steps.intersection(steps)
    if not common_steps:
        # Some experiments introduce a model marked
        # allow_missing_checkpoint after training has started. The caller may
        # not know that class attribute until models are constructed, so use a
        # completed misc checkpoint as a fallback; per-model loading still
        # validates every required file afterwards.
        misc_paths = glob.glob(os.path.join(os.fspath(load_dir), "ckpts", "misc_step*.pt"))
        misc_steps = set()
        for path in misc_paths:
            match = _STEP_PATTERN.search(path)
            if match is not None:
                misc_steps.add(int(match.group(1)))
        if misc_steps:
            return max(misc_steps)
        raise FileNotFoundError(
            f"No common model or completed misc checkpoint for {list(model_names)} "
            f"under {os.path.join(os.fspath(load_dir), 'ckpts')}"
        )
    return max(common_steps)


def load_model_checkpoints(
    models: Mapping[str, torch.nn.Module],
    load_dir: str | os.PathLike,
    step: int,
    *,
    map_location: Any,
    strict: bool = True,
    ema_rate: float | str | None = None,
) -> tuple[dict[str, dict[str, torch.Tensor]], list[str], list[str]]:
    """Load only per-model state dicts, never optimizer or sampler state.

    Returns the loaded state dictionaries together with model names whose
    checkpoints were explicitly optional and models which reported an internal
    checkpoint-shape migration.
    """
    state_dicts: dict[str, dict[str, torch.Tensor]] = {}
    skipped: list[str] = []
    migrated: list[str] = []
    for name, model in models.items():
        path = checkpoint_path(load_dir, name, step, ema_rate=ema_rate)
        if not os.path.isfile(path):
            if ema_rate is None and bool(getattr(model, "allow_missing_checkpoint", False)):
                skipped.append(name)
                continue
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
        state_dict = torch.load(
            read_file_dist(path),
            map_location=map_location,
            weights_only=True,
        )
        model.load_state_dict(state_dict, strict=strict)
        state_dicts[name] = state_dict
        if bool(getattr(model, "checkpoint_shape_migrated", False)):
            migrated.append(name)
    return state_dicts, skipped, migrated


__all__ = [
    "checkpoint_path",
    "load_model_checkpoints",
    "resolve_model_checkpoint_step",
]

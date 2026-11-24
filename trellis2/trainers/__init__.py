"""Public release entry points."""

import importlib

_ENTRIES = {
    "FrustumDepth2VoxelTrainerv2": "frustum.frustum_depth2voxel_trainer_v2",
    "Gaussian2KRefinerTrainer": "frustum.gaussian_2k_refiner_trainer",
    "Gaussian4KRefinerTrainer": "frustum.gaussian_4k_refiner_trainer",
    "GaussianErrorRefinerTrainer4K": "frustum.gaussian_4k_error_refiner_trainer",
}
__all__ = list(_ENTRIES)


def __getattr__(name):
    if name not in _ENTRIES:
        raise AttributeError(name)
    value = getattr(importlib.import_module("." + _ENTRIES[name], __name__), name)
    globals()[name] = value
    return value

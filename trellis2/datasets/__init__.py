"""Public release entry points."""

import importlib

_ENTRIES = {
    "FrustumDepth2VoxelDataset": "frustumGS.frustum_depth2voxel_dataset",
    "FrustumDepth2Voxel2KDataset": "frustumGS.frustum_depth2voxel_dataset",
    "FrustumDepth2Voxel4KDataset": "frustumGS.frustum_depth2voxel_dataset",
}
__all__ = list(_ENTRIES)


def __getattr__(name):
    if name not in _ENTRIES:
        raise AttributeError(name)
    value = getattr(importlib.import_module("." + _ENTRIES[name], __name__), name)
    globals()[name] = value
    return value

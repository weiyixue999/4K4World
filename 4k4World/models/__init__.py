"""Public release entry points."""

import importlib

_ENTRIES = {
    "MobileNetV3FeatureExtractor": "image_feature",
    "DinoV2MultiLayerFeatureExtractor": "image_feature",
    "MultiResolutionLocalFeatureExtractor": "image_feature",
    "CnnDinoConcatFusion": "single_point_feature_fusion",
    "ContextFeatureResidual": "single_point_feature_fusion",
    "HighResolutionPointFeatureFusion": "single_point_feature_fusion",
    "MeanFeatureFusion": "multiviewfusion",
    "VoxelConditionResidual": "voxel_condition",
    "FrustumGaussianSkipEncoder": "sparse_backbone.frustum_gaussian_skip",
    "FrustumGaussianSkipDecoder": "sparse_backbone.frustum_gaussian_skip",
    "HighResolutionVoxelRefiner": "high_resolution_voxel_lift",
    "HighResolutionGaussianHead": "high_resolution_voxel_lift",
    "GaussianErrorVoxelRefiner": "refiner.gaussian_error_voxel_refiner",
}
__all__ = list(_ENTRIES)


def __getattr__(name):
    if name not in _ENTRIES:
        raise AttributeError(name)
    value = getattr(importlib.import_module("." + _ENTRIES[name], __name__), name)
    globals()[name] = value
    return value

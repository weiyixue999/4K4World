"""Sparse tensors and convolutional operators used by the reconstruction U-Nets."""

import importlib
from . import config

_ENTRIES = {
    "SparseTensor": "basic",
    "VarLenTensor": "basic",
    "varlen_cat": "basic",
    "varlen_unbind": "basic",
    "sparse_cat": "basic",
    "sparse_unbind": "basic",
    "SparseLinear": "linear",
    "SparseConv3d": "conv",
    "SparseInverseConv3d": "conv",
    "SparseLayerNorm": "norm",
    "SparseLayerNorm32": "norm",
    "SparseGroupNorm": "norm",
    "SparseGroupNorm32": "norm",
    "SparseSiLU": "nonlinearity",
    "SparseReLU": "nonlinearity",
    "SparseGELU": "nonlinearity",
    "SparseActivation": "nonlinearity",
    "SparseDownsample": "spatial",
    "SparseUpsample": "spatial",
    "SparseSubdivide": "spatial",
    "SparseSpatial2Channel": "spatial",
    "SparseChannel2Spatial": "spatial",
}
__all__ = list(_ENTRIES)


def __getattr__(name):
    if name not in _ENTRIES:
        raise AttributeError(name)
    value = getattr(importlib.import_module("." + _ENTRIES[name], __name__), name)
    globals()[name] = value
    return value

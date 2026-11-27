"""Runtime settings for the shipped sparse convolution backend."""

import os

CONV = "flex_gemm"
if os.environ.get("SPARSE_CONV_BACKEND", CONV) != CONV:
    raise ValueError("This release supports only the flex_gemm sparse backend")

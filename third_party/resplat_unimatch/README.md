# ReSplat UniMatch

This directory vendors only the UniMatch depth network used by GEN3D's online
depth provider. The source was copied from:

`ReSplat/src/model/encoder/unimatch`

It is imported as the regular Python package `third_party.resplat_unimatch` by
`trellis2/datasets/frustumGS/thirdparty/resplat_depth_provider.py`. The original
MIT license is preserved in `LICENSE`.

The ReSplat checkpoint is intentionally not tracked by Git. Install it at:

`third_party/weights/resplat/resplat-base-dl3dv-512x960-view8-8179ed87.pth`

The expected SHA256 is:

`8179ed879d9f1d88abd2f3374af61ca6ccdfe6121c822f87cdf55ba8cbcfff59`

Use `scripts/install_resplat_depth_checkpoint.sh` to copy and verify a local
checkpoint.

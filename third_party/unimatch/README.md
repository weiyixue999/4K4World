# UniMatch depth network

This directory contains the UniMatch depth implementation used by 4K4World.
It is imported as `third_party.unimatch` by
`4k4World/datasets/frustumGS/thirdparty/unimatch_depth_provider.py`. The
upstream MIT license is preserved in `LICENSE`.

## Download the required checkpoint

The default `--depth-model unimatch` backend requires the checkpoint released in the public [4K4World model repository](https://huggingface.co/WEIYIXUE/4K4World). From the **4K4World repository root**, run:

```bash
hf download WEIYIXUE/4K4World \
  third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth \
  third_party_checkpoints.json \
  --local-dir .
```

Alternatively, [download the checkpoint directly](https://huggingface.co/WEIYIXUE/4K4World/resolve/main/third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth?download=true) and save it at:

```text
third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth
```

No login is required. File size: **896,299,418 bytes** (approximately 896 MB).
SHA256:

```text
8179ed879d9f1d88abd2f3374af61ca6ccdfe6121c822f87cdf55ba8cbcfff59
```

This is the exact checkpoint used by the released 4K4World inference pipeline. It is not an instruction to find a same-named file in the upstream UniMatch or DepthSplat model zoos. The loader supports its full `state_dict` and extracts the `encoder.depth_predictor.*` parameters. The resolution/view-count filename alone does not establish compatibility with another checkpoint.

## Upstream attribution

The local checkpoint is a **byte-identical, renamed copy** of ReSplat's [`resplat-base-dl3dv-512x960-view8-8179ed87.pth`](https://huggingface.co/haofeixu/resplat/resolve/c69ad72a49b8358ac46599cf74468090425ed9c7/resplat-base-dl3dv-512x960-view8-8179ed87.pth) (MIT). Its SHA256 and size match the official upstream file. The runtime extracts only `encoder.depth_predictor.*` from the full ReSplat checkpoint. ReSplat's depth-initialization models build on DepthSplat; the runtime uses UniMatch. Credit belongs to those upstream projects and authors, not to 4K4World as a pretrained depth-model source. See [verified provenance, original download instructions, and upstream licenses](../../support/licenses/THIRD_PARTY_MODELS.md).

---
license: mit
tags:
- 3d-reconstruction
- gaussian-splatting
---
# 4K4World model weights

Pretrained module checkpoints for high-resolution scene reconstruction and optional iterative error refinement.

Inference code, installation instructions, and examples: [4K4World](https://github.com/weiyixue999/4K4World).

## License

Copyright © 2026 the 4K4World authors. **Original 4K4World reconstruction weights** under `weights/reconstruction/` are released under the **[MIT License](LICENSE)**, following the permissive licensing approach used by ReSplat. Retain the copyright and license notice when redistributing these weights.

Third-party assets retain their own licenses. The mirrored ReSplat checkpoint is MIT-licensed with its original attribution preserved. Optional Pi3X weights remain CC BY-NC 4.0; they are not relicensed by this repository. See [third-party model provenance and licenses](THIRD_PARTY_MODELS.md). The source-code license is documented separately in the [code repository](https://github.com/weiyixue999/4K4World#license).

## Download

From the [code checkout](https://github.com/weiyixue999/4K4World), download the configuration and weights together:

```bash
python support/download_weights.py
```

Or use the Hugging Face CLI from the repository root:

```bash
hf download WEIYIXUE/4K4World \
  --include "config.json" "weights/reconstruction/*" "checkpoint_manifest.json" \
  "third_party/weights/unimatch/*" "third_party_checkpoints.json" \
  --local-dir .
```

`config.json` contains the released 4K inference configuration and checkpoint paths. Include it when downloading weights: Hugging Face uses configuration-file requests for its download statistics; individual checkpoint downloads may not be counted.

This repository contains 17 module state dictionaries (approximately 1.12 GB), without training-step suffixes.

The error-refiner checkpoint is the earliest supplied version, originally named `gaussian_error_voxel_refiner_step0011500.pt_`. Its released name is `gaussian_error_voxel_refiner.pt`, and its SHA256 is `d722c725993b83b4c18ce3a53ed82685a71589adbad9b1d707d30dfb47ccd9c2`.

## Third-party models

From the [4K4World code repository](https://github.com/weiyixue999/4K4World), download UniMatch and DA3 for the default setup (DA3 is used if COLMAP fails):

```bash
python support/download_pretrained.py
```

Or select a model / download all:

```bash
python support/download_pretrained.py --models pi3x  # or unimatch / da3
python support/download_pretrained.py --all
```

The script installs files under `third_party/weights/` and skips verified existing downloads. See [model sources and licenses](THIRD_PARTY_MODELS.md).

## Third-party pretrained models and attribution

The default `--depth-model unimatch` backend uses the **depth component of an official [ReSplat](https://github.com/cvg/resplat) checkpoint**, whose depth initialization builds on [DepthSplat](https://github.com/cvg/depthsplat), with the [UniMatch](https://github.com/autonomousvision/unimatch) implementation. Credit belongs to the respective upstream authors.

**Verified original file:** [`resplat-base-dl3dv-512x960-view8-8179ed87.pth`](https://huggingface.co/haofeixu/resplat/resolve/c69ad72a49b8358ac46599cf74468090425ed9c7/resplat-base-dl3dv-512x960-view8-8179ed87.pth). Our `unimatch-dl3dv-512x960-view8.pth` is a renamed, **byte-identical** mirror: SHA256 `8179ed879d9f1d88abd2f3374af61ca6ccdfe6121c822f87cdf55ba8cbcfff59`, size 896,299,418 bytes. No checkpoint bytes were changed. At load time we select only `encoder.depth_predictor.*` from the full ReSplat `state_dict`. The local backend/filename are compatibility names, not a claim that the checkpoint was trained by 4K4World or released under that name by UniMatch.

| Component | Source | Code license | Weight license / release status |
|---|---|---|---|
| ReSplat depth component (DepthSplat / UniMatch lineage) | [ReSplat code](https://github.com/cvg/resplat), [original weights](https://huggingface.co/haofeixu/resplat), [DepthSplat](https://github.com/cvg/depthsplat), [UniMatch](https://github.com/autonomousvision/unimatch) | MIT | **MIT**; byte-identical ReSplat mirror with a local compatibility filename. |
| Pi3X (optional) | [Code](https://github.com/yyfz/Pi3), [weights](https://huggingface.co/yyfz233/Pi3X) | BSD 3-Clause | **CC BY-NC 4.0**; not mirrored here. |
| DA3-LARGE-1.1 (optional) | [Code](https://github.com/ByteDance-Seed/Depth-Anything-3), [weights](https://huggingface.co/depth-anything/DA3-LARGE-1.1) | Apache 2.0 | **Apache 2.0** according to the exact upstream model-card revision linked in the detailed notice; not mirrored here. Other DA3 variants may use different licenses. |

The third-party models are credited to their respective authors and retain their applicable upstream terms; the license for original 4K4World weights does not override those terms. We thank the ReSplat, DepthSplat, UniMatch, Pi3/Pi3X, and Depth Anything 3 authors.

**[Detailed provenance, verified SHA256 hashes, original download commands, and references](THIRD_PARTY_MODELS.md)** · **[Upstream license texts](https://huggingface.co/WEIYIXUE/4K4World/tree/main/licenses)**

The hosted depth checkpoint remains at `third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth` (896,299,418 bytes). Its SHA256 is `8179ed879d9f1d88abd2f3374af61ca6ccdfe6121c822f87cdf55ba8cbcfff59`; metadata are provided in `third_party_checkpoints.json`.

Optimizer states, training data, and optional PI3X/DA3 depth/camera-estimation weights are not included. Obtain those assets separately when required by the selected backend; their respective licenses apply.

Use the inference repository to construct the architectures and load these state dictionaries. A checkpoint alone does not specify the full reconstruction pipeline.

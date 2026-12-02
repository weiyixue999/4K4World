# Third-party pretrained models

4K4World uses third-party pretrained models for depth and camera estimation. These models are credited to their original authors, not presented as models trained by the 4K4World authors. Original 4K4World reconstruction weights use the MIT License; that license does not replace third-party upstream licenses.

## Models and upstream sources

| Component used by 4K4World | Role | Original code / model | Upstream terms |
|---|---|---|---|
| ReSplat depth component, selected as `--depth-model unimatch` | Default multi-view depth estimator | [ReSplat code](https://github.com/cvg/resplat), [original weights](https://huggingface.co/haofeixu/resplat); upstream [DepthSplat](https://github.com/cvg/depthsplat) and [UniMatch](https://github.com/autonomousvision/unimatch) | ReSplat code and weights: MIT; DepthSplat and UniMatch: MIT. Exact checkpoint identity verified below. |
| Pi3X, selected as `--depth-model pi3x` or camera estimator | Optional depth / camera estimation | [Pi3/Pi3X code](https://github.com/yyfz/Pi3), [Pi3X weights](https://huggingface.co/yyfz233/Pi3X) | Code: BSD 3-Clause. **Pi3X weights: CC BY-NC 4.0**, not the code license. |
| Depth Anything 3, `DA3-LARGE-1.1` | Optional depth / camera estimation | [DA3 code](https://github.com/ByteDance-Seed/Depth-Anything-3), [exact model](https://huggingface.co/depth-anything/DA3-LARGE-1.1) | Code: Apache 2.0. The exact `DA3-LARGE-1.1` model card at the revision below declares **Apache 2.0**. Other DA3 variants may have different terms. |

Upstream license texts are included under `support/licenses/`. Attribution here does not imply endorsement by any upstream author.

## Verified ReSplat / DepthSplat / UniMatch provenance

The checkpoint shipped under the local name `unimatch-dl3dv-512x960-view8.pth` is a **byte-identical, renamed copy of the official ReSplat checkpoint** `resplat-base-dl3dv-512x960-view8-8179ed87.pth`. Both its SHA256 and file size match the upstream Hugging Face LFS metadata. The local backend name `unimatch` describes the depth-model interface; it is not the original checkpoint's project or model-zoo name.

- Original authors/project: [ReSplat](https://github.com/cvg/resplat), by Haofei Xu, Daniel Barath, Andreas Geiger, and Marc Pollefeys.
- Original model repository: [haofeixu/resplat](https://huggingface.co/haofeixu/resplat).
- Verified upstream revision: `c69ad72a49b8358ac46599cf74468090425ed9c7`.
- Original file: `resplat-base-dl3dv-512x960-view8-8179ed87.pth`.
- [Original download](https://huggingface.co/haofeixu/resplat/resolve/c69ad72a49b8358ac46599cf74468090425ed9c7/resplat-base-dl3dv-512x960-view8-8179ed87.pth).
- Local mirrored path: `third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth`.
- SHA256: `8179ed879d9f1d88abd2f3374af61ca6ccdfe6121c822f87cdf55ba8cbcfff59`.
- Size: 896,299,418 bytes.
- Changes: **filename only; checkpoint bytes unchanged**. At load time we select the `encoder.depth_predictor.*` tensors from the full ReSplat `state_dict`; the other model parameters are not used by this depth provider.
- License: **MIT**, as declared by the [official ReSplat model card](https://huggingface.co/haofeixu/resplat/blob/c69ad72a49b8358ac46599cf74468090425ed9c7/README.md) and [source license](https://github.com/cvg/resplat/blob/main/LICENSE). The copyright and license are reproduced in `support/licenses/ReSplat-MIT.txt`.

The [ReSplat model zoo](https://github.com/cvg/resplat/blob/main/MODEL_ZOO.md) explains that its depth-initialization models are fine-tuned from pretrained **DepthSplat** models, with log-depth sampling. We therefore acknowledge **ReSplat as the direct checkpoint source**, and **DepthSplat and UniMatch as upstream depth-model/implementation work**. This file is not an original 4K4World-trained depth model, nor a byte-identical copy of a separately published DepthSplat checkpoint.

To download directly from the original authors while keeping our expected local filename:

```bash
hf download haofeixu/resplat resplat-base-dl3dv-512x960-view8-8179ed87.pth \
  --revision c69ad72a49b8358ac46599cf74468090425ed9c7 \
  --local-dir third_party/weights/unimatch
mv third_party/weights/unimatch/resplat-base-dl3dv-512x960-view8-8179ed87.pth \
  third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth
```

## Verified optional checkpoint identities

The following local files were checked against SHA256 values published by the official Hugging Face repositories. They are **not hosted in this 4K4World model repository**; download them from their original authors.

### Pi3X

- Upstream: `yyfz233/Pi3X`, revision `bb1deea4d7423de5b30691739cb451a3f57dc1d5`
- Upstream file: `model.safetensors`
- Local file: `third_party/weights/pi3x/pi3x_model.safetensors` (renamed only; byte-identical)
- SHA256: `69972d6e1c4492cb4d737a84fe940e357087d81c52f5c9b7c160b49c1f41669a`
- Size: 5,440,325,620 bytes
- [Model card and license](https://huggingface.co/yyfz233/Pi3X/blob/bb1deea4d7423de5b30691739cb451a3f57dc1d5/README.md)

From the 4K4World code repository root:

```bash
hf download yyfz233/Pi3X model.safetensors \
  --revision bb1deea4d7423de5b30691739cb451a3f57dc1d5 \
  --local-dir third_party/weights/pi3x
mv third_party/weights/pi3x/model.safetensors \
  third_party/weights/pi3x/pi3x_model.safetensors
```

### Depth Anything 3

- Upstream: `depth-anything/DA3-LARGE-1.1`, revision `0e109ae307c5982f319a67cf6f9f99ccdc0ec97c`
- Upstream file: `model.safetensors`
- Local directory: `third_party/weights/da3/DA3-LARGE-1.1`
- SHA256: `739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64`
- Size: 1,643,843,860 bytes
- [Exact model card and declared license](https://huggingface.co/depth-anything/DA3-LARGE-1.1/blob/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c/README.md)

```bash
hf download depth-anything/DA3-LARGE-1.1 config.json model.safetensors \
  --revision 0e109ae307c5982f319a67cf6f9f99ccdc0ec97c \
  --local-dir third_party/weights/da3/DA3-LARGE-1.1
```

## Acknowledgments and references

Please credit the upstream works when using the corresponding models, in addition to 4K4World:

- Haofei Xu, Daniel Barath, Andreas Geiger, and Marc Pollefeys, [ReSplat: Learning Recurrent Gaussian Splatting](https://github.com/cvg/resplat), ECCV 2026.
- Haofei Xu et al., [DepthSplat: Connecting Gaussian Splatting and Depth](https://arxiv.org/abs/2410.13862), CVPR 2025.
- Haofei Xu et al., [Unifying Flow, Stereo and Depth Estimation](https://arxiv.org/abs/2211.05783), CVPR 2023 (UniMatch).
- Yifan Wang et al., [π³: Permutation-Equivariant Visual Geometry Learning](https://arxiv.org/abs/2507.13347), including the Pi3X model release.
- Haotong Lin et al., [Depth Anything 3: Recovering the Visual Space from Any Views](https://arxiv.org/abs/2511.10647).

Other vendored dependencies, including DINOv2, TRELLIS, and Gaussian splatting utilities, retain their original notices in the code repository; see [third-party notices](https://github.com/weiyixue999/4K4World/blob/main/support/licenses/THIRD_PARTY_NOTICES.md).

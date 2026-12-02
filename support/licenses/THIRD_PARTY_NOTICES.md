# Third party notices

Original 4K4World source code is licensed under CC BY-NC 4.0; see [LICENSE](../../LICENSE). Original 4K4World reconstruction weights are licensed under MIT; see [WEIGHTS_LICENSE](../../WEIGHTS_LICENSE). Third-party components retain their own licenses; the project license does not override rights granted by upstream licensors.

| Component | Included source | Terms |
|---|---|---|
| TRELLIS sparse tensor and U-Net infrastructure | `4k4World/modules/`, sparse backbone utilities | Microsoft MIT license, copied in `support/licenses/TRELLIS.txt` |
| Gaussian representation utilities | `4k4World/representations/frustumgs/` | Original Inria/Graphdeco notices retained; research/noncommercial terms in `support/licenses/GaussianSplatting.txt` |
| UniMatch | `third_party/unimatch/` | Upstream MIT license retained |
| PI3X | `third_party/pi3x/` | Upstream BSD-style license retained |
| Depth Anything 3 | `third_party/depth_anything_3/` | Upstream Apache 2.0 license retained; pretrained weights retain their own terms |
| DINOv2 | `third_party/dinov2/` | Upstream license files retained |

Retain these notices when distributing the code or model assets. Example images remain subject to their source datasets' terms.

## Pretrained model provenance

See [third-party pretrained models](THIRD_PARTY_MODELS.md) for verified ReSplat checkpoint provenance and DepthSplat/UniMatch attribution, verified Pi3X and DA3 checkpoint identities, download commands, and upstream license texts. Pi3X weights are CC BY-NC 4.0 even though its code is BSD 3-Clause. DA3-LARGE-1.1 uses the terms of its exact upstream model card; do not infer weight licenses from source-code licenses.

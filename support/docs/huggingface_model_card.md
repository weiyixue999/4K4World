---
license: cc-by-nc-4.0
tags:
- 3d-reconstruction
- gaussian-splatting
---
# 4K4World model weights

Pretrained module checkpoints for high-resolution scene reconstruction and optional iterative error refinement.

Inference code, installation instructions, and examples: [4K4World](https://github.com/weiyixue999/4K4World).

## License

Copyright © 2026 the 4K4World authors. Original 4K4World code and model weights are licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). Non-commercial use is permitted with attribution; commercial use is not permitted under this license. See [LICENSE](LICENSE). Third-party components retain their respective licenses.

## Download

Run from the inference repository root:

```bash
hf download WEIYIXUE/4K4World \
  --include "weights/reconstruction/*" "checkpoint_manifest.json" \
  --local-dir .
```

This repository contains 17 module state dictionaries (approximately 1.12 GB), without training-step suffixes. Their paths match the inference configurations. SHA256 checksums are provided in `checkpoint_manifest.json`.

The error-refiner checkpoint is the earliest supplied version, originally named `gaussian_error_voxel_refiner_step0011500.pt_`. Its released name is `gaussian_error_voxel_refiner.pt`, and its SHA256 is `d722c725993b83b4c18ce3a53ed82685a71589adbad9b1d707d30dfb47ccd9c2`.

Optimizer states, training data, and third-party depth/camera-estimation weights are not included. Obtain UniMatch, PI3X, and DA3 assets separately when required by the selected backend; their respective licenses apply.

Use the inference repository to construct the architectures and load these state dictionaries. A checkpoint alone does not specify the full reconstruction pipeline.

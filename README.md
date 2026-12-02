<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="support/assets/wordmark-dark.svg">
    <img src="support/assets/wordmark-light.svg" alt="4K4World" width="440">
  </picture>
</h1>

### Photorealistic Feed-Forward 3D Gaussian Splatting at 4K Resolution

[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B)](https://weiyixue999.github.io/4K4World.github.io/4k4world.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-2563EB)](https://weiyixue999.github.io/4K4World.github.io/)
[![Weights](https://img.shields.io/badge/Hugging_Face-Weights-FFD21E)](https://huggingface.co/WEIYIXUE/4K4World)

[Weiyi Xue](https://weiyixue999.github.io/)<sup>1</sup> · Jialiang Chen<sup>1</sup> · [Jiahao Lu](https://github.com/jiah-cloud)<sup>1</sup> · [Yuanhao Su](https://yharoldsu0627.github.io)<sup>1</sup> · [Siqi Li](https://lisiqi-eng.github.io)<sup>1</sup> · Yuluo Liu<sup>1</sup> · [Yiheng Zhang](https://graphic-kiliani.github.io/homepage/)<sup>1</sup><br>
Wenhao Hong<sup>2</sup> · [Yi Wei](https://weiyithu.github.io/)<sup>2</sup> · Siwei Liu<sup>2</sup> · [Sirui Han](https://siruihan2024.github.io/)<sup>1</sup> · [Haiping Wang](https://hpwang-whu.github.io/)<sup>1,†</sup> · [Yuan Liu](https://liuyuan-pal.github.io/)<sup>1,†</sup>

<sup>1</sup> The Hong Kong University of Science and Technology<br>
<sup>2</sup> 2012 Laboratories, Huawei Technologies Co., Ltd.<br>
<sup>†</sup> Corresponding authors: Haiping Wang and Yuan Liu.

![4K4World teaser: reconstruction details and benchmark comparisons](support/assets/teaser.webp)

</div>

## TODO

- [x] Expand the frustum to support reconstruction over a wider field of view.
- [ ] Support any trajectory.
- [ ] Optimize the code and pipeline for faster inference.
- [ ] Release the staged training code and reproducible training configurations.
- [x] Add a dedicated CUDA implementation for the error-refinement attribution path.
- [x] Release the inference code and model weights.

4K4World reconstructs high-resolution, front-facing scenes from 3–9 input images, with five views preferred.

## Let's Create Your Own 3D Photo!

Capture **3–9 images (5 preferred)** to reconstruct a front-facing scene. We recommend camera optical-axis yaw angles between `-35°` and `+35°` relative to the central base view, with a total camera-yaw span of **less than 70°**.

![Five-view capture guidance](support/assets/capture_guide.svg)

The camera path may follow a circular or elliptical arc, and the cameras only need to point approximately toward the same subject.

> For better results, we recommend 16:9 landscape input images.
> Although trained on landscape images, the model also works well with other aspect ratios. See the phone-captured examples: [1](examples/phone_captured_1), [2](examples/phone_captured_2), and [3](examples/phone_captured_3).

> **Input limitation:** Off-center-cropped images are not supported in either posed or unposed mode. Please use original, uncropped images or images cropped around the original image center.

## Expand FoV

Choose wider reconstruction coverage with `--fov-mode`. **Three-base merging
(`three-base`) is enabled by default, with refinement iterations defaulting to 0.** Use `--fov-mode none` for the original
single-frustum behavior. Input images and output rendering FoV stay unchanged.

![Three ways to extend reconstruction coverage](support/assets/expand-fov.svg)

| Mode | How it works | Inference runs | Time (`iter=0`) |
|---|---|---:|---:|
| `expand` | Extend the original grid in width and height, preserving cell geometry and depth planes. By default, this gives `1920 × 1024 × 402` from `960 × 512 × 402`. Padding is aligned to multiples of four cells. | 1 | ~2.08 s |
| `folded` | Hinge a perspective facet onto each side of the original frustum. The three connected facets form one `2880 × 512 × 402` sparse grid. | 1 | ~1.90 s |
| `three-base` (default) | Infer from the middle and two endpoint views, using all input images each time. Keep the middle Gaussians, then add left Gaussians outside the middle frustum, then right Gaussians outside both earlier frusta. | 3 | ~4.8 s |

```bash
# Three folded facets
python infer.py --input /path/to/images --output outputs/folded --fov-mode folded

# Extend the planar grid by 2x in width and height
python infer.py --input /path/to/images --output outputs/expanded --fov-mode expand

# Default: merge three bases; refinement iterations default to 0 to maintain feed-forward reconstruction efficiency.
python infer.py --input /path/to/images --output outputs/three_base
```

`iter=2` adds approximately 1.4 s to the times above. In `three-base` mode, refinement applies only to the middle base; the two auxiliary bases always use `iter=0`.

## Environment and weights

The validated setup uses Python 3.10, PyTorch 2.6 with CUDA 12.4, and a CUDA-capable NVIDIA GPU. The installer creates the `4k4world` Conda environment and installs the sparse-convolution and Gaussian-rasterization dependencies:

```bash
bash support/environment/install_4k_environment.sh
conda activate 4k4world
python -m pip install -e . --no-deps
python support/environment/verify_4k_environment.py
```

Alternatively, reproduce the environment from `support/environment/environment-4k.yml` and `support/environment/requirements-4k.txt`.

The **4K4World model weights** are hosted on [Hugging Face](https://huggingface.co/WEIYIXUE/4K4World).

```bash
hf download WEIYIXUE/4K4World \
  --include "weights/reconstruction/*" "checkpoint_manifest.json" \
  "third_party/weights/unimatch/*" "third_party_checkpoints.json" \
  --local-dir .
```

The download contains 17 module checkpoints (approximately 1.12 GB), covering the base model, 2K/4K lifting models, and error refiner.

### UniMatch depth checkpoint (required by default)

The command above also downloads the UniMatch checkpoint used by the default `--depth-model unimatch` backend. If you already downloaded the reconstruction weights, run:

```bash
hf download WEIYIXUE/4K4World \
  third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth \
  third_party_checkpoints.json \
  --local-dir .
```

Run from the repository root. The expected path is:

```text
third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth
```

[Direct download](https://huggingface.co/WEIYIXUE/4K4World/resolve/main/third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth?download=true) · 896,299,418 bytes (approximately 896 MB).

The default depth checkpoint is a **byte-identical, renamed copy of the official ReSplat checkpoint** `resplat-base-dl3dv-512x960-view8-8179ed87.pth` (MIT), used through our UniMatch depth backend. Its depth-model lineage includes DepthSplat and UniMatch. See [third-party model provenance and licenses](support/licenses/THIRD_PARTY_MODELS.md) for credits, verified Pi3X/DA3 checkpoint identities, original download commands, and the distinction between code and weight licenses.

### Download third-party depth and camera models

Use the downloader after setting up the environment:

```bash
# Default setup: UniMatch depth + DA3 for the COLMAP fallback
python support/download_pretrained.py

# Only the model(s) you need
python support/download_pretrained.py --models da3
python support/download_pretrained.py --models pi3x
python support/download_pretrained.py --models unimatch da3

# All supported models
python support/download_pretrained.py --all
```

| Inference configuration | Required third-party downloads |
|---|---|
| Default `--depth-model unimatch --pose-model colmap` | `unimatch da3` (DA3 is used if COLMAP fails) |
| `--depth-model da3 --pose-model da3` | `da3` |
| `--depth-model pi3x --pose-model pi3x` | `pi3x` |
| Posed input with `--depth-model unimatch` | `unimatch` |

When mixing depth and pose backends, download both selected models; COLMAP's fallback additionally requires DA3. COLMAP itself has no neural checkpoint to download.

The script downloads pinned versions from the original authors, checks each file before installing it, and skips valid existing files. It automatically uses the paths expected by inference:

```text
third_party/weights/unimatch/unimatch-dl3dv-512x960-view8.pth
third_party/weights/da3/DA3-LARGE-1.1/config.json
third_party/weights/da3/DA3-LARGE-1.1/model.safetensors
third_party/weights/pi3x/pi3x_model.safetensors
```

Use `--dry-run` to preview the selection, or `--root /path/to/4K4World` to choose another checkout. The default root is the checkout containing the script. If running outside the project environment, install its download dependency with `python -m pip install huggingface_hub`.

These are third-party models; the 4K4World reconstruction weights are downloaded separately using the command above. Original download links and applicable licenses are listed in [third-party model provenance](support/licenses/THIRD_PARTY_MODELS.md).

## Unposed input

Use this mode when only input images are available. Camera poses and intrinsics are estimated automatically. We recommend 3–9 views, with five views preferred.

```bash
python infer.py \
  --input /path/to/images \
  --output outputs/example
```

The default settings are:

- camera estimation: `colmap`;
- depth estimation: `unimatch`;
- refinement iterations: `0` for all modes; use `--iterations 2` to enable refinement;
- base view: the median optical-axis yaw after pose estimation.
- image mode: `resize` (retain the full image and render at its original aspect ratio).

All may be selected at inference time:

```bash
python infer.py \
  --input /path/to/five_images \
  --output outputs/example \
  --pose-model colmap \
  --depth-model unimatch \
  --iterations 2 \
  --base /path/to/five_images/center.jpg
```

`--pose-model` accepts `colmap`, `da3`, or `pi3x`. By default, COLMAP is tried first; if it fails or cannot register every input image, DA3 estimates cameras for all images instead. The actual estimator is reported in the terminal log. Explicitly selecting DA3 or PI3X uses that estimator directly. `--depth-model` accepts `unimatch`, `da3`, or `pi3x`. `--base` is optional and may be an absolute path or filename. Without it, the trajectory-middle view is selected from the estimated camera optical-axis yaw.

### Inference arguments

| Argument | Default | Meaning |
|---|---:|---|
| `--input` | required | Raw image folder, prepared scene, `scene.json`, or directory of prepared scenes |
| `--output` | required | Output directory |
| `--input-mode` | `unposed` | `unposed` estimates cameras from images; `posed` reads `scene.json` |
| `--pose-model` | `colmap` | Camera estimator: COLMAP with automatic DA3 fallback, or directly `da3` / `pi3x` |
| `--depth-model` | `unimatch` | Online depth model: `unimatch`, `da3`, or `pi3x` |
| `--iterations` | `0` | Error-refinement iterations: `0`, `1`, `2`, or `3`; in `three-base` mode, applies only to the middle base, with auxiliary bases fixed at `0` |
| `--base` | automatic | Base-image path or filename; otherwise select the median-yaw camera |
| `--fov-mode` | `three-base` | `none`, `expand`, `folded`, or `three-base`; see [Expand FoV](#expand-fov) |

## Posed input

Use posed mode when calibrated cameras are already available:

```bash
python infer.py \
  --input-mode posed \
  --input examples/posed_horns \
  --output outputs/example
```

A posed scene contains images under `context/` and one `scene.json` file; we recommend 3–9 images, with five preferred. Intrinsics are expressed in pixels at each image's own stored resolution. Every `c2w` is a $4\times4$ camera-to-world matrix in a shared world coordinate system using the **OpenCV camera convention**: +X right, +Y down, and +Z forward. These are camera-to-world poses, not world-to-camera extrinsics. All poses must use the same scale.

```text
posed_scene/
├── context/
│   ├── 00000.jpg
│   ├── 00001.jpg
│   ├── 00002.jpg
│   ├── 00003.jpg
│   └── 00004.jpg
└── scene.json
```

The manifest format is:

```json
{
  "pose_estimator": "provided",
  "pose_convention": "opencv_c2w",
  "frames": {
    "context/00000.jpg": {
      "width": 3840,
      "height": 2160,
      "intrinsics": {"fx": 2100.0, "fy": 2100.0, "cx": 1920.0, "cy": 1080.0},
      "c2w": [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ],
      "original_filename": "00000.jpg"
    }
  }
}
```

Add one entry under `frames` for each context image.

## Examples

The selected scenes are `posed_horns` and `phone_captured_1` through
`phone_captured_6`.

```bash
# LLFF Horns with provided cameras
python infer.py --input-mode posed --input examples/posed_horns --output outputs/horns_example

# Phone capture: estimate cameras and retain the original rendering aspect ratio
python infer.py --input examples/phone_captured_1 --output outputs/phone_example

# Another scene: estimate cameras from images
python infer.py --input examples/phone_captured_4 --output outputs/scene_4
```

## Outputs

Results are saved directly to `--output`:

```text
output/
├── gaussians.ply
├── interpolation.mp4
└── spiral.mp4
```

`interpolation.mp4` follows the ordered input cameras; `spiral.mp4` orbits the selected base view. Runtime statistics are printed to the terminal. For inputs containing multiple scenes, each scene gets its own subdirectory with this structure.

Use `--skip-video` to omit videos.

## License

Copyright © 2026 the 4K4World authors.

- **Original 4K4World model weights** (`weights/reconstruction/`): [MIT License](WEIGHTS_LICENSE), following the permissive licensing approach used by ReSplat. Retain the copyright and license notice when redistributing the weights.
- **Original 4K4World source code**: [CC BY-NC 4.0](LICENSE).
- **Third-party code and weights**: their respective upstream licenses apply; see [third-party notices](support/licenses/THIRD_PARTY_NOTICES.md) and [model provenance](support/licenses/THIRD_PARTY_MODELS.md). In particular, Pi3X weights remain CC BY-NC 4.0. Example images remain subject to their source datasets' terms.

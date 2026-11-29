<div align="center">

<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="support/assets/wordmark-dark.svg">
    <img src="support/assets/wordmark-light.svg" alt="4K4World" width="440">
  </picture>
</h1>

### Photorealistic Feed-Forward 3D Gaussian Splatting at 4K Resolution

[![Paper](https://img.shields.io/badge/Paper-PDF-B31B1B)](https://github.com/weiyixue999/4K4World.github.io/blob/main/4K4World.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-2563EB)](https://weiyixue999.github.io/4K4World.github.io/)
[![Weights](https://img.shields.io/badge/Hugging_Face-Weights-FFD21E)](https://huggingface.co/WEIYIXUE/4K4World)

Weiyi Xue<sup>1</sup> · Jialiang Chen<sup>1</sup> · Jiahao Lu<sup>1</sup> · Yuanhao Su<sup>1</sup> · Siqi Li<sup>1</sup> · Yuluo Liu<sup>1</sup> · Yiheng Zhang<sup>1</sup><br>
Wenhao Hong<sup>2</sup> · Yi Wei<sup>2</sup> · Siwei Liu<sup>2</sup> · Sirui Han<sup>1</sup> · Haiping Wang<sup>1,†</sup> · Yuan Liu<sup>1,†</sup>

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

## Method

![4K4World framework: frustum voxel construction, resolution lifting, and error-guided refinement](support/assets/framework.png)

We present 4K4World, a framework that reconstructs a 3D Gaussian scene for 4K novel-view rendering from fewer than 10 forward-facing 4K images in approximately 2 seconds. We first fuse multi-view observations in a sparse, non-uniform frustum voxel grid, reducing cross-view redundancy while allocating finer cells nearby and coarser cells farther away. We then progressively incorporate 2K and 4K image features into the fixed grid to update the Gaussian prediction and recover fine detail. Finally, a learned refiner uses differences between renderings and input images to update voxel features and correct the Gaussians. Trained only on DL3DV, 4K4World outperforms feed-forward and per-scene optimization baselines in novel-view synthesis quality across six real and synthetic datasets covering indoor and outdoor scenes.

## Let's Create Your Own 3D Photo!

Capture **3–9 images (5 preferred)** to reconstruct a front-facing scene. We recommend camera optical-axis yaw angles between `-35°` and `+35°` relative to the central base view, with a total camera-yaw span of **less than 70°**.

![Five-view capture guidance](support/assets/capture_guide.svg)

The camera path may follow a circular or elliptical arc, and the cameras only need to point approximately toward the same subject.

> For better results, we recommend 16:9 landscape input images.
> Although trained on landscape images, the model also works well with other aspect ratios. See the phone-captured examples: [1](examples/phone_captured_test_1), [2](examples/phone_captured_test_2), [3](examples/phone_captured_test_3), and [4](examples/phone_captured_test_4).

> **Input limitation:** Off-center-cropped images are not supported in either posed or unposed mode. Please use original, uncropped images or images cropped around the original image center.

## Environment and weights

The validated setup uses Python 3.10, PyTorch 2.6 with CUDA 12.4, and a CUDA-capable NVIDIA GPU. The installer creates the `4k4world` Conda environment and installs the sparse-convolution and Gaussian-rasterization dependencies:

```bash
bash support/environment/install_4k_environment.sh
conda activate 4k4world
python -m pip install -e . --no-deps
python support/environment/verify_4k_environment.py
```

Alternatively, reproduce the environment from `support/environment/environment-4k.yml` and `support/environment/requirements-4k.txt`.

The **4K4World model weights** are hosted on [Hugging Face](https://huggingface.co/WEIYIXUE/4K4World). Repository access may require authentication. Use the checkpoint revision matching this code, and run from the repository root:

```bash
hf download WEIYIXUE/4K4World \
  --include "weights/reconstruction/*" "checkpoint_manifest.json" \
  --local-dir .
```

The download contains 17 module checkpoints (approximately 1.12 GB), covering the base model, 2K/4K lifting models, and error refiner. Filenames match the released configurations and do not include training steps. `checkpoint_manifest.json` provides SHA256 checksums.

Third-party depth and camera-estimation weights are not included in this download and must be placed separately under `third_party/weights/` before using the corresponding backend.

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
- refinement iterations: `2` for 4K (`0` for 2K);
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

`--pose-model` accepts `colmap`, `da3`, or `pi3x`. By default, COLMAP is tried first; if it fails or cannot register every input image, DA3 estimates cameras for all images instead. The actual estimator is recorded in `scene.json` and `inference.json`. Explicitly selecting DA3 or PI3X uses that estimator directly. `--depth-model` accepts `unimatch`, `da3`, or `pi3x`. `--base` is optional and may be an absolute path or filename. Without it, the trajectory-middle view is selected from the estimated camera optical-axis yaw.

### Inference arguments

| Argument | Default | Meaning |
|---|---:|---|
| `--input` | required | Raw image folder, prepared scene, `scene.json`, or directory of prepared scenes |
| `--output` | required | Output directory |
| `--config` | `configs/4k.json` | Model, checkpoint and frustum configuration |
| `--input-mode` | `unposed` | `unposed` estimates cameras from images; `posed` reads `scene.json` |
| `--image-mode` | `resize` | `resize`: retain the full image, stretch for reconstruction and render at the original aspect ratio; `crop`: centered 1.875:1 crop |
| `--pose-model` | `colmap` | Camera estimator: COLMAP with automatic DA3 fallback, or directly `da3` / `pi3x` |
| `--depth-model` | `unimatch` | Online depth model: `unimatch`, `da3`, or `pi3x` |
| `--iterations` | config: 4K `2`, 2K `0` | Error-refinement iterations: `0`, `1`, `2`, or `3`; `three-base` always uses `0`, even if another value is supplied |
| `--base` | automatic | Base-image path or filename; otherwise select the median-yaw camera |
| `--fov-mode` | `three-base` | `none`, `expand`, `folded`, or `three-base`; see [Expand FoV](#expand-fov) |
| `--expand-factor` | `1.5` | Width/height multiplier for `expand` mode |
| `--frames` | `120` | Video frame count; use `240` for a 10-second video at 24 FPS |
| `--fps` | `24` | Video playback frame rate |

## Posed input

Use posed mode when calibrated cameras are already available:

```bash
python infer.py \
  --input-mode posed \
  --input examples/posed_washington_statue \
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

```bash
# Provided cameras
python infer.py --input-mode posed --input examples/posed_washington_statue --output outputs/posed_example

# Estimate cameras from images
python infer.py --input examples/unposed_washington_statue --output outputs/unposed_example

# LLFF Horns with provided cameras
python infer.py --input-mode posed --input examples/posed_horns --output outputs/horns_example

# Garden with provided cameras
python infer.py --input-mode posed --input examples/posed_garden_base87 --output outputs/garden_example

# BlendedMVS: estimate cameras and retain the full image
python infer.py --input examples/unposed_blendedmvs --image-mode resize --output outputs/blendedmvs_example

# Phone capture: retain the full image and its original rendering aspect ratio
python infer.py --input examples/phone_captured_test_1 --image-mode resize --output outputs/phone_example
```

To estimate cameras once and save the same posed format:

```bash
python preprocess.py \
  --images /path/to/images \
  --output /path/to/posed_scene \
  --pose-model colmap
```

## Outputs

Each reconstructed scene contains:

- `gaussians.ply`;
- one rendered image for each input view;
- `interpolation.mp4` following the ordered input cameras;
- `spiral.mp4` around the selected base view;
- an `inference.json` runtime summary.

Use `--skip-video` to omit videos. `--frames 240 --fps 24` samples the same spiral path more densely and plays it over 10 seconds. Camera travel and viewing-angle ranges stay fixed. Encoding size depends on scene content and motion.

## License

Copyright © 2026 the 4K4World authors. Original 4K4World code and model weights are licensed under [Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)](https://creativecommons.org/licenses/by-nc/4.0/). Non-commercial use is permitted with attribution; commercial use is not permitted under this license. See [LICENSE](LICENSE) for the full terms and [third-party notices](support/licenses/THIRD_PARTY_NOTICES.md) for separately licensed components. Example images remain subject to their source datasets' terms.

## Expand FoV

Choose wider reconstruction coverage with `--fov-mode`. **Three-base merging
(`three-base`) is enabled by default, with refinement iterations fixed to 0.** Use `--fov-mode none` for the original
single-frustum behavior. Input images and output rendering FoV stay unchanged.

![Three ways to extend reconstruction coverage](support/assets/expand-fov.svg)

| Mode | How it works | Inference runs |
|---|---|---:|
| `expand` | Extend the original grid in width and height, preserving cell geometry and depth planes. `--expand-factor 2` gives `1920 × 1024 × 402` from `960 × 512 × 402`. Padding is aligned to multiples of four cells. | 1 |
| `folded` | Hinge a perspective facet onto each side of the original frustum. The three connected facets form one `2880 × 512 × 402` sparse grid. | 1 |
| `three-base` (default) | Infer from the middle and two endpoint views, using all input images each time. Keep the middle Gaussians, then add left Gaussians outside the middle frustum, then right Gaussians outside both earlier frusta. | 3 |

```bash
# Three folded facets
python infer.py --input /path/to/images --output outputs/folded --fov-mode folded

# Extend the planar grid by 2x in width and height
python infer.py --input /path/to/images --output outputs/expanded --fov-mode expand --expand-factor 2

# Default: merge three bases; refinement iterations are always 0 to maintain feed-forward reconstruction efficiency.
python infer.py --input /path/to/images --output outputs/three_base
```

`three-base` requires at least three views and selects bases by horizontal
viewing angle; it cannot be combined with `--base`. Gaussian centers are filtered
against each earlier frustum's image bounds and near/far planes, without an
occlusion test. Positions, scales, covariances and directional colors are aligned
to the middle camera before merging. `inference.json` records the mode, effective
iterations and per-base retention counts.
Image pyramids and image features are reused across the three bases. With UniMatch,
views sharing the same depth canvas also reuse the middle-base depth and confidence;
depth values are rescaled to match each base's camera normalization.

These modes use the existing weights. Wider coverage still requires observations
in the input views. Folded mode requires the principal point inside the image,
a facet width divisible by four, and angular coverage that does not wrap behind
the camera. Its seams are geometrically continuous, but the network has not been
trained specifically for folded grids.

The earlier flags remain available as aliases: `--expand_FoV 2`,
`--folded-frustum`, and `--three-base`. Use only one mode selector at a time.

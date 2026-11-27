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

**Five images. A sparse frustum lattice. High-resolution 3D scenes.**

![4K4World teaser: reconstruction details and benchmark comparisons](support/assets/teaser.png)

</div>

## TODO

- [ ] Support substantially wider fields of view, e.g., up to 180°.
- [ ] Release the staged training code and reproducible training configurations.
- [x] Add a dedicated CUDA implementation for the error-refinement attribution path.
- [x] Release the inference code and model weights.

4K4World reconstructs high-resolution, front-facing scenes. Five input views whose camera optical-axis yaw stays within $-35^\circ$ to $+35^\circ$ relative to the central view match our training setting and suit 4K4World best.

## Method

![4K4World framework: frustum voxel construction, resolution lifting, and error-guided refinement](support/assets/framework.png)

### Abstract

Feed-forward 3D Gaussian Splatting enables fast novel view synthesis, but scaling to a high resolution, like 4K or 2K, remains costly in memory and computation. We present 4K4World, a framework that reconstructs a 3D Gaussian scene for 4K novel-view rendering from fewer than 10 forward-facing 4K images in approximately 2 seconds. We first fuse multi-view observations in a sparse, non-uniform frustum voxel grid, reducing cross-view redundancy while allocating finer cells nearby and coarser cells farther away. We then progressively incorporate 2K and 4K image features into the fixed grid to update the Gaussian prediction and recover fine detail. Finally, a learned refiner uses differences between renderings and input images to update voxel features and correct the Gaussians. Trained only on DL3DV, 4K4World outperforms feed-forward and per-scene optimization baselines in novel-view synthesis quality across six real and synthetic datasets covering indoor and outdoor scenes.

## Create Your Own 3D Photo

Capture **five images** to reconstruct a front-facing scene. Their camera optical-axis yaw relative to the central base view should stay within `-35°` to `+35°`, with a total camera-yaw span of **less than 70°**. Keep the subject near the image center and retain substantial overlap between adjacent views.

![Five-view capture guidance](support/assets/capture_guide.svg)

The camera path may follow a circular or elliptical arc, and the cameras only need to point approximately toward the same subject.

> $\color{red}{\textsf{For better results, we highly recommend 16:9 landscape input images.}}$
> $\color{red}{\textsf{Our model was not trained on other aspect ratios, but still supports arbitrary input resolutions.}}$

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

The **4K4World model weights** are hosted on [Hugging Face](https://huggingface.co/WEIYIXUE/4K4World). The repository is currently private; access permission and authentication are required. Run these commands from the repository root:

```bash
hf auth login
hf download WEIYIXUE/4K4World \
  --include "weights/gen3d/*" "checkpoint_manifest.json" \
  --local-dir .
```

The download contains 17 module checkpoints (approximately 1.12 GB), covering the 960P base model, 2K/4K lifting models, and error refiner. Filenames match the released configurations and do not include training steps. `checkpoint_manifest.json` provides SHA256 checksums.

Third-party depth and camera-estimation weights are not included in this download and must be placed separately under `third_party/weights/` before using the corresponding backend.

## Unposed input

Use this mode when only input images are available. Camera poses and intrinsics are estimated automatically. At least two views are required; five views are recommended to match training. Other view counts are accepted, subject to GPU memory and successful camera estimation.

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

For both posed and unposed inputs, camera translations are normalized before depth inference to a mean orbit radius of **4.5**, estimated from the context cameras' optical axes. Normalization is skipped when the fitted radius divided by the yaw-ordered context trajectory length exceeds **4**, or the trajectory length is zero (within a tolerance of `1e-8`). Intrinsics and rotations are unchanged, and input files are never modified. The applied translation multiplier is recorded in `inference.json`. Set `dataset.args.pose_orbit_radius` to `null` in the configuration to retain the original pose scale. Degenerate camera rigs without a well-constrained orbit center retain their original scale.

To reconstruct at 2K only, use `configs/2k.json` with zero error-refinement iterations:

```bash
python infer.py \
  --config configs/2k.json \
  --input /path/to/images \
  --output outputs/example_2k \
  --iterations 0
```

This configuration ends at the 2K Gaussian head and loads only the 960P and 2K models. In default `resize` mode, outputs retain the original aspect ratio with a longest side of 1920; `crop` mode renders at 1920×1024. Add `--input-mode posed` for a prepared scene. The 2K configuration currently supports `--iterations 0`.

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
| `--iterations` | config: 4K `2`, 2K `0` | Error-refinement iterations; valid values are `0`, `1`, `2`, and `3` |
| `--base` | automatic | Base-image path or filename; otherwise select the median-yaw camera |
| `--frames` | `120` | Frames in each output video |
| `--fps` | `24` | Output video frame rate |
| `--threads` | `4` | CPU threads used by image processing and COLMAP |
| `--skip-video` | off | Save PLY and source renders without generating videos |

## Posed input

Use posed mode when calibrated cameras are already available:

```bash
python infer.py \
  --input-mode posed \
  --input examples/posed_washington_statue \
  --output outputs/example
```

A posed scene contains at least two images under `context/` and one `scene.json` file; five images are recommended. Intrinsics are expressed in pixels at each image's own stored resolution. Every `c2w` is a $4\times4$ camera-to-world matrix in a shared world coordinate system using the OpenGL camera convention. All poses must use the same scale.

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
  "pose_convention": "opengl_c2w",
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

The repository includes five native **3840×2160** DL3DV George Washington statue photographs in two examples:

- `examples/posed_washington_statue`: images and their 4K camera parameters in `scene.json`.
- `examples/unposed_washington_statue`: the same original 4K images only; cameras are estimated with COLMAP by default.

These are native 4K images, not upsampled 2K images. The base view is selected from the median optical-axis yaw unless `--base` is supplied.

An additional posed example, `examples/posed_horns`, contains five original **4032×3024** LLFF Horns photographs and their camera parameters. Default `resize` mode retains their full field of view; use `--image-mode crop` for a centered landscape crop.

`examples/posed_garden_base87` contains five original **5187×3361** Mip-NeRF 360 Garden photographs and their provided camera parameters (benchmark base frame 87, `DSC08043.JPG`).

`examples/unposed_blendedmvs` contains five original **768×576** BlendedMVS photographs from scene `5c2b3ed5e611832e8aed46bf`, without camera parameters. Use `resize` mode to retain the complete images; 4K renders preserve their 4:3 aspect ratio at **3840×2880**. These input images are not native 4K photographs.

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
```

To estimate cameras once and save the same posed format:

```bash
python preprocess.py \
  --images /path/to/images \
  --output /path/to/posed_scene \
  --pose-model colmap
```

### Preprocessing arguments

| Argument | Default | Meaning |
|---|---:|---|
| `--images` | required | Raw image directory |
| `--output` | required | New prepared-scene directory |
| `--pose-model` | `colmap` | Camera estimator: COLMAP with automatic DA3 fallback, or directly `da3` / `pi3x` |
| `--device` | `cuda` | Device used by neural camera estimators |
| `--threads` | `4` | CPU threads used by preprocessing and COLMAP |
| `--work-dir` | temporary | Optional empty directory in which to retain camera-estimation intermediates |

## Outputs

Each reconstructed scene contains:

- `gaussians.ply`;
- one rendered image for each input view;
- `interpolation.mp4` following the ordered input cameras;
- `spiral.mp4` around the selected base view;
- an `inference.json` runtime summary.

Use `--skip-video` to omit videos.

See `support/licenses/` for third-party licenses.

# 4K4World

**4K4World: Photorealistic Feed-Forward 3D Gaussian Splatting at 4K Resolution**

[Paper](https://github.com/weiyixue999/4K4World.github.io/blob/main/4K4World.pdf) · [Project Page](https://weiyixue999.github.io/4K4World.github.io/) · [Model Weights](https://huggingface.co/WEIYIXUE/4K4World)

Weiyi Xue, Jialiang Chen, Jiahao Lu, Yuanhao Su, Siqi Li, Yuluo Liu, Yiheng Zhang, Wenhao Hong, Yi Wei, Siwei Liu, Sirui Han, Haiping Wang, and Yuan Liu.

The Hong Kong University of Science and Technology; 2012 Laboratories, Huawei Technologies Co., Ltd.

## TODO

- [ ] Support substantially wider fields of view, e.g., up to 180°.
- [ ] Release the staged training code and reproducible training configurations.
- [x] Add a dedicated CUDA implementation for the error-refinement attribution path.
- [x] Release the inference code and model weights.

4K4World reconstructs high-resolution, front-facing scenes. Five input views whose camera optical-axis yaw stays within $-35^\circ$ to $+35^\circ$ relative to the central view match our training setting and suit 4K4World best.

## Capture guidance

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

Download the released **4K4World model weights** from [Hugging Face](https://huggingface.co/WEIYIXUE/4K4World). Run this command from the repository root; no Hugging Face login is required:

```bash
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
- image mode: `crop`.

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

<!--
### Image modes

Both modes work with posed and unposed input. Camera estimation uses the original,
EXIF-oriented images before reconstruction preprocessing; images are not undistorted.
Image dimensions need not be even or divisible by a patch size. Landscape, portrait,
square, and mixed-resolution inputs are accepted. Each view keeps its own intrinsics.
COLMAP shares one camera for equal-sized inputs and estimates separate cameras when
image sizes differ. Arbitrary image sizes do not guarantee successful pose estimation:
substantial overlap, a static scene, and consistent captures are still required.

**Depth preprocessing follows the selected image mode.** In `crop` mode, the
original center-cropped image is resized independently to 960×512, 1920×1024,
and 3840×2048, with only one resize per level. The
center-cropped 960×512 reconstruction RGB and its corresponding intrinsics are
passed directly to the depth model. Depth, confidence, and UniMatch multiview
features are already aligned with reconstruction and are not warped afterward.

In `resize` mode, depth is estimated before stretching. Original RGB images are scaled without
changing their aspect ratio and letterboxed onto a common depth canvas. The canvas
follows the base image's aspect ratio, uses a nominal longest side of 960, and rounds
its dimensions up to multiples of 32. Intrinsics include the padding offset. UniMatch,
posed DA3, or posed PI3X estimates depth on this canvas; DA3/PI3X may use a smaller
internal patch grid. Only then are depth, confidence, and UniMatch multiview features
mapped to the reconstruction crop/resize, using the same per-view image transform.
Padding and invalid depth are excluded, and depth values are never multiplied by an
image resize factor. A common scene-scale normalization is applied later to both
points and camera translations. `depth_long_side` in the dataset configuration can
adjust the depth canvas resolution in `resize` mode; it does not change the
960×512 depth input used by `crop` mode.

- `--image-mode crop` (default): center-crop to 1.875:1 and resize to 3840×2048.
  Rendering uses this cropped camera and the same landscape output size.
- `--image-mode resize`: directly resize the complete image to 3840×2048 without
  cropping. Scale horizontal and vertical intrinsics independently for reconstruction.
  Final images and videos are rendered directly with the original camera aspect ratio
  and corresponding intrinsics, with a longest side of 3840. For example, a 2048×3840
  portrait image produces 2048×3840 renders, not stretched landscape renders.

Both modes build a 960×512×402 frustum lattice and aligned 960×512, 1920×1024,
and 3840×2048 image levels (sizes are width×height). The 2K configuration stops at
1920×1024; in `resize` mode its renders preserve the original aspect ratio with a
longest side of 1920.

```bash
python infer.py \
  --input /path/to/images \
  --output outputs/example_resize \
  --image-mode resize
```

-->

To reconstruct at 2K only, use `configs/2k.json` with zero error-refinement iterations:

```bash
python infer.py \
  --config configs/2k.json \
  --input /path/to/images \
  --output outputs/example_2k \
  --iterations 0
```

This configuration ends at the 2K Gaussian head, loads only the 960P and 2K models, and saves images and videos at 1920×1024. Add `--input-mode posed` for a prepared scene. The 2K configuration currently supports `--iterations 0`.

### Inference arguments

| Argument | Default | Meaning |
|---|---:|---|
| `--input` | required | Raw image folder, prepared scene, `scene.json`, or directory of prepared scenes |
| `--output` | required | Output directory |
| `--config` | `configs/4k.json` | Model, checkpoint and frustum configuration |
| `--input-mode` | `unposed` | `unposed` estimates cameras from images; `posed` reads `scene.json` |
| `--image-mode` | `crop` | `crop`: centered 1.875:1 crop; `resize`: stretch for reconstruction and render at the original aspect ratio |
| `--pose-model` | `colmap` | Camera estimator: COLMAP with automatic DA3 fallback, or directly `da3` / `pi3x` |
| `--depth-model` | `unimatch` | Online depth model: `unimatch`, `da3`, or `pi3x` |
| `--iterations` | config: 4K `2`, 2K `0` | Error-refinement iterations; valid values are `0`, `1`, `2`, and `3` |
| `--base` | automatic | Base-image path or filename; otherwise select the median-yaw camera |
| `--frames` | `120` | Frames in each output video |
| `--fps` | `24` | Output video frame rate |
| `--threads` | `4` | CPU threads used by image processing and COLMAP |
| `--skip-video` | off | Save PLY and source renders without generating videos |

<!--
## Inference pipeline

1. **Camera estimation.** Raw images are EXIF-oriented once. COLMAP, DA3, or PI3X estimates intrinsics and camera-to-world poses. A prepared `scene.json` skips this step.
2. **Base selection.** Cameras are ordered by optical-axis yaw. The median-yaw view becomes the base unless `--base` is provided. All poses are then expressed in the base-camera coordinate system.
3. **Depth preparation.** In `crop` mode, estimate depth from the center-cropped 960×512 RGB with its cropped intrinsics. In `resize` mode, estimate depth on a native-aspect canvas before reconstruction stretching.
4. **Aligned reconstruction inputs.** Center-crop (`crop`) or resize (`resize`) each view into the 960×512, 1920×1024, and 3840×2048 RGB pyramid. Only `resize` mode requires mapping depth, confidence, and multiview features from the native-aspect canvas. Unproject using the aligned intrinsics.
5. **Sparse frustum lattice.** Valid points inside the base frustum are quantized into the non-uniform frustum lattice and aggregated into sparse voxel features.
6. **Coarse reconstruction.** The frozen 960P sparse network predicts the initial Gaussian scene.
7. **Resolution lifting.** Context features sampled from the 2K and 4K images refine the sparse voxel features and Gaussian parameters.
8. **Optional error refinement.** When `--iterations` is greater than zero, rendered context errors are lifted back to sparse voxels and iteratively refine the Gaussian prediction.
9. **Export.** The final scene is saved as Gaussian PLY, source-view renders, an interpolated-camera video, and a spiral video.

Error attribution uses the bundled CUDA kernel with one context view per CNN batch. The original autograd backend remains available as a fallback if the CUDA extension fails. The selected backend is recorded in `inference.json`.

-->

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

An additional posed example, `examples/posed_horns`, contains five original **4032×3024** LLFF Horns photographs and their camera parameters. The default `crop` mode center-crops these 4:3 inputs to the reconstruction aspect ratio.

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

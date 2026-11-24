# 4K4World

## TODO

- [ ] Support substantially wider fields of view, e.g., up to 180°.
- [ ] Release the staged training code and reproducible training configurations.
- [ ] Add a dedicated CUDA implementation for the error-refinement attribution path.
- [ ] Release the inference code and model weights.

4K4World reconstructs high-resolution, front-facing scenes. Five input views spanning approximately $-35^\circ$ to $+35^\circ$ match our training setting and suit 4K4World best. This repository contains the inference pipeline only.

## Capture guidance

Capture **five landscape images** while moving around the same subject. The views should span approximately `-35°` to `+35°`, keep the subject near the image center, and retain substantial overlap between adjacent views.

![Five-view capture guidance](support/assets/capture_guide.svg)

The camera path may be an arc rather than a perfect circle. Avoid abrupt changes in zoom, distance, pitch, or exposure. The input order is not important: 4K4World estimates the poses and sorts the views geometrically.

## Environment and weights

The validated setup uses Python 3.10, PyTorch 2.6 with CUDA 12.4, and a CUDA-capable NVIDIA GPU. The installer creates the `4k4world` Conda environment and installs the sparse-convolution and Gaussian-rasterization dependencies:

```bash
bash support/environment/install_4k_environment.sh
conda activate 4k4world
python -m pip install -e . --no-deps
python support/environment/verify_4k_environment.py
```

Alternatively, reproduce the environment from `support/environment/environment-4k.yml` and `support/environment/requirements-4k.txt`.

Place the released model files under `weights/` and `third_party/weights/` as listed in `configs/4k.json`. The configuration contains only inference-time model definitions, checkpoint paths, image sizes, frustum geometry, and Gaussian composition parameters. Checkpoints are loaded strictly; missing or incompatible weights fail immediately.

## Inference from images

```bash
python infer.py \
  --input /path/to/five_images \
  --output outputs/example
```

The default settings are:

- camera estimation: `colmap`;
- depth estimation: `resplat`;
- refinement iterations: `0`;
- base view: the median optical-axis yaw after pose estimation.

All may be selected at inference time:

```bash
python infer.py \
  --input /path/to/five_images \
  --output outputs/example \
  --pose-model colmap \
  --depth-model resplat \
  --iterations 2 \
  --base /path/to/five_images/center.jpg
```

`--pose-model` accepts `colmap`, `da3`, or `pi3x`. `--depth-model` accepts `resplat`, `da3`, or `pi3x`. `--base` is optional and may be an absolute path or filename. Without it, the trajectory-middle view is selected from the estimated camera optical-axis yaw.

COLMAP uses one shared camera for all five views, extracts features at a maximum side of 960 pixels, and fixes the calibrated intrinsics during the final bundle adjustment. The stored RGB images are **not undistorted** or geometrically warped.

### Inference arguments

| Argument | Default | Meaning |
|---|---:|---|
| `--input` | required | Raw image folder, prepared scene, `scene.json`, or directory of prepared scenes |
| `--output` | required | Output directory |
| `--config` | `configs/4k.json` | Model, checkpoint and frustum configuration |
| `--pose-model` | `colmap` | Camera estimator for raw images: `colmap`, `da3`, or `pi3x` |
| `--depth-model` | `resplat` | Posed online depth model: `resplat`, `da3`, or `pi3x` |
| `--iterations` | `0` | Error-refinement iterations; valid values are `0`, `1`, `2`, and `3` |
| `--base` | automatic | Base-image path or filename; otherwise select the median-yaw camera |
| `--frames` | `120` | Frames in each output video |
| `--fps` | `24` | Output video frame rate |
| `--threads` | `4` | CPU threads used by image processing and COLMAP |
| `--skip-video` | off | Save PLY and source renders without generating videos |

## Inference pipeline

1. **Camera estimation.** Raw images are EXIF-oriented once. COLMAP, DA3, or PI3X estimates intrinsics and camera-to-world poses. A prepared `scene.json` skips this step.
2. **Base selection.** Cameras are ordered by optical-axis yaw. The median-yaw view becomes the base unless `--base` is provided. All poses are then expressed in the base-camera coordinate system.
3. **Aligned image pyramid.** Each native image receives one centered 1.875:1 crop. That crop produces aligned 960×512, 1920×1024, and 3840×2048 tensors, and the intrinsics are transformed with the same crop and resize.
4. **Posed depth.** The selected depth model predicts one depth map per context view. Depth, confidence, intrinsics, and poses are unprojected into the base coordinate system.
5. **Sparse frustum lattice.** Valid points inside the base frustum are quantized into the non-uniform frustum lattice and aggregated into sparse voxel features.
6. **Coarse reconstruction.** The frozen 960P sparse network predicts the initial Gaussian scene.
7. **Resolution lifting.** Context features sampled from the 2K and 4K images refine the sparse voxel features and Gaussian parameters.
8. **Optional error refinement.** When `--iterations` is greater than zero, rendered context errors are lifted back to sparse voxels and iteratively refine the Gaussian prediction.
9. **Export.** The final scene is saved as Gaussian PLY, source-view renders, an interpolated-camera video, and a spiral video.

## Reusable posed input

Camera estimation can be run once and saved:

```bash
python preprocess.py \
  --images /path/to/five_images \
  --output /path/to/prepared_scene \
  --pose-model colmap

python infer.py \
  --input /path/to/prepared_scene \
  --output outputs/example
```

A prepared scene contains only `context/` and `scene.json`. During loading, the native RGB is center-cropped to the model aspect ratio and used to construct aligned 960×512, 1920×1024, and 3840×2048 tensors with consistently transformed intrinsics.

### Preprocessing arguments

| Argument | Default | Meaning |
|---|---:|---|
| `--images` | required | Raw image directory |
| `--output` | required | New prepared-scene directory |
| `--pose-model` | `colmap` | Camera estimator: `colmap`, `da3`, or `pi3x` |
| `--base` | automatic | Optional base-image path or filename |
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

Use `--skip-video` to omit videos. The inference path does not load targets, masks, metrics, trainers, or evaluation protocols.

See `support/licenses/` for third-party licenses.

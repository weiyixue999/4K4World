# 4K4World

## TODO

- [ ] Support substantially wider fields of view, e.g., up to 180°.
- [ ] Release the staged training code and reproducible training configurations.
- [x] Add a dedicated CUDA implementation for the error-refinement attribution path.
- [x] Release the inference code and model weights.

4K4World reconstructs high-resolution, front-facing scenes. Five input views whose camera optical-axis yaw spans approximately $-35^\circ$ to $+35^\circ$ relative to the central view match our training setting and suit 4K4World best.

## Capture guidance

Capture **five images** to reconstruct a front-facing scene. Their camera optical-axis yaw relative to the central base view is expected to span approximately `-35°` to `+35°`. Keep the subject near the image center and retain substantial overlap between adjacent views.

![Five-view capture guidance](support/assets/capture_guide.svg)

The camera path may follow a circular or elliptical arc, and the cameras only need to point approximately toward the same subject. The yaw labels refer to camera orientation, not the angular position of a camera on the trajectory. Avoid abrupt changes in zoom, distance, pitch, or exposure. The input order is not important: 4K4World estimates the camera geometry and selects the base view automatically.

## Environment and weights

The validated setup uses Python 3.10, PyTorch 2.6 with CUDA 12.4, and a CUDA-capable NVIDIA GPU. The installer creates the `4k4world` Conda environment and installs the sparse-convolution and Gaussian-rasterization dependencies:

```bash
bash support/environment/install_4k_environment.sh
conda activate 4k4world
python -m pip install -e . --no-deps
python support/environment/verify_4k_environment.py
```

Alternatively, reproduce the environment from `support/environment/environment-4k.yml` and `support/environment/requirements-4k.txt`.

Place the released model files under `weights/` and `third_party/weights/` before inference.

## Unposed input

Use this mode when only the five input images are available. Camera poses and intrinsics are estimated automatically.

```bash
python infer.py \
  --input /path/to/images \
  --output outputs/example
```

The default settings are:

- camera estimation: `colmap`;
- depth estimation: `unimatch`;
- refinement iterations: `0`;
- base view: the median optical-axis yaw after pose estimation.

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

`--pose-model` accepts `colmap`, `da3`, or `pi3x`. `--depth-model` accepts `unimatch`, `da3`, or `pi3x`. `--base` is optional and may be an absolute path or filename. Without it, the trajectory-middle view is selected from the estimated camera optical-axis yaw.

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
| `--pose-model` | `colmap` | Camera estimator for raw images: `colmap`, `da3`, or `pi3x` |
| `--depth-model` | `unimatch` | Online depth model: `unimatch`, `da3`, or `pi3x` |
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

Error attribution uses the bundled CUDA kernel with one context view per CNN batch. The original autograd backend remains available as a fallback if the CUDA extension fails. The selected backend is recorded in `inference.json`.

## Posed input

Use posed mode when calibrated cameras are already available:

```bash
python infer.py \
  --input-mode posed \
  --input examples/posed_washington_statue \
  --output outputs/example
```

A posed scene contains exactly five images under `context/` and one `scene.json` file. Intrinsics are expressed in pixels at each image's stored resolution. Every `c2w` is a $4\times4$ camera-to-world matrix in a shared world coordinate system using the OpenGL camera convention. All five poses must use the same scale.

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

Add one entry under `frames` for each of the five context images.

The repository includes a complete DL3DV George Washington statue example at `examples/posed_washington_statue`. The base view is still selected from the median optical-axis yaw unless `--base` is supplied.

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
| `--pose-model` | `colmap` | Camera estimator: `colmap`, `da3`, or `pi3x` |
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

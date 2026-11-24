# 4K4World

Sparse frustum Gaussian reconstruction with a frozen 960P backbone, 2K and 4K feature lifting, and iterative render-error refinement. This repository contains training, posed inference, evaluation, Gaussian PLY export, and camera-path videos.

## Pipeline

1. Read the highest-resolution context images once. Resize and center-crop them consistently to produce aligned `960×512`, `1920×1024`, and `3840×2048` RGB pyramids and intrinsics.
2. Estimate context depth with ReSplat UniMatch, posed PI3X, or posed DA3. Rebase all cameras to the specified base camera and normalize scene scale.
3. Sample MobileNet and DINO features at retained depth-point pixels. Fuse features and scatter-mean them into a sparse `960×512×402` frustum lattice.
4. Run the sparse encoder/decoder and retain the **decoder feature immediately before the Gaussian head**, `[N,192]`.
5. Sample 2K features at the same source pixels and lift the voxel feature. Repeat with 4K features. A shared frozen two-layer local CNN uses pixel-unshuffle factors 2 and 4; MobileNet context maps stay at native resolution.
6. Decode and render the context Gaussians. Attribute masked RGB and multi-scale CNN errors to obtain `[N,205]` error features. A shallow sparse U-Net predicts a feature residual. Repeat three times, then decode the final Gaussians.

`GaussianErrorRefinerTrainer4K` directly inherits `BasicTrainer`. It contains the complete forward path and does not instantiate or inherit another experiment trainer. Checkpoint module names are retained so existing weights load strictly.

ReSplat provides the learned 128-channel multi-view context descriptor. When selecting PI3X or DA3, that descriptor is unavailable and the corresponding residual injection is disabled. Both alternatives receive only context RGB and supplied camera poses; targets never participate in reconstruction.

## Installation

The tested stack uses Python 3.10, PyTorch 2.6, torchvision 0.21, CUDA, FlexGEMM, and gsplat 1.5.3. The 2K/4K lift and error-refinement rasterizers use gsplat. The restored 960P training renderer additionally requires the CUDA extension `diff_gaussian_rasterization`; it is installed on the validation machine but is not installed by the 4K-only environment script. FlashAttention extensions are not required by these paths. See [release audit](docs/release_audit.md) for validation scope.

```bash
bash environment/install_4k_environment.sh
conda activate gen3d-4k
python -m pip install -e . --no-deps
```

The installation script installs the runtime and validates it. Runtime verification also expects the ReSplat weight file; provision weights first or run verification after copying them.

## Checkpoints

`configs/4k.json` lists all 17 modules and their checkpoint paths. Asset paths are relative to this repository root. The local release directory has already been provisioned and tested; weights are excluded from Git.

The default error-refiner uses the earliest supplied checkpoint, `gaussian_error_voxel_refiner_step0011500.pt_` (one trailing underscore). Its release filename is `gaussian_error_voxel_refiner.pt`, without a step or trailing underscore; all other model checkpoints remain unchanged.

Release weights: [WEIYIXUE/GEN3D on Hugging Face](https://huggingface.co/WEIYIXUE/GEN3D). Authenticate while the model repository is private, then run from this repository root:

```bash
hf download WEIYIXUE/GEN3D --include "weights/gen3d/*" "checkpoint_manifest.json" --local-dir .
```

The third-party depth-model weights are not included in that download.

To provision another copy from an existing research checkout:

```bash
python scripts/prepare_weights.py \
  --source /path/to/research/GEN3D \
  --experiment basemodel_4k_error_refiner --step 11500 --refiner-suffix _
```

For a clean machine, transfer `weights/gen3d/` and `third_party/weights/{resplat,pi3x,da3}/` alongside the code. `validation/checkpoint_manifest.json` records the local assets' SHA256 hashes. Model construction uses vendored DINO code and the supplied DINO state, with no dependency on the original project or its Torch Hub source cache. The LPIPS training/evaluation loss uses torchvision's VGG16 weights, downloaded into the normal Torch Hub cache on first use.

## Posed inference

Use a compact scene containing `context/` and `evaluation_manifest.json`; the same reader accepts a directory of compact scenes or a root evaluation protocol. See [data format](docs/data_format.md).

```bash
python infer.py --input /path/to/scene --output outputs/resplat
python infer.py --input /path/to/scene --output outputs/pi3x --depth-model pi3x
python infer.py --input /path/to/scene --output outputs/da3 --depth-model da3
```

Each scene produces `gaussians.ply`, full-resolution `source_*.png`, `spiral.mp4`, and `interpolation.mp4`. PLY coordinates use the normalized base-camera frame. Videos use the image intrinsics. Interpolation visits source cameras in optical-axis yaw order. Defaults are 120 frames at 24 FPS; `--skip-video` omits videos.

## Training

DL3DV selected and addition roots share the same native selected-scene format. Pass any combination as `--data` arguments.

Each root needs an offline discovery index. Existing dataset roots already contain it. For a new root, run `python scripts/build_training_index.py /datasets/root` once; training startup then reads the index without scanning all image directories. A single miniscene can also be passed directly.

```bash
NUM_GPUS=8 bash scripts/train.sh \
  --config configs/train_error_4k.json \
  --data /datasets/DL3DV_selected /datasets/DL3DV_selected_addition_60degree \
  --output outputs/error4k
```

By default, the complete 960P→2K→4K backbone and all Gaussian heads are frozen; only `gaussian_error_voxel_refiner` is optimized. The number of refinement rounds is sampled uniformly from 1–3 during training. All context views contribute to error attribution. Intermediate refined voxel features remain connected across iterations; attributed errors are detached features.

The loss is `MSE + 0.5×(1−SSIM) + 0.5×LPIPS`, using the dataset's target mask. Each target is supervised using a random `1920×1024` crop of its 4K image. Cropping changes the principal point by `cx−left, cy−top` and leaves focal lengths and pixel scale unchanged. Inference/evaluation render the complete 4K canvas. Use `trainer.args.render_crop_size=null` for full-image supervision if memory permits.

`prefetch_data=false`, four CPU threads per rank, FP16 compute, FP32 master parameters, and checkpointed sparse refinement are the defaults. Training previews overwrite the same file every 50 steps; checkpoints are saved every 1000 steps.

Training is staged, with a separate trainer and config for each stage:

| Stage | Config | Trainer | Trainable modules |
|---|---|---|---|
| 960P base | `configs/train_960p.json` | `FrustumDepth2VoxelTrainerv2` | Base encoder/decoder, fusion/conditions and configured image backbone |
| 2K lift | `configs/train_2k.json` | `Gaussian2KRefinerTrainer` | Local CNN, 2K fusion, sparse lift and Gaussian head; 960P frozen |
| 4K lift | `configs/train_4k.json` | `Gaussian4KRefinerTrainer` | 4K fusion, sparse lift and Gaussian head; 960P/2K frozen |
| 4K error refinement | `configs/train_error_4k.json` | `GaussianErrorRefinerTrainer4K` | Error refiner only; all generation stages frozen |

Select a stage with `--config`; each trainer directly inherits `BasicTrainer`. There is no `train_stage` switch. The base/2K/4K lift trainers retain the research implementations and stage-specific initialization, head learning-rate multiplier, and loss paths. See [staged training](docs/staged_training.md) for checkpoint handoff. `configs/4k.json` remains the full error-refinement inference configuration.

Resume an experiment including its optimizer and sampler state:

```bash
NUM_GPUS=8 bash scripts/train.sh --data /datasets/DL3DV_selected \
  --output outputs/error4k --resume-step 1000
```

## Evaluation

```bash
python test.py --input /path/to/4k_benchmark \
  --output outputs/evaluation --iterations 3 --save-images
```

Targets use the supplied final disk masks at the evaluation canvas size. Missing masks fail explicitly. PSNR is computed from pixel-weighted MSE within each miniscene, followed by an equal mean of miniscene PSNRs. SSIM and LPIPS are mask-area weighted within a miniscene, then averaged equally across miniscenes. No color correction or additional mask erosion is applied.

## Code layout

| Location | Responsibility |
|---|---|
| `runtime.py` | Configuration, thread limits, strict checkpoint loading |
| `train.py`, `infer.py`, `test.py` | Thin task entry points |
| `trellis2/datasets/frustumGS/` | Discovery, view selection, RGB pyramids, intrinsics, depth, normalization, masks |
| `trellis2/datasets/frustumGS/thirdparty/` | Uniform ReSplat, PI3X and DA3 depth adapters |
| `trellis2/models/` | Trainable image, fusion, sparse backbone, lift and error-refinement networks |
| `trellis2/trainers/frustum/frustum_depth2voxel_trainer_v2.py` | 960P base training and validation |
| `trellis2/trainers/frustum/gaussian_2k_refiner_trainer.py` | Frozen 960P → trainable 2K lift |
| `trellis2/trainers/frustum/gaussian_4k_refiner_trainer.py` | Frozen 960P/2K → trainable 4K lift |
| `trellis2/trainers/frustum/gaussian_4k_error_refiner_trainer.py` | Frozen 4K generation → trainable iterative error refinement |
| `trellis2/trainers/frustum/construct_featured_voxel.py` | Source-pixel sampling, point ownership and image-backend adapters |
| `trellis2/trainers/frustum/loss_utils.py` | Masked MSE, SSIM and LPIPS |
| `trellis2/representations/frustumgs/` | Frustum geometry, Gaussian composition, covariance conversion, PLY |
| `trellis2/modules/` | Sparse tensor and convolution operations |
| `third_party/` | Vendored network source and upstream licenses |

Split, prune, parameter-refinement, flow/diffusion, mesh/PBR and backup experiment paths have been removed. Experiment directories and benchmark-selection scripts are not included.

## Verification

The local `validation/` directory contains checkpoint hashes, real-scene outputs for all three depth models, a reference-versus-release numerical comparison, training verification, and video/evaluation smoke outputs. It is excluded from Git. The reproducible test driver is `scripts/validate_pipeline.py`.

Upstream licenses and code notices are retained. See [third-party notices](THIRD_PARTY_NOTICES.md); this extraction does not change their terms.

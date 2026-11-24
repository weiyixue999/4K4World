# Release validation

The default error-refiner now uses the earliest supplied `basemodel_4k_error_refiner` checkpoint: `gaussian_error_voxel_refiner_step0011500.pt_` (one trailing underscore), SHA256 `d722c725993b83b4c18ce3a53ed82685a71589adbad9b1d707d30dfb47ccd9c2`. The other 16 model checkpoints are unchanged.

After switching, all 17 state dictionaries loaded with `strict=True`, and a cached real five-context DL3DV batch completed three refinement iterations and a full 3840×2048 base render (1,453,550 Gaussians). Outputs and the inference log are in local `validation/earliest_weight/`. Original-source integrity checks still pass for all 232 contributing files.

## Independent training stages

The release now exposes separate 960P base, 2K lift, 4K lift and 4K error trainers, each directly inheriting `BasicTrainer`; the combined `train_stage` switch has been removed. Base/2K/4K lift trainers were restored from the research checkout, with release backend/import adaptations and protection against overwriting an already loaded Gaussian head. The tested independent error-only implementation remains the error trainer.

All four stage configs strictly loaded their required checkpoints and passed a cached real five-context DL3DV forward with 1,453,550 active voxels. Each stage also completed one FP16/FP32-master optimization step with a single real context camera used as its target. Every expected trainable module received finite, nonzero gradients; frozen modules had no gradients. Logs are in local `validation/stages/*_train/result.json`. These are single-GPU smoke tests, not full training runs or new multi-rank checks for every restored trainer.

The 960P encoder/decoder require checkpointing in their nested block args, not just a top-level setting. Training templates enable checkpointing in trainable blocks with `prefetch_data=false`; without it this 1.45M-voxel test exceeded 48GB. The 4K training templates retain 1920×1024 supervision crops.

Using the earliest error checkpoint, the reorganized full error pipeline retained exactly the same sparse coordinates as the pre-split release. Its full-4K rendered image agreed at 63.49 dB (RGB MAE 0.000181); this is an implementation-agreement smoke check, not a GT reconstruction metric or a bitwise-equivalence claim. Records: `validation/stage_equivalence/equivalence.json`.

## Earlier extraction validation (previous checkpoint)

The extraction checks and numerical/benchmark values in the sections below used the previous unsuffixed error-refiner, SHA256 `7eda4b84549aa964e06ef09f95d374ce7de990e8c7ff39630ea655e97fc3e01d`; they must not be interpreted as evaluation results for the earliest checkpoint.

## Real scene inference

The held-out DL3DV miniscene `032dee9f…__base_00097` uses five context cameras. Each branch completed three error-refinement rounds and produced 3840×2048 source renders and a Gaussian PLY.

| Depth model | Active voxels | Result |
|---|---:|---|
| ReSplat UniMatch | 1,453,550 | Passed |
| Posed PI3X | 1,198,653 | Passed |
| Posed DA3 | 1,249,767 | Passed |

Both source interpolation and spiral video generation passed with 12-frame smoke videos. The inference default remains 120 frames.

## Numerical agreement

Reference and release received the identical cached real dataset batch, including depth and ReSplat context features. Sparse coordinates matched exactly. The full rendered base image agreed at **72.09 dB PSNR** with mean absolute RGB difference `6.91e-5`. This is agreement between implementations, not reconstruction PSNR against GT.

The original implementation's own repeated run agreed at **72.40 dB**. Sparse CUDA scatter and convolution reductions introduce numerical variation; this release does not claim bitwise-identical floating-point outputs. Full numerical records are in local `validation/equivalence/equivalence.json`.

## Training and evaluation

- Two-rank DDP completed two consecutive optimization steps, with three connected refinement iterations per step, all five context views used for error attribution, FP16 compute and FP32 master optimization.
- Gradients were finite and nonzero in the error refiner. Frozen backbone and Gaussian-head parameters had no gradients. The refiner parameters updated and remained finite.
- Checkpoint save and optimizer-state restore passed.
- The actual `train.py` entry completed one optimization step on a native DL3DV selected miniscene and generated a before/after preview. Its sampled preview improved from approximately 25.60 to 25.79 dB; this is one smoke-test example, not a benchmark claim.
- `test.py` completed the held-out miniscene's four targets with the supplied disk masks. Smoke metrics: PSNR **25.4479**, SSIM **0.8484**, LPIPS **0.2198** at 3840×2048, without color correction.
- Environment verification, Python compilation, and undefined-name checks passed.

Training loss uses a 1920×1024 crop at the original 4K pixel scale. Full-image LPIPS supervision exceeded this machine's 48GB GPU memory in the smoke test; crop intrinsics compensate by shifting the principal point. Context error attribution and formal evaluation use full 4K images.

## Isolation

SHA256 verification of 232 contributing files in the original research checkout found no changes. The release uses its own source and copied assets. The initial inference/error-only extraction contained 66 first-party Python files; the current release additionally restores the independent stage trainers and required helpers. Unrelated experiment trainers/models, backups, upstream demonstration media and dataset-construction experiments are excluded.

Detailed local test outputs and checkpoints live under `validation/`, which is intentionally excluded from Git and the source archive. The source archive also excludes weights. No full-dataset retraining or fresh full-benchmark sweep was performed as part of this extraction.

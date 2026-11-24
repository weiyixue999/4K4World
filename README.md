# 4K4World — Inference

Inference-only public entry points for the frozen 960P → 2K → 4K → iterative error-refinement pipeline.
There is no trainer, optimizer, training entry point, or training view-selection policy.
The package directory is `4k4World`. Entry points load it through `importlib`, since ordinary Python import statements cannot start a module name with a digit.

## Setup

Use the existing validated environment, or install with `bash support/environment/install_4k_environment.sh`,
then `python -m pip install -e . --no-deps`. Provision model weights before runtime verification.
The code map is in [support/docs/structure.md](support/docs/structure.md).

## Prepare unposed images

```bash
python preprocess.py --images /path/to/images --output /path/to/scene
# Optional: --method da3 or --method pi3x; default: colmap.
```

This estimates intrinsics/poses and creates `context/` plus `evaluation_manifest.json`.
See [preprocessing](support/docs/preprocess.md) for base selection and camera conventions.

```bash
python infer.py --input /path/to/scene --output outputs/resplat
python infer.py --input /path/to/scene --output outputs/pi3x --depth-model pi3x
python infer.py --input /path/to/scene --output outputs/da3 --depth-model da3
```

Input: posed context images and `evaluation_manifest.json`, with a designated base frame.
See [support/docs/input.md](support/docs/input.md) for the input camera convention and a manifest example.
Only context images enter depth estimation and reconstruction. Native images are center-cropped
to 1.875:1; aligned 960×512, 1920×1024 and 3840×2048 levels and intrinsics are derived together.
Outputs: Gaussian PLY, source renders, spiral video and source-interpolation video.
Default: 3 error-refinement iterations, 120 video frames at 24 FPS. Use `--skip-video` to omit videos.

`configs/4k.json` contains inference parameters only. All 17 model checkpoints load strictly.
See [configuration notes](support/docs/config.md) for parameter ownership and command-line overrides.
Weights remain local and are excluded from Git; the inference entry points do not import the local training stack.
For transfer, copy `weights/` and `third_party/weights/` with their contents.
See [third-party notices](support/licenses/THIRD_PARTY_NOTICES.md) and `support/licenses/` for upstream licensing.
Extraction checks are recorded in [validation notes](support/docs/validation.md).

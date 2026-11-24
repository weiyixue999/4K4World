# Extraction validation

One real held-out DL3DV miniscene with five context views was used for smoke tests.
All 17 reconstruction checkpoints loaded strictly. All networks were frozen.

| Context depth | Active voxels | Three error iterations / full 3840×2048 source renders / PLY |
|---|---:|---|
| ReSplat UniMatch | 1,453,550 | Passed |
| Posed PI3X | 1,198,653 | Passed |
| Posed DA3 | 1,249,767 | Passed |

ReSplat also produced a spiral video and a source-interpolation video (four-frame smoke tests).
The five saved ReSplat source images agreed with the previous release at 59.68–63.12 dB.
This measures agreement between implementations, not quality against GT; CUDA sparse reductions
are not bitwise deterministic. No complete benchmark or training run was performed.

Compilation and undefined-name checks passed. The infer-only source has no trainer imports,
BasicTrainer, optimizer utilities, train entry point, or training view-selection modes.
The original research project is unchanged. In this checkout, the legacy training stack remains
on disk but is excluded from Git; the public runtime now uses the standalone inference package.

Local test outputs are under `outputs/smoke_{resplat,pi3x,da3}` and are excluded from source packaging.

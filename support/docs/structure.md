# Source layout

| Path | Responsibility |
|---|---|
| `infer.py` | Raw-image preprocessing, reconstruction and output export |
| `preprocess.py` | Optional reusable camera-estimation step |
| `runtime.py` | Configuration, strict checkpoint loading and pipeline assembly |
| `configs/4k.json` | Inference model and geometry configuration |
| `4k4World/datasets/` | Context-only scene loading, RGB pyramids and online depth |
| `4k4World/pipeline/` | Progressive high-resolution reconstruction and optional refinement |
| `4k4World/models/` | Frozen image, sparse-voxel and Gaussian modules |
| `4k4World/representations/` | Frustum geometry and Gaussian composition |
| `4k4World/modules/` | Sparse tensor operators |
| `third_party/` | Vendored model implementations |
| `support/environment/` | Installation and environment checks |
| `support/licenses/` | Third-party notices and licenses |

The public runtime is inference-only. It does not contain dataset split discovery, target-view loading, metric computation, trainers, optimizers, or evaluation protocols.

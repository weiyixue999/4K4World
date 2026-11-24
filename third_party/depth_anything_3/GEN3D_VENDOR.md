# GEN3D vendor note

- Upstream: `https://github.com/ByteDance-Seed/Depth-Anything-3.git`
- Commit: `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`
- Runtime checkpoint: `depth-anything/DA3-LARGE-1.1`

GEN3D keeps the upstream model implementation here and loads it only through
`DA3DepthProvider`. Two small integration changes are maintained in `api.py`:

1. optional export dependencies are imported lazily because GEN3D only needs depth;
2. a pair-distance scale fallback handles rank-deficient, near-linear camera paths.

Run `scripts/install_da3_checkpoint.sh` to install the ignored model weights and
the lightweight pose-alignment dependency.

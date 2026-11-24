# Vendored DINOv2 subset

This folder retains the local `dinov2_vitb14` Torch Hub entry and its vision-transformer/layer dependency closure used by 4K4World. It is not a full upstream DINO training or evaluation distribution.

Upstream training, dataset loaders, KNN/depth evaluation entry points, alternate model factories and development packaging were removed. The backbone implementation, copyright notices and upstream license files are retained. Runtime dependencies are installed by the project environment rather than an upstream setup script.

Upstream: https://github.com/facebookresearch/dinov2

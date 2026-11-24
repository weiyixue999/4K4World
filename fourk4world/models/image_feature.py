import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.checkpoint import checkpoint


class MultiResolutionLocalFeatureExtractor(nn.Module):
    """提取局部细节，并无损打包到指定的低分辨率网格。

    This is an independent image backbone, not a branch inside MobileNet.  It
    keeps both 3x3 convolutions at the input image resolution, then applies a
    lossless pixel-unshuffle so one low-resolution depth pixel receives the
    four ordered high-resolution descriptors in its channel dimension.

    Input:
        ``images``: ``[V, input_channels, H, W]``.
    Output:
        ``[V, local_channels * downscale_factor**2,
        H/downscale_factor, W/downscale_factor]``.

    默认 ``factor=2`` 时输出64维2K特征；4K阶段复用同一组卷积权重，
    在 forward 中传入 ``factor=4``，输出256维特征。pixel-unshuffle没有
    可训练参数，也不会进行插值或空间平均。
    """

    allow_missing_checkpoint = True
    ddp_broadcast_buffers = False

    def __init__(
        self,
        input_channels: int = 3,
        local_channels: int = 16,
        downscale_factor: int = 2,
        trainable: bool = True,
        use_checkpoint: bool = True,
    ):
        super().__init__()
        self.input_channels = int(input_channels)
        self.local_channels = int(local_channels)
        self.downscale_factor = int(downscale_factor)
        self.use_checkpoint = bool(use_checkpoint)
        if self.input_channels <= 0 or self.local_channels <= 0:
            raise ValueError("input_channels and local_channels must be positive")
        if self.downscale_factor <= 0:
            raise ValueError("downscale_factor must be positive")
        self.conv1 = nn.Conv2d(self.input_channels, self.local_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(self.local_channels, self.local_channels, kernel_size=3, padding=1)
        self.activation = nn.SiLU(inplace=False)
        self.out_channels = self.local_channels * self.downscale_factor * self.downscale_factor
        self._initialize_weights()
        self.set_trainable(trainable)

    def _initialize_weights(self):
        for module in (self.conv1, self.conv2):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def set_trainable(self, trainable):
        trainable = bool(trainable)
        for parameter in self.parameters():
            parameter.requires_grad_(trainable)
        self.train(trainable)

    def _forward_convolutions(self, images):
        features = self.activation(self.conv1(images))
        return self.activation(self.conv2(features))

    def output_channels_for_factor(self, downscale_factor=None):
        factor = self.downscale_factor if downscale_factor is None else int(downscale_factor)
        if factor <= 0:
            raise ValueError("downscale_factor must be positive")
        return self.local_channels * factor * factor

    def forward(self, images, *, downscale_factor=None):
        if images.ndim != 4 or images.shape[1] != self.input_channels:
            raise RuntimeError(
                f"MultiResolutionLocalFeatureExtractor expects [V,{self.input_channels},H,W], got {tuple(images.shape)}"
            )
        factor = self.downscale_factor if downscale_factor is None else int(downscale_factor)
        if factor <= 0:
            raise ValueError("downscale_factor must be positive")
        if images.shape[-2] % factor or images.shape[-1] % factor:
            raise RuntimeError(
                f"High-resolution image size must be divisible by downscale_factor={factor}, got {tuple(images.shape[-2:])}"
            )
        if self.training and self.use_checkpoint and torch.is_grad_enabled():
            features = checkpoint(self._forward_convolutions, images, use_reentrant=False)
        else:
            features = self._forward_convolutions(images)
        return F.pixel_unshuffle(features, factor).contiguous()


class DinoV2MultiLayerFeatureExtractor(nn.Module):
    """DINOv2 ViT-B/14 intermediate patch tokens for shuffle features.

    ``block_indices`` are zero-based Transformer block indices.  The forward
    result is a tuple with one ``[B, Npatch, 768]`` tensor per requested block;
    spatial reshaping and pixel shuffle deliberately remain in the shuffle
    observation builder where the target plane resolution is known.
    """

    allow_missing_checkpoint = True
    ddp_broadcast_buffers = False
    ddp_find_unused_parameters = True

    def __init__(
        self,
        local_checkpoint=None,
        block_indices=(2, 5, 8, 11),
        trainable=False,
        projection_channels=None,
        projection_trainable=True,
        use_checkpoint=False,
        allow_missing_checkpoint=True,
    ):
        super().__init__()
        checkpoint_path = None if local_checkpoint is None else Path(local_checkpoint).expanduser()
        has_local_checkpoint = checkpoint_path is not None and checkpoint_path.is_file()
        self.block_indices = tuple((int(index) for index in block_indices))
        self.use_checkpoint = bool(use_checkpoint)
        self.allow_missing_checkpoint = bool(allow_missing_checkpoint)
        self.backbone = torch.hub.load(
            str(Path(__file__).resolve().parents[2] / "third_party" / "dinov2"),
            "dinov2_vitb14",
            source="local",
            pretrained=False,
        )
        if has_local_checkpoint:
            checkpoint_state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            backbone_state = {
                key.removeprefix("backbone."): value
                for key, value in checkpoint_state.items()
                if key.startswith("backbone.")
            }
            if not backbone_state:
                raise RuntimeError(
                    f"No backbone.* tensors found in DINO checkpoint: {checkpoint_path}"
                )
            self.backbone.load_state_dict(backbone_state, strict=True)
        self.backbone_channels = int(self.backbone.embed_dim)
        self.projection_channels = None if projection_channels is None else int(projection_channels)
        if self.projection_channels is not None and self.projection_channels <= 0:
            raise ValueError("projection_channels must be positive")
        self.projections = (
            nn.ModuleList(
                (
                    nn.Linear(self.backbone_channels, self.projection_channels)
                    for _ in self.block_indices
                )
            )
            if self.projection_channels is not None
            else None
        )
        self.backbone_trainable = bool(trainable)
        self.projection_trainable = bool(projection_trainable)
        self.layer_out_channels = (
            self.backbone_channels if self.projection_channels is None else self.projection_channels
        )
        self.out_channels = self.layer_out_channels * len(self.block_indices)
        self.output_dim = self.out_channels
        self.patch_size = int(self.backbone.patch_size)
        layer_count = len(self.backbone.blocks)
        if any((index < 0 or index >= layer_count for index in self.block_indices)):
            raise ValueError(
                f"block_indices={self.block_indices} outside DINO block count {layer_count}"
            )
        self.set_trainable(True)

    def set_trainable(self, trainable):
        """Toggle this feature branch without unfreezing the pretrained ViT.

        ``trainable`` from the model config controls the DINO backbone.  The
        optional per-layer projections are independently trainable, which lets
        a frozen ViT-B/14 feed learned compact descriptors to point sampling.
        The trainer-level switch disables/enables the whole branch during a
        freeze schedule while preserving that distinction.
        """
        enabled = bool(trainable)
        for parameter in self.backbone.parameters():
            parameter.requires_grad_(enabled and self.backbone_trainable)
        if self.projections is not None:
            for parameter in self.projections.parameters():
                parameter.requires_grad_(enabled and self.projection_trainable)
        super().train(enabled)
        self.backbone.train(enabled and self.backbone_trainable)

    def train(self, mode=True):
        super().train(mode)
        self.backbone.train(bool(mode) and self.backbone_trainable)
        return self

    def _forward_tokens(self, inputs):
        features = tuple(
            self.backbone.get_intermediate_layers(
                inputs,
                n=list(self.block_indices),
                reshape=False,
                return_class_token=False,
                norm=True,
            )
        )
        if self.projections is None:
            return features
        return tuple(
            (projection(feature) for projection, feature in zip(self.projections, features))
        )

    def forward(self, inputs):
        if self.training and self.use_checkpoint and torch.is_grad_enabled():
            return checkpoint(self._forward_tokens, inputs, use_reentrant=False)
        return self._forward_tokens(inputs)


class MobileNetV3FeatureExtractor(nn.Module):
    """
    Trainable MobileNetV3 feature extractor.

    ``layers`` is the only feature-selection interface.  It accepts one or
    more MobileNet stage names; every selected activation is returned and the
    projector upsamples them separately before channel concatenation.
    """

    allow_missing_checkpoint = True
    ddp_broadcast_buffers = False

    def __init__(
        self,
        layers=("features.6",),
        variant="small",
        weights="DEFAULT",
        trainable=True,
        allow_missing_checkpoint=True,
        freeze_bn_stats=True,
        use_checkpoint=False,
    ):
        super().__init__()
        try:
            from torchvision.models import (
                MobileNet_V3_Large_Weights,
                MobileNet_V3_Small_Weights,
                mobilenet_v3_large,
                mobilenet_v3_small,
            )
        except ImportError as exc:
            raise RuntimeError("MobileNetV3FeatureExtractor requires torchvision") from exc
        self.variant = str(variant).lower()
        weights_obj = None
        use_weights = str(weights).lower() not in {"", "none", "false", "0"}
        if self.variant == "large":
            weights_obj = MobileNet_V3_Large_Weights.DEFAULT if use_weights else None
            base_model = mobilenet_v3_large(weights=weights_obj)
            channel_by_layer = {
                0: 16,
                1: 16,
                2: 24,
                3: 24,
                4: 40,
                5: 40,
                6: 40,
                7: 80,
                8: 80,
                9: 80,
                10: 80,
                11: 112,
                12: 112,
                13: 160,
                14: 160,
                15: 160,
                16: 960,
            }
        elif self.variant == "small":
            weights_obj = MobileNet_V3_Small_Weights.DEFAULT if use_weights else None
            base_model = mobilenet_v3_small(weights=weights_obj)
            channel_by_layer = {
                0: 16,
                1: 16,
                2: 24,
                3: 24,
                4: 40,
                5: 40,
                6: 40,
                7: 48,
                8: 48,
                9: 96,
                10: 96,
                11: 96,
                12: 576,
            }
        else:
            raise ValueError(f"Unsupported MobileNetV3 variant: {variant}")
        self.features = base_model.features
        requested_layers = list(layers)
        if not requested_layers:
            raise ValueError("MobileNetV3FeatureExtractor layers cannot be empty")
        self.layers = tuple((str(value) for value in requested_layers))
        self.layer_indices = tuple((self._parse_layer_index(value) for value in self.layers))
        if len(set(self.layer_indices)) != len(self.layer_indices):
            raise ValueError(f"Duplicate MobileNet layers are not allowed: {self.layers}")
        self.layer_idx = max(self.layer_indices)
        self.out_channels = sum((channel_by_layer[idx] for idx in self.layer_indices))
        self.allow_missing_checkpoint = bool(allow_missing_checkpoint)
        self.freeze_bn_stats = bool(freeze_bn_stats)
        self.use_checkpoint = bool(use_checkpoint)
        self.set_trainable(trainable)

    def _parse_layer_index(self, layer):
        if str(layer).startswith("features."):
            layer_idx = int(str(layer).split(".")[-1])
        else:
            layer_idx = int(layer)
        if not 0 <= layer_idx < len(self.features):
            raise RuntimeError(
                f"MobileNetV3 layer index {layer_idx} is out of range [0, {len(self.features) - 1}]"
            )
        return layer_idx

    def set_trainable(self, trainable):
        for layer_idx, layer in enumerate(self.features):
            requires_grad = bool(trainable) and layer_idx <= self.layer_idx
            for param in layer.parameters():
                param.requires_grad_(requires_grad)
        self.train(bool(trainable))

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_bn_stats:
            self._freeze_batchnorm_stats()
        return self

    def _freeze_batchnorm_stats(self):
        for module in self.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()

    def _forward_features(self, x):
        feat = x
        outputs = []
        for layer_idx, layer in enumerate(self.features):
            feat = layer(feat)
            if layer_idx in self.layer_indices:
                outputs.append(feat)
            if layer_idx == self.layer_idx:
                break
        if len(outputs) != len(self.layer_indices):
            raise RuntimeError(
                f"Expected MobileNet layers {self.layer_indices}, got {len(outputs)} outputs"
            )
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def forward(self, x):
        if self.training and self.use_checkpoint and torch.is_grad_enabled():
            return checkpoint(self._forward_features, x, use_reentrant=False)
        return self._forward_features(x)

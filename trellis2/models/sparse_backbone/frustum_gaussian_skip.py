"""Frustum Gaussian backbone with coordinate-aligned encoder/decoder skips.

The legacy ``FrustumGaussianEncoder/Decoder`` has residual blocks inside
each resolution but no feature path from encoder stages to decoder stages.
This module adds three sparse U-Net skips without changing the latent,
subdivision heads, Gaussian layout, or the existing encoder/decoder torso.

Decoder subdivision can create a coordinate set that differs from the encoder
input at the same scale.  Consequently a dense-style row-wise concatenation is
incorrect.  Skips are joined by exact ``[batch, plane, row, col]`` coordinates;
decoder-only voxels receive a zero skip.  Each skip projection is zero
initialized, so loading a legacy checkpoint initially reproduces its output
exactly and the new residual paths are learned gradually.
"""

from __future__ import annotations
from typing import Any, Dict, List
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from trellis2.modules import sparse as sp
from trellis2.modules.utils import convert_module_to_f16, zero_module
from .frustum_gaussian import FrustumGaussianDecoder, FrustumGaussianEncoder

_SKIP_CACHE_KEY = "frustum_gaussian_unet_encoder_skip"


class FrustumGaussianSkipEncoder(FrustumGaussianEncoder):
    """Encoder that caches each pre-downsample stage for U-Net skips."""

    def forward(self, x, sample_posterior=True, return_raw=True):
        h = self.input_layer(x)
        h = h.type(self.dtype)
        for stage_index, stage in enumerate(self.blocks):
            for block_index, block in enumerate(stage):
                is_downsample = stage_index < len(self.blocks) - 1 and block_index == len(stage) - 1
                if is_downsample:
                    h.register_spatial_cache(_SKIP_CACHE_KEY, (h.coords, h.feats))
                h = block(h)
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.to_latent(h)
        mean, logvar = h.feats.chunk(2, dim=-1)
        if sample_posterior:
            std = torch.exp(0.5 * logvar)
            z_feats = mean + std * torch.randn_like(std)
        else:
            z_feats = mean
        z = h.replace(z_feats)
        return (z, mean, logvar) if return_raw else z


class FrustumGaussianSkipDecoder(FrustumGaussianDecoder):
    """Legacy decoder with three zero-initialized, coordinate-aligned skips."""

    def __init__(
        self,
        model_channels: List[int],
        latent_channels: int,
        num_blocks: List[int],
        block_type: List[str],
        up_block_type: List[str],
        block_args: List[Dict[str, Any]],
        use_fp16: bool = False,
        pred_subdiv: bool = True,
        gaussian_heads_per_voxel: int = 4,
        channels_per_head: int = 14,
        zero_init_opacity_delta: bool = False,
        zero_init_color_residual: bool = False,
        zero_init_scale_delta: bool = False,
        zero_init_position_residual: bool = False,
        zero_init_sh_rest: bool = False,
        encoder_skip_channels: List[int] | None = None,
    ):
        super().__init__(
            model_channels=model_channels,
            latent_channels=latent_channels,
            num_blocks=num_blocks,
            block_type=block_type,
            up_block_type=up_block_type,
            block_args=block_args,
            use_fp16=use_fp16,
            pred_subdiv=pred_subdiv,
            gaussian_heads_per_voxel=gaussian_heads_per_voxel,
            channels_per_head=channels_per_head,
            zero_init_opacity_delta=zero_init_opacity_delta,
            zero_init_color_residual=zero_init_color_residual,
            zero_init_scale_delta=zero_init_scale_delta,
            zero_init_position_residual=zero_init_position_residual,
            zero_init_sh_rest=zero_init_sh_rest,
        )
        decoder_widths = [int(value) for value in model_channels[1:]]
        if encoder_skip_channels is None:
            encoder_skip_channels = decoder_widths
        encoder_widths = [int(value) for value in encoder_skip_channels]
        if len(encoder_widths) != len(decoder_widths):
            raise ValueError(
                f"encoder_skip_channels must have one value per upsample: {encoder_widths} vs decoder widths {decoder_widths}"
            )
        self.skip_projections = nn.ModuleList(
            [
                zero_module(sp.SparseLinear(source, target))
                for source, target in zip(encoder_widths, decoder_widths)
            ]
        )
        if use_fp16:
            self.skip_projections.apply(convert_module_to_f16)

    def load_state_dict(self, state_dict, strict=True):
        """Allow legacy decoder checkpoints that predate skip projections.

        The only acceptable missing parameters are the new zero-initialized
        skip layers.  Unexpected or other missing parameters still fail so a
        genuinely incompatible checkpoint cannot be loaded silently.
        """
        result = super().load_state_dict(state_dict, strict=False)
        bad_missing = [
            key for key in result.missing_keys if not key.startswith("skip_projections.")
        ]
        if result.unexpected_keys or bad_missing:
            raise RuntimeError(
                f"Incompatible skip-connected decoder checkpoint: missing={bad_missing}, unexpected={result.unexpected_keys}"
            )
        return result

    def _chunked_normalized_output(
        self, h: sp.SparseTensor, chunk_size: int = 65536
    ) -> sp.SparseTensor:
        """Fuse final LayerNorm and projection without a full-size norm tensor."""
        feats = h.feats
        if feats.shape[0] <= chunk_size:
            return self.output_layer(h.replace(F.layer_norm(feats, feats.shape[-1:])))

        def project(chunk):
            normalized = F.layer_norm(chunk, chunk.shape[-1:])
            return F.linear(normalized, self.output_layer.weight, self.output_layer.bias)

        projected = feats.new_empty((feats.shape[0], self.output_layer.out_features))
        start = 0
        for chunk in feats.split(chunk_size, dim=0):
            if self.training and torch.is_grad_enabled():
                output = torch.utils.checkpoint.checkpoint(project, chunk, use_reentrant=False)
            else:
                output = project(chunk)
            end = start + chunk.shape[0]
            projected[start:end] = output
            start = end
        return h.replace(projected)

    @staticmethod
    def _linear_coord_keys(coords: torch.Tensor, maxima: torch.Tensor) -> torch.Tensor:
        coords = coords.long()
        key = coords[:, 0]
        for axis in range(1, coords.shape[1]):
            key = key * (maxima[axis] + 1) + coords[:, axis]
        return key

    def _fuse_encoder_skip(
        self, decoder: sp.SparseTensor, projection: nn.Module
    ) -> sp.SparseTensor:
        cached = decoder.get_spatial_cache(_SKIP_CACHE_KEY)
        if cached is None:
            raise RuntimeError(
                "Sparse U-Net decoder did not receive the matching encoder skip cache"
            )
        encoder_coords, encoder_feats = cached
        if encoder_feats.shape[-1] != projection.in_features:
            raise RuntimeError(
                f"Encoder skip channel mismatch: {encoder_feats.shape[-1]} vs {projection.in_features}"
            )
        if decoder.coords.shape == encoder_coords.shape and torch.equal(
            decoder.coords, encoder_coords
        ):
            aligned = encoder_feats
        else:
            both = torch.cat([decoder.coords.long(), encoder_coords.long()], dim=0)
            maxima = both.amax(dim=0)
            decoder_keys = self._linear_coord_keys(decoder.coords, maxima)
            encoder_keys = self._linear_coord_keys(encoder_coords, maxima)
            sorted_keys, order = torch.sort(encoder_keys)
            positions = torch.searchsorted(sorted_keys, decoder_keys)
            clamped = positions.clamp_max(max(sorted_keys.numel() - 1, 0))
            matched = (positions < sorted_keys.numel()) & (sorted_keys[clamped] == decoder_keys)
            aligned = encoder_feats.new_zeros((decoder.feats.shape[0], encoder_feats.shape[-1]))
            if bool(matched.any()):
                decoder_ids = matched.nonzero(as_tuple=False).flatten()
                encoder_ids = order[clamped[decoder_ids]]
                aligned = aligned.index_copy(0, decoder_ids, encoder_feats[encoder_ids])
        residual = projection(decoder.replace(aligned.to(decoder.feats.dtype)))
        return decoder + residual

    def _forward_with_optional_condition(
        self, x: sp.SparseTensor, guide_subs=None, return_subs=False, base_condition_delta=None
    ):
        collect_subs = bool(self.training and self.pred_subdiv or return_subs)
        decoded = self.forward_features(x, guide_subs=guide_subs, return_subs=collect_subs)
        if collect_subs:
            features, subs_gt, subs = decoded
        else:
            features = decoded
        output = self.predict_gaussians(features, base_condition_delta=base_condition_delta)
        if self.training and self.pred_subdiv:
            return (output, subs_gt, subs)
        if return_subs:
            return (output, subs)
        return output

    def forward_features(self, x: sp.SparseTensor, guide_subs=None, return_subs=False):
        """Decode the latent to the final sparse feature before the output head.

        The default return value is one ``SparseTensor`` regardless of train/eval
        mode.  ``return_subs=True`` additionally returns the subdivision targets
        and predictions used by the original training path.  The current
        Network-A configuration uses 192 feature channels.
        """
        if guide_subs is not None and self.pred_subdiv:
            raise AssertionError("Only pred_subdiv=False supports guide_subs")
        if return_subs and (not self.pred_subdiv):
            raise AssertionError("Only pred_subdiv=True supports return_subs")
        h = self.from_latent(x)
        h = h.type(self.dtype)
        subs_gt = []
        subs = []
        skip_index = 0
        for stage_index, stage in enumerate(self.blocks):
            for block_index, block in enumerate(stage):
                is_upsample = stage_index < len(self.blocks) - 1 and block_index == len(stage) - 1
                if is_upsample:
                    if self.pred_subdiv:
                        if self.training and return_subs:
                            subs_gt.append(h.get_spatial_cache("subdivision"))
                        h, sub = block(h)
                        if return_subs:
                            subs.append(sub)
                    else:
                        if guide_subs is not None:
                            subdiv = guide_subs[stage_index]
                        else:
                            cached_subdivision = h.get_spatial_cache("subdivision")
                            subdiv = (
                                h.replace(cached_subdivision)
                                if cached_subdivision is not None
                                else None
                            )
                        h = block(h, subdiv=subdiv)
                    h = self._fuse_encoder_skip(h, self.skip_projections[skip_index])
                    skip_index += 1
                else:
                    h = block(h)
        h = h.type(x.dtype)
        if return_subs:
            return (h, subs_gt, subs)
        return h

    def predict_gaussians(
        self, decoder_features: sp.SparseTensor, base_condition_delta=None
    ) -> sp.SparseTensor:
        """Apply the unchanged final normalization and Gaussian output head."""
        if base_condition_delta is not None:
            normalized = decoder_features.replace(
                F.layer_norm(decoder_features.feats, decoder_features.feats.shape[-1:])
            )
            conditioned = self._inject_base_image_condition(normalized, base_condition_delta)
            return self.output_layer(conditioned)
        return self._chunked_normalized_output(decoder_features)

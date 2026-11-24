"""独立的4K Gaussian refinement trainer。

本类只继承 :class:`BasicTrainer`，不继承、实例化或转发到2K trainer。
冻结的 Network A 生成960P sparse voxel；冻结的2K Model B生成2K voxel
feature；4K分支只训练 point fusion、单层 Sparse3D refiner 和 Gaussian head。
"""

from __future__ import annotations

import os
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F
from gsplat import rasterization as gsplat_rasterization
from torchvision.utils import save_image

from ...models.multiviewfusion import scatter_mean_by_owner
from ...modules import sparse as sp
from ...representations.frustumgs import FGModel, FG_Composer
from ...representations.frustumgs.voxel_geometry import build_planes_depth
from ..basic import BasicTrainer
from ..camera_utils import CameraUtils
from ..utils import model_params_to_master_params
from .checker_utils import LoggerAndCheck
from .construct_featured_voxel import (
    DepthPointVoxelFeatureSampler,
    FrustumDinoFeatureBackend,
    FrustumMobileNetFeatureBackend,
    HighResolutionFeatureBackend,
    SourcePointFeatureSampler,
    filter_observations_by_voxel_mask,
)
from .loss_utils import LossEngine


class Gaussian4KRefinerTrainer(BasicTrainer):
    """冻结960P和2K模型，仅训练4K Gaussian residual模型。"""

    _NETWORK_A_KEYS = (
        "cnn_feature",
        "dino_feature",
        "cnn_dino_fusion",
        "context_feature_residual",
        "point_fusion",
        "voxel_condition",
        "encoder",
        "decoder",
    )
    _MODEL_2K_KEYS = (
        "image_2k_local_feature",
        "image_2k_context_feature",
        "image_2k_point_fusion",
        "image_2k_voxel_refiner",
        "image_2k_gaussian_head",
    )
    _MODEL_4K_KEYS = (
        "image_4k_point_fusion",
        "image_4k_voxel_refiner",
        "image_4k_gaussian_head",
    )

    def __init__(
        self,
        models,
        dataset,
        *,
        first_level_scale,
        num_plane,
        first_level_num_plane,
        far_scale,
        delta_M=0,
        near_scale=1.0,
        plane_sampling_mode="hybrid_uniform_disparity",
        frustum_plane_resolution="full",
        voxel_center_offset=0.0,
        pointfusion_max_points_per_voxel=10,
        point_conf_threshold=0.0,
        feature_view_chunk_size=1,
        use_confidence_weight=False,
        network_a_min_opacity=0.0,
        render_mse_weight=1.0,
        render_lpips_weight=0.5,
        render_ssim_weight=0.5,
        render_high_freq_weight=0.0,
        high_freq_edge_boost=4.0,
        high_freq_edge_threshold=0.05,
        render_scales_are_ndc=True,
        render_preview_interval=50,
        render_preview_views=3,
        render_preview_long_side=1920,
        render_preview_filename="output_4k.png",
        render_crop_size=None,
        gaussian_head_lr_scale=0.25,
        pixel_coverage=1.0,
        axial_scale_ratio=1.0,
        axial_scale_mode="lateral_geomean",
        axial_scale_first_interval_ratio=0.2,
        min_scale_resize=0.0,
        max_scale_resize=12.0,
        scale_factor_mode="bounded_sigmoid",
        position_offset_range=1.0,
        opacity_mode="layered_base_delta",
        **kwargs,
    ):
        required = (
            set(self._NETWORK_A_KEYS)
            | set(self._MODEL_2K_KEYS)
            | set(self._MODEL_4K_KEYS)
        )
        missing = sorted(required - set(models))
        if missing:
            raise RuntimeError(f"Gaussian4KRefinerTrainer missing models: {missing}")

        # BasicTrainer创建DDP和optimizer之前先划清冻结边界。
        for model in models.values():
            model.requires_grad_(False)
            model.eval()
        for name in self._MODEL_4K_KEYS:
            models[name].requires_grad_(True)
            models[name].train()

        self.num_plane = int(num_plane)
        self.first_level_num_plane = int(first_level_num_plane)
        self.first_level_scale = float(first_level_scale)
        self.far_scale = float(far_scale)
        self.delta_M = int(delta_M)
        self.near_scale = float(near_scale)
        self.plane_sampling_mode = str(plane_sampling_mode)
        self.frustum_plane_resolution = str(frustum_plane_resolution)
        if self.frustum_plane_resolution not in {"quarter", "half", "full"}:
            raise ValueError("frustum_plane_resolution must be quarter, half or full")
        self.voxel_center_offset = float(voxel_center_offset)
        self.pointfusion_max_points_per_voxel = int(pointfusion_max_points_per_voxel)
        self.point_conf_threshold = float(point_conf_threshold)
        self.feature_view_chunk_size = int(feature_view_chunk_size)
        self.use_confidence_weight = bool(use_confidence_weight)
        self.network_a_min_opacity = float(network_a_min_opacity)
        self.render_mse_weight = float(render_mse_weight)
        self.render_lpips_weight = float(render_lpips_weight)
        self.render_ssim_weight = float(render_ssim_weight)
        self.render_high_freq_weight = float(render_high_freq_weight)
        self.high_freq_edge_boost = float(high_freq_edge_boost)
        self.high_freq_edge_threshold = float(high_freq_edge_threshold)
        self.render_scales_are_ndc = bool(render_scales_are_ndc)
        self.render_preview_interval = int(render_preview_interval)
        self.render_preview_views = int(render_preview_views)
        self.render_preview_long_side = int(render_preview_long_side)
        self.render_preview_filename = str(render_preview_filename)
        self.render_crop_size = (
            None
            if render_crop_size is None
            else tuple(int(value) for value in render_crop_size)
        )
        if self.render_crop_size is not None and (
            len(self.render_crop_size) != 2
            or min(self.render_crop_size) <= 0
        ):
            raise ValueError("render_crop_size must be [height, width]")
        self.gaussian_head_lr_scale = float(gaussian_head_lr_scale)
        if not 0 < self.gaussian_head_lr_scale <= 1:
            raise ValueError("gaussian_head_lr_scale must be in (0,1]")
        self.plane_h = self.plane_w = None
        self.image_h = self.image_w = None
        self._last_preview = None

        load_dir = kwargs.get("load_dir")
        load_step = kwargs.get("step")
        finetune_ckpt = kwargs.get("finetune_ckpt") or {}
        resume_head = (
            load_dir is not None
            and load_step is not None
            and os.path.isfile(
                os.path.join(
                    load_dir,
                    "ckpts",
                    f"image_4k_gaussian_head_step{int(load_step):07d}.pt",
                )
            )
        )
        self._initialize_4k_head = not (
            resume_head or "image_4k_gaussian_head" in finetune_ckpt
            or getattr(models["image_4k_gaussian_head"], "_loaded_from_checkpoint", False)
        )

        super().__init__(models, dataset, **kwargs)
        if not self.inference_only and self._initialize_4k_head:
            self._copy_2k_gaussian_head()

        # Network A的960P point feature后端。
        self.cnn_feature_backend = FrustumMobileNetFeatureBackend(
            plane_w=None,
            plane_h=None,
            image_w=None,
            image_h=None,
            dino_input_w=1,
            dino_input_h=1,
            dino_patch_size=1,
            dino_upsample_to_plane=False,
            dino_amp=True,
            dino_feature_dtype="float16",
            feature_model=self.models["cnn_feature"],
            train_feature_model=False,
        )
        self.dino_feature_backend = FrustumDinoFeatureBackend(
            plane_w=None,
            plane_h=None,
            image_w=None,
            image_h=None,
            dino_input_w=14,
            dino_input_h=14,
            dino_patch_size=14,
            dino_upsample_to_plane=False,
            dino_amp=True,
            dino_feature_dtype="float16",
            feature_model=self.models["dino_feature"],
            train_feature_model=False,
        )
        self.use_dino_point_feature = True
        self.dino_point_upsample_to_plane = False
        self.use_plucker_ray = False
        self.plucker_include_input = True
        self.plucker_num_freqs = 0
        self.use_view_dir_feature = False
        self.view_dir_include_input = True
        self.view_dir_num_freqs = 0
        self.point_sampler = DepthPointVoxelFeatureSampler(
            self,
            max_points_per_voxel=self.pointfusion_max_points_per_voxel,
            point_conf_threshold=self.point_conf_threshold,
        )

        # 2K和4K共享同一组冻结CNN权重，只改变pixel-unshuffle factor。
        local_model = self.models["image_2k_local_feature"]
        context_model = self.models["image_2k_context_feature"]
        self.image_2k_backends = self._make_image_backends(
            local_model, context_model, factor=2, local_channels=64
        )
        self.image_4k_backends = self._make_image_backends(
            local_model, context_model, factor=4, local_channels=256
        )
        self.image_2k_sampler = SourcePointFeatureSampler(
            local_backend=self.image_2k_backends[0],
            context_backend=self.image_2k_backends[1],
        )
        self.image_4k_sampler = SourcePointFeatureSampler(
            local_backend=self.image_4k_backends[0],
            context_backend=self.image_4k_backends[1],
        )

        self.fg_model = FGModel(
            K_frustum_x=0,
            K_frustum_y=0,
            plane_w=None,
            plane_h=None,
            num_plane=self.num_plane,
            first_level_num_plane=self.first_level_num_plane,
            first_level_scale=self.first_level_scale,
            delta_M=self.delta_M,
            far_scale=self.far_scale,
            plane_sampling_mode=self.plane_sampling_mode,
            pixel_coverage=float(pixel_coverage),
            axial_scale_ratio=float(axial_scale_ratio),
            axial_scale_mode=str(axial_scale_mode),
            axial_scale_first_interval_ratio=float(axial_scale_first_interval_ratio),
            min_scale_resize=float(min_scale_resize),
            max_scale_resize=float(max_scale_resize),
            scale_factor_mode=str(scale_factor_mode),
            position_offset_range=float(position_offset_range),
            opacity_mode=str(opacity_mode),
        )
        self.composer = FG_Composer(self.fg_model)
        self.camera_utils = CameraUtils(
            plane_w=None, plane_h=None, image_w=None, image_h=None
        )
        self.loss_engine = LossEngine(self)
        self.logger_and_check = LoggerAndCheck(self)

    def init_models_and_more(self, **kwargs):
        super().init_models_and_more(**kwargs)
        self._install_gaussian_head_update_scale()

    def _install_gaussian_head_update_scale(self):
        """只缩放4K Gaussian head的实际AdamW更新量。"""
        if self.gaussian_head_lr_scale == 1.0:
            return
        head_ids = {
            id(parameter)
            for parameter in self.models["image_4k_gaussian_head"].parameters()
            if parameter.requires_grad
        }
        if self.mix_precision_mode == "inflat_all":
            slices = []
            offset = 0
            for parameter in self.model_params:
                end = offset + parameter.numel()
                if id(parameter) in head_ids:
                    slices.append(slice(offset, end))
                offset = end

            def before_step(optimizer, args, kwargs):
                flat = self.master_params[0]
                self._head_before_step = [flat.data[part].clone() for part in slices]

            def after_step(optimizer, args, kwargs):
                flat = self.master_params[0]
                for part, previous in zip(slices, self._head_before_step):
                    flat.data[part].copy_(
                        previous
                        + self.gaussian_head_lr_scale * (flat.data[part] - previous)
                    )
                self._head_before_step = None
        else:
            head_parameters = [
                parameter
                for parameter in self.model_params
                if id(parameter) in head_ids
            ]

            def before_step(optimizer, args, kwargs):
                self._head_before_step = [
                    parameter.data.clone() for parameter in head_parameters
                ]

            def after_step(optimizer, args, kwargs):
                for parameter, previous in zip(
                    head_parameters, self._head_before_step
                ):
                    parameter.data.copy_(
                        previous
                        + self.gaussian_head_lr_scale
                        * (parameter.data - previous)
                    )
                self._head_before_step = None

        self._head_lr_pre_hook = self.optimizer.register_step_pre_hook(before_step)
        self._head_lr_post_hook = self.optimizer.register_step_post_hook(after_step)

    @staticmethod
    def _module(model):
        while hasattr(model, "module"):
            model = model.module
        return model

    def _make_image_backends(self, local_model, context_model, *, factor, local_channels):
        local = HighResolutionFeatureBackend(
            local_model,
            view_chunk_size=self.feature_view_chunk_size,
            amp=True,
            feature_dtype="float16",
            normalization="zero_one",
            train_feature_model=False,
            expected_feature_channels=local_channels,
            feature_model_kwargs={"downscale_factor": factor},
        )
        context = HighResolutionFeatureBackend(
            context_model,
            view_chunk_size=self.feature_view_chunk_size,
            amp=True,
            feature_dtype="float16",
            normalization="imagenet",
            train_feature_model=False,
            expected_feature_channels=80,
        )
        return local, context

    @torch.no_grad()
    def _copy_2k_gaussian_head(self):
        source = self._module(self.models["image_2k_gaussian_head"])
        target = self._module(self.models["image_4k_gaussian_head"])
        target.initialize_from(source)
        if dist.is_initialized():
            for parameter in target.parameters():
                dist.broadcast(parameter, src=0)
        if self.mix_precision_mode == "inflat_all":
            model_params_to_master_params(self.model_params, self.master_params)
        for ema_params in getattr(self, "ema_params", []):
            if self.mix_precision_mode == "inflat_all":
                model_params_to_master_params(self.model_params, ema_params)
            else:
                for source_parameter, ema_parameter in zip(
                    self.model_params, ema_params
                ):
                    ema_parameter.data.copy_(source_parameter.data)
        if self.is_master:
            print("Initialized image_4k_gaussian_head from frozen 2K head.", flush=True)

    def _set_scene_spatial_size(self, low_images, image_2k, image_4k):
        self.image_h, self.image_w = map(int, low_images.shape[-2:])
        divisor = {"quarter": 4, "half": 2, "full": 1}[
            self.frustum_plane_resolution
        ]
        self.plane_h = self.image_h // divisor
        self.plane_w = self.image_w // divisor
        self.fg_model.configure_spatial_size(plane_h=self.plane_h, plane_w=self.plane_w)
        self.composer.configure_spatial_size(plane_h=self.plane_h, plane_w=self.plane_w)
        self.camera_utils.configure_spatial_size(
            plane_h=self.plane_h,
            plane_w=self.plane_w,
            image_h=self.image_h,
            image_w=self.image_w,
        )
        for backend in (self.cnn_feature_backend, self.dino_feature_backend):
            backend.sync_sizes(
                plane_h=self.plane_h,
                plane_w=self.plane_w,
                image_h=self.image_h,
                image_w=self.image_w,
            )
        for backends, images in (
            (self.image_2k_backends, image_2k),
            (self.image_4k_backends, image_4k),
        ):
            height, width = map(int, images.shape[-2:])
            for backend in backends:
                backend.sync_sizes(
                    plane_h=self.plane_h,
                    plane_w=self.plane_w,
                    image_h=height,
                    image_w=width,
                )

    def _plane_intrinsics(self, image_intrinsics, ref_view_indices):
        batch_size = image_intrinsics.shape[0]
        refs = ref_view_indices.reshape(-1).long()
        base = image_intrinsics[
            torch.arange(batch_size, device=image_intrinsics.device), refs
        ].clone()
        base[:, (0, 2)] *= float(self.plane_w) / float(self.image_w)
        base[:, (1, 3)] *= float(self.plane_h) / float(self.image_h)
        return base

    def _voxel_geometry_args(self):
        return SimpleNamespace(
            plane_h=self.plane_h,
            plane_w=self.plane_w,
            num_plane=self.num_plane,
            near_scale=self.near_scale,
            far_scale=self.far_scale,
            first_level_scale=self.first_level_scale,
            first_level_num_plane=self.first_level_num_plane,
            delta_M=self.delta_M,
            plane_sampling_mode=self.plane_sampling_mode,
            voxel_center_offset=self.voxel_center_offset,
        )

    def _build_network_a_input(self, batch, plane_intrinsics):
        """从960P输入重建Network A训练时完全相同的sparse voxel。"""
        images = batch["x_ref_image"]
        view_indices = torch.arange(
            images.shape[1], device=images.device, dtype=torch.long
        )[None].expand(images.shape[0], -1)
        observations = self.point_sampler(
            pcd=batch["pcd"].float(),
            frustum_mask=batch["frustum_mask"].bool(),
            pcd_conf=batch["pcd_conf"].float(),
            voxel_coords=None,
            images=images,
            c2ws=batch["x_c2w"],
            plane_intrinsics=plane_intrinsics,
            ref_view_indices=batch["x_ref_view_idx"].reshape(-1),
            feature_view_indices=view_indices,
            image_intrinsics=batch["x_image_intrinsic"],
            multiview_feature_maps=batch["x_multiview_feature"],
        )
        visual = self.models["cnn_dino_fusion"](
            observations.cnn_features, observations.dino_features
        )
        visual = self.models["context_feature_residual"](
            visual, observations.multiview_features
        )
        point_features = torch.cat(
            [visual, observations.extra_features.to(visual.dtype)], dim=-1
        )
        if point_features.shape[-1] != 202:
            raise RuntimeError(
                f"Network-A point feature must be [T,202], got {point_features.shape}"
            )
        point_mean, _ = scatter_mean_by_owner(
            point_features, observations.owner, observations.voxel_count
        )
        voxel_features = self.models["point_fusion"](point_mean)
        voxel_rgb, _ = scatter_mean_by_owner(
            observations.source_rgb.float(),
            observations.owner,
            observations.voxel_count,
        )
        voxel_offset, _ = scatter_mean_by_owner(
            observations.point_ndc_offset.float(),
            observations.owner,
            observations.voxel_count,
            weights=observations.confidence.float().clamp_min(0),
        )
        args = self._voxel_geometry_args()
        plane_depths = torch.stack(
            [
                build_planes_depth(args, observations.coords.device, intrinsic)
                for intrinsic in plane_intrinsics
            ]
        )
        plane_sizes = torch.empty_like(plane_depths)
        plane_sizes[:, 0] = plane_depths[:, 1] - plane_depths[:, 0]
        plane_sizes[:, -1] = plane_depths[:, -1] - plane_depths[:, -2]
        plane_sizes[:, 1:-1] = 0.5 * (
            plane_depths[:, 2:] - plane_depths[:, :-2]
        )
        batch_ids = observations.coords[:, 0].long()
        planes = observations.coords[:, 1].long()
        condition = torch.cat(
            [
                (voxel_rgb - 0.5) / 0.28209479177387814,
                plane_depths[batch_ids, planes].clamp_min(1e-8).log()[:, None],
                plane_sizes[batch_ids, planes].clamp_min(1e-8).log()[:, None],
                voxel_offset,
            ],
            dim=-1,
        )
        voxel_features = self.models["voxel_condition"](
            voxel_features, condition
        )
        return (
            sp.SparseTensor(voxel_features.float(), observations.coords),
            observations,
            SimpleNamespace(rgb=voxel_rgb, offset=voxel_offset),
        )

    def _aggregate_resolution_features(
        self, *, images, observations, sampler, fusion
    ):
        sampled = sampler(images=images, observations=observations)
        points = fusion(sampled.local_features, sampled.context_features)
        weights = (
            sampled.confidence.float().clamp_min(0)
            if self.use_confidence_weight
            else None
        )
        voxels, visible = scatter_mean_by_owner(
            points,
            sampled.owner,
            sampled.voxel_count,
            weights=weights,
        )
        if not bool(visible.all()):
            raise RuntimeError("A retained voxel has no image observation")
        return voxels

    def _forward_4k_gaussians(self, batch):
        """冻结A/B两阶段，只为4K分支保留梯度。"""
        self._set_scene_spatial_size(
            batch["x_ref_image"],
            batch["x_2k_ref_image"],
            batch["x_4k_ref_image"],
        )
        plane_intrinsics = self._plane_intrinsics(
            batch["x_image_intrinsic"], batch["x_ref_view_idx"]
        )
        with torch.no_grad():
            sparse_input, observations, initialization = self._build_network_a_input(
                batch, plane_intrinsics
            )
            latent, _, _ = self.models["encoder"](
                sparse_input, sample_posterior=False, return_raw=True
            )
            features_a = self._module(self.models["decoder"]).forward_features(latent)
            if not torch.equal(features_a.coords, observations.coords):
                raise RuntimeError("Network A changed sparse row order")
            raw_a = self._module(self.models["decoder"]).predict_gaussians(features_a)
            opacity_a = self.composer.opacity_from_raw(
                raw_a.feats, num_heads=1, channels_per_head=14
            ).squeeze(1)
            keep = opacity_a >= self.network_a_min_opacity
            if not bool(keep.any()):
                raise RuntimeError("Network-A opacity filter removed every voxel")
            observations = filter_observations_by_voxel_mask(observations, keep)
            features_a = sp.SparseTensor(
                features_a.feats[keep].detach(), features_a.coords[keep]
            )
            initialization = SimpleNamespace(
                rgb=initialization.rgb[keep], offset=initialization.offset[keep]
            )

            features_2k = self._aggregate_resolution_features(
                images=batch["x_2k_ref_image"],
                observations=observations,
                sampler=self.image_2k_sampler,
                fusion=self.models["image_2k_point_fusion"],
            )
            features_b = self.models["image_2k_voxel_refiner"](
                features_a, features_2k
            )
            features_b = features_b.replace(features_b.feats.detach())

        features_4k = self._aggregate_resolution_features(
            images=batch["x_4k_ref_image"],
            observations=observations,
            sampler=self.image_4k_sampler,
            fusion=self.training_models["image_4k_point_fusion"],
        )
        features_c = self.training_models["image_4k_voxel_refiner"](
            features_b, features_4k
        )
        raw_4k = self.training_models["image_4k_gaussian_head"](features_c)
        if raw_4k.feats.shape[-1] % 59 != 0 or not torch.equal(
            raw_4k.coords, observations.coords
        ):
            raise RuntimeError(
                "4K Gaussian output must stay row-aligned and use 59 channels "
                "per Gaussian"
            )
        return SimpleNamespace(
            raw=raw_4k,
            feature_4k=features_c,
            observations=observations,
            feature_2k=features_b,
            initialization=initialization,
            plane_intrinsics=plane_intrinsics,
            voxel_count_before=int(keep.numel()),
            voxel_count_after=int(keep.sum().item()),
        )

    def _compose_scene_gaussians(self, prediction, batch_idx, raw_sparse=None):
        """把指定阶段的 raw Gaussian 解码到同一 frustum/world 空间。"""
        raw_sparse = prediction.raw if raw_sparse is None else raw_sparse
        chosen = raw_sparse.coords[:, 0].long() == batch_idx
        raw = raw_sparse.feats[chosen]
        if raw.shape[-1] % 59:
            raise RuntimeError(
                f"Invalid SH-3 Gaussian width {raw.shape[-1]} (expected 59 * H)"
            )
        num_heads = raw.shape[-1] // 59
        rgb = prediction.initialization.rgb[chosen].to(raw.dtype)
        base_channels = num_heads * 14
        base = raw[:, :base_channels].reshape(-1, num_heads, 14)
        base = torch.cat(
            [
                base[:, :, :3]
                + (rgb[:, None, :] - 0.5) / 0.28209479177387814,
                base[:, :, 3:],
            ],
            dim=-1,
        )
        raw = torch.cat(
            [
                base.reshape(-1, base_channels),
                raw[:, base_channels:],
            ],
            dim=-1,
        )
        self.fg_model.set_scene_plane_geometry(
            prediction.plane_intrinsics[batch_idx]
        )
        features, coords = self.composer.compose_multi_gaussian_feats(
            raw_sparse.coords[chosen, 1:],
            raw,
            num_heads=num_heads,
            channels_per_head=14,
            sh_degree=3,
            base_offsets=prediction.initialization.offset[chosen],
        )
        finite = torch.isfinite(features).all(1) & torch.isfinite(coords).all(1)
        if not bool(finite.any()):
            raise RuntimeError("No finite 4K Gaussian is available")
        return features[finite], coords[finite]

    @staticmethod
    def _unpack_covariance(covariance):
        matrix = covariance.new_zeros((covariance.shape[0], 3, 3))
        matrix[:, 0, 0] = covariance[:, 0]
        matrix[:, 0, 1] = matrix[:, 1, 0] = covariance[:, 1]
        matrix[:, 0, 2] = matrix[:, 2, 0] = covariance[:, 2]
        matrix[:, 1, 1] = covariance[:, 3]
        matrix[:, 1, 2] = matrix[:, 2, 1] = covariance[:, 4]
        matrix[:, 2, 2] = covariance[:, 5]
        return matrix

    def _render_4k_view(self, c2frustum, intrinsic, height, width):
        covariance = self.fg_model.get_covariance_precomp
        if covariance is None:
            covars = None
            quaternions = self.fg_model.get_rotation
            scales = self.fg_model.get_scaling
        else:
            covars = self._unpack_covariance(covariance)
            quaternions = scales = None
        fx, fy, cx, cy = intrinsic.float()
        camera_matrix = torch.eye(3, device=intrinsic.device, dtype=torch.float32)
        camera_matrix[0, 0], camera_matrix[1, 1] = fx, fy
        camera_matrix[0, 2], camera_matrix[1, 2] = cx, cy
        image, _, info = gsplat_rasterization(
            means=self.fg_model.get_xyz,
            quats=quaternions,
            scales=scales,
            opacities=self.fg_model.get_opacity.squeeze(-1),
            colors=self.fg_model.get_features,
            viewmats=torch.linalg.inv(c2frustum.float()).unsqueeze(0),
            Ks=camera_matrix.unsqueeze(0),
            width=int(width),
            height=int(height),
            near_plane=0.01,
            far_plane=500.0,
            radius_clip=0.1,
            sh_degree=int(self.fg_model.active_sh_degree),
            # 4K 全幅渲染必须使用 packed 路径，只保存当前视角真正可见的
            # Gaussian 投影，避免构造 camera × all-Gaussians 的稠密中间量。
            packed=True,
            # packed gsplat 的 background 不带 camera 维。
            backgrounds=self.fg_model.get_xyz.new_zeros((3,)),
            rasterize_mode="classic",
            covars=covars,
        )
        radii = info["radii"]
        return SimpleNamespace(
            image=image[0].permute(2, 0, 1).clamp(0.0, 1.0),
            projected=(radii.reshape(-1) > 0).sum(),
        )

    def _clear_gaussians(self, device):
        """释放rasterizer持有的当前scene Gaussian。"""
        self.fg_model._xyz = torch.empty((0, 3), device=device)
        self.fg_model._features_dc = torch.empty((0, 1, 3), device=device)
        self.fg_model._features_rest = torch.empty((0, 3, 3), device=device)
        self.fg_model._opacity = torch.empty((0, 1), device=device)
        self.fg_model._scaling = torch.empty((0, 3), device=device)
        self.fg_model._rotation = torch.empty((0, 4), device=device)
        self.fg_model._covariance_precomp = None

    def _crop_render_supervision(self, target, mask, intrinsic):
        """随机裁出保持原始4K像素尺度的监督窗口，并同步平移主点。"""
        if self.render_crop_size is None:
            return (
                target,
                mask,
                intrinsic,
                target.shape[-2],
                target.shape[-1],
                0,
                0,
            )
        height, width = target.shape[-2:]
        crop_h = min(self.render_crop_size[0], height)
        crop_w = min(self.render_crop_size[1], width)
        if mask is not None and bool((mask > 0).any()):
            valid = torch.nonzero(mask[0] > 0, as_tuple=False)
            point = valid[
                torch.randint(valid.shape[0], (), device=target.device)
            ]
            y, x = (int(value.item()) for value in point)
            top = min(max(y - crop_h // 2, 0), height - crop_h)
            left = min(max(x - crop_w // 2, 0), width - crop_w)
        else:
            top = int(
                torch.randint(
                    height - crop_h + 1, (), device=target.device
                ).item()
            )
            left = int(
                torch.randint(
                    width - crop_w + 1, (), device=target.device
                ).item()
            )
        target = target[:, top : top + crop_h, left : left + crop_w]
        if mask is not None:
            mask = mask[:, top : top + crop_h, left : left + crop_w]
        intrinsic = intrinsic.clone()
        intrinsic[2] -= left
        intrinsic[3] -= top
        return target, mask, intrinsic, crop_h, crop_w, top, left

    def training_losses(self, **batch):
        """用Dataset已选定的4K target计算masked rendering loss。"""
        required = (
            "pcd",
            "frustum_mask",
            "pcd_conf",
            "x_ref_image",
            "x_2k_ref_image",
            "x_4k_ref_image",
            "x_image_intrinsic",
            "x_c2w",
            "x_ref_view_idx",
            "x_2k_target_ref_image",
            "x_2k_target_image_intrinsic",
            "x_4k_target_ref_image",
            "x_4k_target_image_intrinsic",
            "x_target_c2w",
        )
        missing = [name for name in required if batch.get(name) is None]
        if missing:
            raise RuntimeError(f"4K trainer missing batch keys: {missing}")

        targets = batch["x_4k_target_ref_image"]
        masks = batch.get("x_4k_target_render_mask")
        local_empty = masks is not None and not bool((masks > 0).any())
        if self.logger_and_check.should_skip_for_empty_supervision(
            local_empty, targets.device, sample_paths=batch.get("x_path")
        ):
            return {"loss": targets.new_zeros((), dtype=torch.float32)}, {
                "_skip_optimizer_step": True,
                "skipped_empty_supervision": 1,
            }

        prediction = self._forward_4k_gaussians(batch)
        batch_size, view_count = targets.shape[:2]
        height, width = map(int, targets.shape[-2:])
        context_c2w = self.camera_utils.view_poses_as_tensor(
            batch["x_c2w"],
            batch_size,
            batch["x_c2w"].shape[1],
            device=targets.device,
        )
        target_c2w = self.camera_utils.view_poses_as_tensor(
            batch["x_target_c2w"], batch_size, view_count, device=targets.device
        )
        target_intrinsics = self.camera_utils.view_intrinsics_as_tensor(
            batch["x_4k_target_image_intrinsic"],
            batch_size,
            view_count,
            device=targets.device,
        )
        targets_2k = batch["x_2k_target_ref_image"]
        target_intrinsics_2k = self.camera_utils.view_intrinsics_as_tensor(
            batch["x_2k_target_image_intrinsic"],
            batch_size,
            view_count,
            device=targets.device,
        )
        ref_indices = batch["x_ref_view_idx"].reshape(batch_size, -1)

        total = prediction.raw.feats.new_zeros(())
        mse_total = total.clone()
        ssim_total = total.clone()
        lpips_total = total.clone()
        high_freq_total = total.clone()
        rendered_views = 0
        projected_total = 0
        previews = []
        previews_2k = []
        raw_2k_preview = None
        local_render_oom = False
        for batch_idx in range(batch_size):
            features, coords = self._compose_scene_gaussians(prediction, batch_idx)
            self.fg_model.load_planes2gs(
                features,
                coords,
                sh_degree=3,
                scales_are_ndc=self.render_scales_are_ndc,
            )
            base_idx = int(ref_indices[batch_idx, 0].item())
            frustum_w2c = torch.linalg.inv(context_c2w[batch_idx, base_idx])
            for view_idx in range(view_count):
                mask = None if masks is None else masks[batch_idx, view_idx]
                if mask is not None and not bool((mask > 0).any()):
                    continue
                target, mask, intrinsic, render_h, render_w, crop_top, crop_left = (
                    self._crop_render_supervision(
                        targets[batch_idx, view_idx],
                        mask,
                        target_intrinsics[batch_idx, view_idx],
                    )
                )
                if mask is not None and not bool((mask > 0).any()):
                    continue
                c2frustum = frustum_w2c @ target_c2w[batch_idx, view_idx]
                try:
                    render = self._render_4k_view(
                        c2frustum,
                        intrinsic,
                        render_h,
                        render_w,
                    )
                    terms = self.loss_engine.highres_render_loss(
                        render.image,
                        target,
                        mask,
                        mse_weight=self.render_mse_weight,
                        lpips_weight=self.render_lpips_weight,
                        ssim_weight=self.render_ssim_weight,
                        high_freq_weight=self.render_high_freq_weight,
                        return_components=True,
                    )
                except RuntimeError as error:
                    if isinstance(error, torch.OutOfMemoryError) or (
                        "out of memory" in str(error).lower()
                    ):
                        local_render_oom = True
                        self._clear_gaussians(prediction.raw.feats.device)
                        torch.cuda.empty_cache()
                        break
                    raise
                total = total + terms["loss"]
                mse_total = mse_total + terms["mse"]
                ssim_total = ssim_total + terms["ssim"]
                lpips_total = lpips_total + terms["lpips"]
                high_freq_total = high_freq_total + terms["high_freq"]
                rendered_views += 1
                projected_total += int(render.projected.detach().item())

                preview_due = (
                    batch_idx == 0
                    and len(previews) < self.render_preview_views
                    and self.render_preview_interval > 0
                    and (int(self.step) + 1) % self.render_preview_interval == 0
                )
                if preview_due:
                    reference = self.loss_engine.prepare_highres_reference(
                        target, render.image
                    )
                    if mask is None:
                        resized_mask = torch.ones_like(render.image[:1])
                    else:
                        resized_mask = F.interpolate(
                            mask[None].float(),
                            size=render.image.shape[-2:],
                            mode="nearest",
                        )[0]
                    predicted, reference, resized_mask = self.loss_engine.mask_render_pair(
                        render.image, reference, resized_mask
                    )
                    previews.append(
                        (reference.detach(), predicted.detach(), resized_mask.detach())
                    )
                    with torch.no_grad():
                        if raw_2k_preview is None:
                            raw_2k_preview = self._module(
                                self.models["image_2k_gaussian_head"]
                            )(prediction.feature_2k)
                        features_2k, coords_2k = self._compose_scene_gaussians(
                            prediction, batch_idx, raw_2k_preview
                        )
                        self.fg_model.load_planes2gs(
                            features_2k,
                            coords_2k,
                            sh_degree=3,
                            scales_are_ndc=self.render_scales_are_ndc,
                        )
                        full_2k_h, full_2k_w = targets_2k.shape[-2:]
                        scale_y = full_2k_h / float(height)
                        scale_x = full_2k_w / float(width)
                        crop_2k_top = round(crop_top * scale_y)
                        crop_2k_left = round(crop_left * scale_x)
                        crop_2k_h = max(1, round(render_h * scale_y))
                        crop_2k_w = max(1, round(render_w * scale_x))
                        intrinsic_2k = target_intrinsics_2k[
                            batch_idx, view_idx
                        ].clone()
                        intrinsic_2k[2] -= crop_2k_left
                        intrinsic_2k[3] -= crop_2k_top
                        render_2k = self._render_4k_view(
                            c2frustum,
                            intrinsic_2k,
                            crop_2k_h,
                            crop_2k_w,
                        )
                        predicted_2k = F.interpolate(
                            render_2k.image[None],
                            size=(render_h, render_w),
                            mode="bilinear",
                            align_corners=False,
                        )[0]
                        predicted_2k, _, _ = self.loss_engine.mask_render_pair(
                            predicted_2k, reference, resized_mask
                        )
                        previews_2k.append(predicted_2k.detach())
                        # 2K 对照临时替换了 FGModel scene；恢复 4K scene，
                        # 保证未来配置多个 target view 时后续监督仍渲染4K结果。
                        self.fg_model.load_planes2gs(
                            features,
                            coords,
                            sh_degree=3,
                            scales_are_ndc=self.render_scales_are_ndc,
                        )
            if local_render_oom:
                break

        if self.logger_and_check.should_skip_for_render_oom(
            local_render_oom,
            prediction.raw.feats.device,
            sample_paths=batch.get("x_path"),
        ):
            self._clear_gaussians(prediction.raw.feats.device)
            return {"loss": prediction.raw.feats.sum() * 0.0}, {
                "_skip_optimizer_step": True,
                "skipped_render_oom": 1,
            }

        if self.logger_and_check.should_skip_for_empty_supervision(
            rendered_views == 0,
            prediction.raw.feats.device,
            sample_paths=batch.get("x_path"),
        ):
            self._clear_gaussians(prediction.raw.feats.device)
            return {"loss": prediction.raw.feats.sum() * 0.0}, {
                "_skip_optimizer_step": True,
                "skipped_empty_supervision": 1,
            }
        divisor = float(rendered_views)
        self._save_render_preview(previews, previews_2k)
        return {
            "loss": total / divisor,
            "render_4k": total / divisor,
            "mse_4k": mse_total / divisor,
            "ssim_4k": ssim_total / divisor,
            "lpips_4k": lpips_total / divisor,
            "high_freq_4k": high_freq_total / divisor,
        }, {
            "voxels": prediction.raw.feats.shape[0],
            "gaussians": prediction.raw.feats.shape[0],
            "render_views": rendered_views,
            "projected_gaussians_mean": projected_total / divisor,
            "network_a_voxels_before_filter": prediction.voxel_count_before,
            "network_a_voxels_after_filter": prediction.voxel_count_after,
        }

    @torch.no_grad()
    def _save_render_preview(self, previews, previews_2k):
        if not previews:
            return
        comparisons = [
            torch.cat([reference, predicted], dim=-1)
            for reference, predicted, _ in previews
        ]
        panel = torch.cat(comparisons, dim=-2)
        if max(panel.shape[-2:]) > self.render_preview_long_side:
            scale = self.render_preview_long_side / max(panel.shape[-2:])
            panel = F.interpolate(
                panel[None],
                scale_factor=scale,
                mode="bilinear",
                align_corners=False,
            )[0]
        self._last_preview = panel
        if not self.is_master:
            return
        stem, extension = os.path.splitext(self.render_preview_filename)
        extension = extension or ".png"
        for index, comparison in enumerate(comparisons):
            suffix = "" if index == 0 else f"_view{index + 1:02d}"
            save_image(
                comparison.float().cpu(),
                os.path.join(self.output_dir, f"{stem}{suffix}{extension}"),
            )
        reference, predicted, mask = previews[0]
        error = (predicted - reference).abs().mul(mask).mul(4).clamp(0, 1)
        save_image(
            error.float().cpu(),
            os.path.join(self.output_dir, f"{stem}_loss{extension}"),
        )
        if previews_2k:
            for index, predicted_2k in enumerate(previews_2k):
                suffix = "" if index == 0 else f"_view{index + 1:02d}"
                save_image(
                    predicted_2k.float().cpu(),
                    os.path.join(
                        self.output_dir,
                        f"{stem}_2k_upscaled{suffix}{extension}",
                    ),
                )
            comparison = torch.cat([previews[0][1], previews_2k[0]], dim=-1)
            save_image(
                comparison.float().cpu(),
                os.path.join(
                    self.output_dir,
                    f"{stem}_4k_vs_2k_upscaled{extension}",
                ),
            )

    @torch.no_grad()
    def run_snapshot(self, num_samples, batch_size=1, verbose=False, **kwargs):
        """复用最近一次训练预览，不额外执行冻结的A/B模型。"""
        if self._last_preview is None:
            return {}
        count = max(1, int(num_samples))
        return {
            "render_4k": {
                "value": self._last_preview[None]
                .expand(count, -1, -1, -1)
                .contiguous(),
                "type": "image",
            }
        }

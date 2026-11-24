from __future__ import annotations
from contextlib import nullcontext
from types import SimpleNamespace
import torch
import torch.distributed as dist
from gsplat import rasterization as gsplat_rasterization
from ...models.gaussian_error_attributer import (
    GaussianErrorAttributer,
    GaussianErrorAttributer_bypixel2voxel,
)
from ...models.multiviewfusion import scatter_mean_by_owner
from ...modules import sparse as sp
from ...representations.frustumgs import FGModel, FG_Composer
from ...representations.frustumgs.voxel_geometry import build_planes_depth
from ..basic import BasicTrainer
from ..camera_utils import CameraUtils
from .construct_featured_voxel import (
    DepthPointVoxelFeatureSampler,
    FrustumDinoFeatureBackend,
    FrustumMobileNetFeatureBackend,
    HighResolutionFeatureBackend,
    SourcePointFeatureSampler,
    filter_observations_by_voxel_mask,
)
from .loss_utils import LossEngine
from .error_refiner_preview import save_error_refiner_preview
from .checker_utils import LoggerAndCheck


class GaussianErrorRefinerTrainer4K(BasicTrainer):
    """960P -> 2K -> 4K -> iterative render-error refinement.

    Backbone and Gaussian heads are frozen. Only the error-conditioned sparse
    U-Net is trained. Sparse rows keep the original 960P voxel correspondence.
    """

    _HAS_TRAINABLE_OUTPUT_HEAD = False
    _NETWORK_A_KEYS = (
        "cnn_feature",
        "dino_feature",
        "cnn_dino_fusion",
        "context_feature_residual",
        "point_fusion",
        "voxel_condition",
        "encoder",
        "decoder",
        "image_2k_local_feature",
        "image_2k_context_feature",
        "image_2k_point_fusion",
        "image_2k_voxel_refiner",
        "image_2k_gaussian_head",
        "image_4k_point_fusion",
        "image_4k_voxel_refiner",
        "image_4k_gaussian_head",
    )
    _REFINER_KEYS = ("gaussian_error_voxel_refiner",)
    _TRAINABLE_KEYS = _REFINER_KEYS
    _CONTEXT_IMAGE_KEY = "x_4k_ref_image"
    _CONTEXT_INTRINSIC_KEY = "x_4k_image_intrinsic"
    _CONTEXT_MASK_KEY = "x_4k_render_mask"
    _TARGET_IMAGE_KEY = "x_4k_target_ref_image"
    _TARGET_INTRINSIC_KEY = "x_4k_target_image_intrinsic"
    _TARGET_MASK_KEY = "x_4k_target_render_mask"
    _ADDITIONAL_REQUIRED_KEYS = (
        "x_ref_image",
        "x_image_intrinsic",
        "x_2k_ref_image",
        "x_2k_image_intrinsic",
    )

    def __init__(
        self,
        models,
        dataset,
        *,
        refinement_iterations=3,
        random_refinement_iterations=False,
        feature_view_chunk_size=1,
        use_confidence_weight=False,
        network_a_min_opacity=0.0,
        render_crop_size=(1024, 1920),
        **kwargs,
    ):
        self.render_crop_size = None if render_crop_size is None else tuple(render_crop_size)
        self.refinement_iterations = max(1, int(refinement_iterations))
        self.random_refinement_iterations = bool(random_refinement_iterations)
        self.feature_view_chunk_size = max(1, int(feature_view_chunk_size))
        self.use_confidence_weight = bool(use_confidence_weight)
        self.network_a_min_opacity = float(network_a_min_opacity)
        self._initialize_common(models, dataset, **kwargs)
        local = self.models["image_2k_local_feature"]
        context = self.models["image_2k_context_feature"]
        self.image_2k_backends = self._make_image_backends(
            local, context, factor=2, local_channels=64
        )
        self.image_4k_backends = self._make_image_backends(
            local, context, factor=4, local_channels=256
        )
        self.image_2k_sampler = SourcePointFeatureSampler(
            local_backend=self.image_2k_backends[0],
            context_backend=self.image_2k_backends[1],
        )
        self.image_4k_sampler = SourcePointFeatureSampler(
            local_backend=self.image_4k_backends[0],
            context_backend=self.image_4k_backends[1],
        )

    def _initialize_common(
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
        use_multiview_feature=True,
        error_attribution_mode="gaussian",
        render_mse_weight=1.0,
        render_lpips_weight=0.5,
        render_ssim_weight=0.5,
        preview_interval=50,
        preview_max_views=3,
        preview_on_start=True,
        preview_thumbnail_side=960,
        render_scales_are_ndc=True,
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
        required = set(self._NETWORK_A_KEYS) | set(self._REFINER_KEYS)
        missing = sorted(required - set(models))
        if missing:
            raise RuntimeError(f"{type(self).__name__} missing models: {missing}")
        for model in models.values():
            model.requires_grad_(False)
            model.eval()
        for name in self._TRAINABLE_KEYS:
            models[name].requires_grad_(True)
            models[name].train()
        self.num_plane = int(num_plane)
        self.first_level_num_plane = int(first_level_num_plane)
        self.first_level_scale = float(first_level_scale)
        self.far_scale = float(far_scale)
        self.delta_M = int(delta_M)
        self.near_scale = float(near_scale)
        self.plane_sampling_mode = str(plane_sampling_mode).lower()
        self.frustum_plane_resolution = str(frustum_plane_resolution).lower()
        if self.frustum_plane_resolution not in {"quarter", "half", "full"}:
            raise ValueError("frustum_plane_resolution must be quarter, half or full")
        self.voxel_center_offset = float(voxel_center_offset)
        self.pointfusion_max_points_per_voxel = int(pointfusion_max_points_per_voxel)
        self.point_conf_threshold = float(point_conf_threshold)
        self.use_multiview_feature = bool(use_multiview_feature)
        self.error_attribution_mode = str(error_attribution_mode).lower()
        attributer_types = {
            "gaussian": GaussianErrorAttributer,
            "pixel2voxel": GaussianErrorAttributer_bypixel2voxel,
        }
        if self.error_attribution_mode not in attributer_types:
            raise ValueError(
                f"error_attribution_mode must be 'gaussian' or 'pixel2voxel', got {error_attribution_mode!r}"
            )
        self.render_mse_weight = float(render_mse_weight)
        self.render_lpips_weight = float(render_lpips_weight)
        self.render_ssim_weight = float(render_ssim_weight)
        self.preview_on_start = bool(preview_on_start)
        self._preview_start_done = False
        self._pending_preview = None
        self.preview_interval = max(0, int(preview_interval))
        self.preview_max_views = max(1, int(preview_max_views))
        self.preview_thumbnail_side = max(64, int(preview_thumbnail_side))
        self.render_scales_are_ndc = bool(render_scales_are_ndc)
        self.plane_h = self.plane_w = None
        self.image_h = self.image_w = None
        super().__init__(models, dataset, **kwargs)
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
        self.camera_utils = CameraUtils(plane_w=None, plane_h=None, image_w=None, image_h=None)
        self.error_attributer = attributer_types[self.error_attribution_mode](
            self.models["cnn_feature"], output_dtype="float16"
        )
        self.loss_engine = LossEngine(self)
        self.logger_and_check = LoggerAndCheck(self)

    @staticmethod
    def _module(model):
        while hasattr(model, "module"):
            model = model.module
        return model

    def _plane_intrinsics(self, image_intrinsics, ref_view_indices):
        batch_size = image_intrinsics.shape[0]
        refs = ref_view_indices.reshape(-1).long()
        if refs.numel() != batch_size:
            raise RuntimeError("one base-view index is required per scene")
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
        images = batch["x_ref_image"]
        view_indices = torch.arange(images.shape[1], device=images.device, dtype=torch.long)[
            None
        ].expand(images.shape[0], -1)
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
            multiview_feature_maps=batch.get("x_multiview_feature"),
        )
        visual = self.models["cnn_dino_fusion"](
            observations.cnn_features, observations.dino_features
        )
        if self.use_multiview_feature:
            visual = self.models["context_feature_residual"](
                visual, observations.multiview_features
            )
        depth_voxel_visual, _ = scatter_mean_by_owner(
            visual, observations.owner, observations.voxel_count
        )
        points = torch.cat([visual, observations.extra_features.to(visual.dtype)], dim=-1)
        if points.shape[1] != 202:
            raise RuntimeError(
                f"Network-A point feature must be [T,202], got {tuple(points.shape)}"
            )
        point_mean, _ = scatter_mean_by_owner(points, observations.owner, observations.voxel_count)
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
        plane_sizes[:, 1:-1] = 0.5 * (plane_depths[:, 2:] - plane_depths[:, :-2])
        batch_ids = observations.coords[:, 0].long()
        planes = observations.coords[:, 1].long()
        condition = torch.cat(
            [
                (voxel_rgb - 0.5) / 0.28209479177387814,
                plane_depths[batch_ids, planes].clamp_min(1e-08).log()[:, None],
                plane_sizes[batch_ids, planes].clamp_min(1e-08).log()[:, None],
                voxel_offset,
            ],
            dim=-1,
        )
        voxel_features = self.models["voxel_condition"](voxel_features, condition)
        sparse_input = sp.SparseTensor(voxel_features.float(), observations.coords)
        initialization = SimpleNamespace(
            rgb=voxel_rgb, offset=voxel_offset, depth_voxel_visual=depth_voxel_visual
        )
        return (sparse_input, observations, initialization)

    def _compose_scene(self, raw, initialization, plane_intrinsic, batch_idx):
        chosen = raw.coords[:, 0].long() == batch_idx
        values = raw.feats[chosen]
        rgb = initialization.rgb[chosen].to(values.dtype)
        values = torch.cat(
            [values[:, :3] + (rgb - 0.5) / 0.28209479177387814, values[:, 3:]], dim=-1
        )
        self.fg_model.set_scene_plane_geometry(plane_intrinsic)
        features, coords = self.composer.compose_multi_gaussian_feats(
            raw.coords[chosen, 1:],
            values,
            num_heads=1,
            channels_per_head=14,
            sh_degree=3,
            base_offsets=initialization.offset[chosen],
        )
        if features.shape[0] != int(chosen.sum()) or not (
            torch.isfinite(features).all() and torch.isfinite(coords).all()
        ):
            raise RuntimeError("composed Gaussian must remain finite and row-aligned")
        return (features, coords)

    def _prediction_scene(self, prediction, batch_idx):
        """Return the final composed Gaussian for one batch item."""
        return self._compose_scene(
            prediction.raw,
            prediction.initialization,
            prediction.plane_intrinsics[batch_idx],
            batch_idx,
        )

    def _baseline_scene(self, prediction, batch_idx):
        """Return the frozen Network-A Gaussian used by preview comparison."""
        return self._compose_scene(
            prediction.parent_raw,
            prediction.initialization,
            prediction.plane_intrinsics[batch_idx],
            batch_idx,
        )

    def _detached_preview_prediction(self, prediction):
        """仅保留 optimizer step 后重新渲染预览所需的数据。"""
        return SimpleNamespace(
            raw=sp.SparseTensor(prediction.raw.feats.detach(), prediction.raw.coords),
            parent_raw=sp.SparseTensor(
                prediction.parent_raw.feats.detach(), prediction.parent_raw.coords
            ),
            initialization=SimpleNamespace(
                rgb=prediction.initialization.rgb.detach(),
                offset=prediction.initialization.offset.detach(),
            ),
            plane_intrinsics=prediction.plane_intrinsics.detach(),
        )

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

    def _render_view(self, c2frustum, intrinsic, height, width):
        covariance = self.fg_model.get_covariance_precomp
        if covariance is None:
            covars = None
            quaternions = self.fg_model.get_rotation
            scales = self.fg_model.get_scaling
        else:
            covars = self._unpack_covariance(covariance)
            quaternions = scales = None
        fx, fy, cx, cy = intrinsic.float()
        camera = torch.eye(3, device=intrinsic.device, dtype=torch.float32)
        camera[0, 0], camera[1, 1] = (fx, fy)
        camera[0, 2], camera[1, 2] = (cx, cy)
        image, alpha, info = gsplat_rasterization(
            means=self.fg_model.get_xyz,
            quats=quaternions,
            scales=scales,
            opacities=self.fg_model.get_opacity.squeeze(-1),
            colors=self.fg_model.get_features,
            viewmats=torch.linalg.inv(c2frustum.float()).unsqueeze(0),
            Ks=camera.unsqueeze(0),
            width=int(width),
            height=int(height),
            near_plane=0.01,
            far_plane=500.0,
            radius_clip=0.1,
            sh_degree=int(self.fg_model.active_sh_degree),
            packed=False,
            backgrounds=self.fg_model.get_xyz.new_zeros((1, 3)),
            rasterize_mode="classic",
            covars=covars,
        )
        return SimpleNamespace(
            image=image[0].permute(2, 0, 1).clamp(0.0, 1.0),
            alpha=alpha[0, ..., 0],
            projected=(info["radii"][0] > 0).any(dim=-1).sum(),
        )

    def _attribute_context_error(
        self,
        batch,
        raw,
        observations,
        initialization,
        plane_intrinsics,
        *,
        image_key,
        intrinsic_key,
        mask_key,
    ):
        """按配置把全部 context 误差转换为逐 voxel feature。"""
        images = batch[image_key]
        batch_size, context_count = images.shape[:2]
        context_c2w = self.camera_utils.view_poses_as_tensor(
            batch["x_c2w"], batch_size, context_count, device=raw.feats.device
        )
        context_intrinsics = self.camera_utils.view_intrinsics_as_tensor(
            batch[intrinsic_key], batch_size, context_count, device=raw.feats.device
        )
        ref_indices = batch["x_ref_view_idx"].reshape(batch_size, -1)
        context_masks = batch.get(mask_key)
        attributed = []
        for batch_idx in range(batch_size):
            scene_voxel_rows = (raw.coords[:, 0] == batch_idx).nonzero(as_tuple=False).flatten()
            if scene_voxel_rows.numel() == 0:
                raise RuntimeError(f"batch item {batch_idx} has no sparse voxel")
            features, coords = self._compose_scene(
                raw, initialization, plane_intrinsics[batch_idx], batch_idx
            )
            self.fg_model.load_planes2gs(
                features, coords, sh_degree=3, scales_are_ndc=self.render_scales_are_ndc
            )
            base_idx = int(ref_indices[batch_idx, 0])
            frustum_w2c = torch.linalg.inv(context_c2w[batch_idx, base_idx])
            attributer_args = {}
            if self.error_attribution_mode == "pixel2voxel":
                point_rows = observations.source_batch == batch_idx
                global_owner = observations.owner[point_rows].long()
                old_to_local = torch.full(
                    (raw.feats.shape[0],), -1, dtype=torch.long, device=raw.feats.device
                )
                old_to_local[scene_voxel_rows] = torch.arange(
                    scene_voxel_rows.numel(), device=raw.feats.device
                )
                local_owner = old_to_local[global_owner]
                if local_owner.numel() == 0 or bool((local_owner < 0).any()):
                    raise RuntimeError("point observations are not aligned with their scene voxels")
                attributer_args["observations"] = SimpleNamespace(
                    source_view=observations.source_view[point_rows],
                    source_grid=observations.source_grid[point_rows],
                    owner=local_owner,
                    confidence=observations.confidence[point_rows],
                    voxel_count=int(scene_voxel_rows.numel()),
                )
            attributed.append(
                self.error_attributer(
                    self.fg_model,
                    camera_to_gaussian=torch.stack(
                        [frustum_w2c @ pose for pose in context_c2w[batch_idx]]
                    ),
                    intrinsics=context_intrinsics[batch_idx],
                    gt_context=images[batch_idx],
                    masks=None if context_masks is None else context_masks[batch_idx],
                    **attributer_args,
                )
            )
        result = torch.cat(attributed, dim=0).detach()
        expected = (raw.feats.shape[0], 205)
        if result.shape != expected:
            raise RuntimeError(
                f"attribution feature must be row-aligned {expected}, got {tuple(result.shape)}"
            )
        return result

    def training_losses(self, **batch):
        required = (
            "pcd",
            "frustum_mask",
            "pcd_conf",
            self._CONTEXT_IMAGE_KEY,
            self._CONTEXT_INTRINSIC_KEY,
            "x_c2w",
            "x_ref_view_idx",
            self._TARGET_IMAGE_KEY,
            self._TARGET_INTRINSIC_KEY,
            "x_target_c2w",
            *self._ADDITIONAL_REQUIRED_KEYS,
        )
        missing = [key for key in required if batch.get(key) is None]
        if missing:
            raise RuntimeError(f"Gaussian error trainer missing batch keys: {missing}")
        target_images = batch[self._TARGET_IMAGE_KEY]
        target_masks = batch.get(self._TARGET_MASK_KEY)
        local_empty = target_masks is not None and (not bool((target_masks > 0).any()))
        if self.logger_and_check.should_skip_for_empty_supervision(
            local_empty, target_images.device, sample_paths=batch.get("x_path")
        ):
            return (
                {"loss": target_images.new_zeros((), dtype=torch.float32)},
                {"_skip_optimizer_step": True, "skipped_empty_supervision": 1},
            )
        prediction = self._forward_refinement(batch)
        preview_due = (
            self.is_master
            and self.preview_interval > 0
            and (
                self.preview_on_start
                and (not self._preview_start_done)
                or (self.step + 1) % self.preview_interval == 0
            )
        )
        preview_views = []
        batch_size, view_count = target_images.shape[:2]
        height, width = map(int, target_images.shape[-2:])
        context_count = batch["x_c2w"].shape[1]
        context_c2w = self.camera_utils.view_poses_as_tensor(
            batch["x_c2w"], batch_size, context_count, device=target_images.device
        )
        target_c2w = self.camera_utils.view_poses_as_tensor(
            batch["x_target_c2w"], batch_size, view_count, device=target_images.device
        )
        target_intrinsics = self.camera_utils.view_intrinsics_as_tensor(
            batch[self._TARGET_INTRINSIC_KEY],
            batch_size,
            view_count,
            device=target_images.device,
        )
        ref_indices = batch["x_ref_view_idx"].reshape(batch_size, -1)
        total = prediction.raw.feats.new_zeros((), dtype=torch.float32)
        mse_total = total.clone()
        ssim_total = total.clone()
        lpips_total = total.clone()
        rendered_views = 0
        projected = 0
        for batch_idx in range(batch_size):
            features, coords = self._prediction_scene(prediction, batch_idx)
            self.fg_model.load_planes2gs(
                features, coords, sh_degree=3, scales_are_ndc=self.render_scales_are_ndc
            )
            base_idx = int(ref_indices[batch_idx, 0])
            frustum_w2c = torch.linalg.inv(context_c2w[batch_idx, base_idx])
            for view_idx in range(view_count):
                mask = None if target_masks is None else target_masks[batch_idx, view_idx]
                if mask is not None and (not bool((mask > 0).any())):
                    continue
                reference, mask, intrinsic = self._crop_supervision(
                    target_images[batch_idx, view_idx],
                    mask,
                    target_intrinsics[batch_idx, view_idx],
                )
                render = self._render_view(
                    frustum_w2c @ target_c2w[batch_idx, view_idx],
                    intrinsic,
                    *reference.shape[-2:],
                )
                terms = self.loss_engine.highres_render_loss(
                    render.image,
                    reference,
                    mask,
                    mse_weight=self.render_mse_weight,
                    lpips_weight=self.render_lpips_weight,
                    ssim_weight=self.render_ssim_weight,
                    return_components=True,
                )
                if preview_due and batch_idx == 0 and (len(preview_views) < self.preview_max_views):
                    preview_views.append(
                        {
                            "view_index": view_idx,
                            "after": render.image.detach(),
                            "reference": reference.detach(),
                            "mask": None if mask is None else mask.detach(),
                            "c2frustum": (frustum_w2c @ target_c2w[batch_idx, view_idx]).detach(),
                            "intrinsic": intrinsic.detach(),
                        }
                    )
                total = total + terms["loss"]
                mse_total = mse_total + terms["mse"]
                ssim_total = ssim_total + terms["ssim"]
                lpips_total = lpips_total + terms["lpips"]
                rendered_views += 1
                projected += int(render.projected.detach())
        if self.logger_and_check.should_skip_for_empty_supervision(
            rendered_views == 0,
            prediction.raw.feats.device,
            sample_paths=batch.get("x_path"),
        ):
            self._pending_preview = None
            return (
                {"loss": prediction.raw.feats.sum() * 0.0},
                {"_skip_optimizer_step": True, "skipped_empty_supervision": 1},
            )
        if preview_views:
            source_paths = batch.get("x_path", "unknown")
            scene_path = (
                source_paths[0] if isinstance(source_paths, (list, tuple)) else source_paths
            )
            self._pending_preview = (
                self._detached_preview_prediction(prediction),
                str(scene_path),
                preview_views,
            )
        divisor = float(rendered_views)
        status = {
            "voxels": int(prediction.raw.feats.shape[0]),
            "gaussians": int(prediction.raw.feats.shape[0]),
            "attribution_channels": 205,
            "render_views": rendered_views,
            "projected_gaussians_mean": projected / divisor,
        }
        status.update(self._prediction_status(prediction))
        return (
            {
                "loss": total / divisor,
                "render": total / divisor,
                "mse": mse_total / divisor,
                "ssim": ssim_total / divisor,
                "lpips": lpips_total / divisor,
            },
            status,
        )

    @torch.no_grad()
    def _save_refinement_preview(self, prediction, scene_path, views):
        """在训练图释放后比较相同 target 上的修正前后结果。"""
        features, coords = self._baseline_scene(prediction, 0)
        self.fg_model.load_planes2gs(
            features, coords, sh_degree=3, scales_are_ndc=self.render_scales_are_ndc
        )
        for view in views:
            height, width = view["reference"].shape[-2:]
            view["before"] = self._render_view(
                view["c2frustum"], view["intrinsic"], height, width
            ).image.detach()
        result = save_error_refiner_preview(
            self.output_dir,
            self.step + 1,
            views,
            loss_engine=self.loss_engine,
            scene_path=scene_path,
            thumbnail_side=self.preview_thumbnail_side,
        )
        if self.writer is not None:
            for key, value in result["summary"].items():
                self.writer.add_scalar(f"refinement_preview/{key}", value, self.step + 1)
        print(
            f"[error-refiner-preview] iter={self.step + 1} views={len(views)} png={result['image_path']} psnr={result['summary']['before_psnr']:.4f}->{result['summary']['after_psnr']:.4f} delta_psnr={result['summary']['delta_psnr']:+.4f} delta_ssim={result['summary']['delta_ssim']:+.5f} delta_lpips={result['summary']['delta_lpips']:+.5f}",
            flush=True,
        )

    def run_step(self, data_list):
        """训练更新完成并释放梯度后，再执行不参与训练的重型预览。"""
        preview_due = self.preview_interval > 0 and (
            self.preview_on_start
            and (not self._preview_start_done)
            or (self.step + 1) % self.preview_interval == 0
        )
        step_log = super().run_step(data_list)
        if preview_due:
            if self.is_master and self._pending_preview is not None:
                prediction, scene_path, views = self._pending_preview
                try:
                    torch.cuda.empty_cache()
                    self._save_refinement_preview(prediction, scene_path, views)
                except torch.OutOfMemoryError as error:
                    print(
                        f"[error-refiner-preview-skip] iter={self.step + 1} reason={error}",
                        flush=True,
                    )
                finally:
                    self._pending_preview = None
                    torch.cuda.empty_cache()
            self._preview_start_done = True
            if self.world_size > 1:
                dist.barrier()
        return step_log

    @torch.no_grad()
    def run_snapshot(self, num_samples, batch_size=1, verbose=False, **kwargs):
        """第一阶段只验证训练主链；preview 在主链稳定后单独接入。"""
        return {}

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
        return (local, context)

    def _set_scene_spatial_size(self, low_images, image_2k, image_4k):
        self.image_h, self.image_w = map(int, low_images.shape[-2:])
        divisor = {"quarter": 4, "half": 2, "full": 1}[self.frustum_plane_resolution]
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

    def _aggregate_resolution_features(self, *, images, observations, sampler, fusion):
        sampled = sampler(images=images, observations=observations)
        points = fusion(sampled.local_features, sampled.context_features)
        weights = sampled.confidence.float().clamp_min(0) if self.use_confidence_weight else None
        voxels, visible = scatter_mean_by_owner(
            points, sampled.owner, sampled.voxel_count, weights=weights
        )
        if not bool(visible.all()):
            raise RuntimeError("A retained voxel has no image observation")
        return voxels

    def _forward_4k_gaussians(self, batch):
        """冻结A/B两阶段，只为4K分支保留梯度。"""
        self._set_scene_spatial_size(
            batch["x_ref_image"], batch["x_2k_ref_image"], batch["x_4k_ref_image"]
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
            features_a = sp.SparseTensor(features_a.feats[keep].detach(), features_a.coords[keep])
            initialization = SimpleNamespace(
                rgb=initialization.rgb[keep], offset=initialization.offset[keep]
            )
            features_2k = self._aggregate_resolution_features(
                images=batch["x_2k_ref_image"],
                observations=observations,
                sampler=self.image_2k_sampler,
                fusion=self.models["image_2k_point_fusion"],
            )
            features_b = self.models["image_2k_voxel_refiner"](features_a, features_2k)
            features_b = features_b.replace(features_b.feats.detach())
        features_4k = self._aggregate_resolution_features(
            images=batch["x_4k_ref_image"],
            observations=observations,
            sampler=self.image_4k_sampler,
            fusion=self.training_models["image_4k_point_fusion"],
        )
        features_c = self.training_models["image_4k_voxel_refiner"](features_b, features_4k)
        raw_4k = self.training_models["image_4k_gaussian_head"](features_c)
        if raw_4k.feats.shape[-1] % 59 != 0 or not torch.equal(raw_4k.coords, observations.coords):
            raise RuntimeError(
                "4K Gaussian output must stay row-aligned and use 59 channels per Gaussian"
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

    def _active_refinement_iterations(self, device):
        """训练时同步随机轮数；推理时始终执行完整轮数。"""
        if self.inference_only or not self.random_refinement_iterations:
            return self.refinement_iterations
        iterations = torch.randint(1, self.refinement_iterations + 1, (1,), device=device)
        if dist.is_available() and dist.is_initialized():
            dist.broadcast(iterations, src=0)
        return int(iterations.item())

    def _prediction_status(self, prediction):
        status = {"refinement_iterations": prediction.refinement_iterations}
        for index, values in enumerate(prediction.iteration_stats, start=1):
            status[f"error_iter{index}_abs_mean"] = values["error_abs_mean"]
            status[f"residual_iter{index}_relative_norm"] = values["residual_relative_norm"]
        return status

    def _crop_supervision(self, reference, mask, intrinsic):
        """保留4K像素尺度裁窗；仅平移主点，不缩放相机焦距。"""
        if self.render_crop_size is None:
            return reference, mask, intrinsic
        height, width = reference.shape[-2:]
        crop_h, crop_w = (
            min(self.render_crop_size[0], height),
            min(self.render_crop_size[1], width),
        )
        top = int(torch.randint(height - crop_h + 1, (), device=reference.device))
        left = int(torch.randint(width - crop_w + 1, (), device=reference.device))
        reference = reference[:, top : top + crop_h, left : left + crop_w]
        if mask is not None:
            mask = mask[:, top : top + crop_h, left : left + crop_w]
        intrinsic = intrinsic.clone()
        intrinsic[2] -= left
        intrinsic[3] -= top
        return reference, mask, intrinsic

    def _forward_refinement(self, batch):
        with torch.no_grad():
            backbone = self._forward_4k_gaussians(batch)
        if backbone.raw.feats.shape[1] != 59:
            raise RuntimeError("Transferred error attribution requires one Gaussian per voxel")
        current = backbone.feature_4k
        iterations = self._active_refinement_iterations(current.feats.device)
        stats = []
        offload = (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if torch.is_grad_enabled() and iterations > 1
            else nullcontext()
        )
        with offload:
            for _ in range(iterations):
                with torch.no_grad():
                    raw = self.models["image_4k_gaussian_head"](current)
                error = self._attribute_context_error(
                    batch,
                    raw,
                    backbone.observations,
                    backbone.initialization,
                    backbone.plane_intrinsics,
                    image_key=self._CONTEXT_IMAGE_KEY,
                    intrinsic_key=self._CONTEXT_INTRINSIC_KEY,
                    mask_key=self._CONTEXT_MASK_KEY,
                )
                previous = current
                current, residual = self.training_models["gaussian_error_voxel_refiner"](
                    current, error, return_residual=True
                )
                stats.append(
                    {
                        "error_abs_mean": float(error.float().abs().mean().detach()),
                        "residual_relative_norm": float(
                            (
                                residual.float().norm()
                                / previous.feats.float().norm().clamp_min(1e-08)
                            ).detach()
                        ),
                    }
                )
        final_raw = self.models["image_4k_gaussian_head"](current)
        if not torch.equal(final_raw.coords, backbone.observations.coords):
            raise RuntimeError("4K error refinement changed sparse row alignment")
        return SimpleNamespace(
            raw=final_raw,
            parent_raw=backbone.raw,
            initialization=backbone.initialization,
            plane_intrinsics=backbone.plane_intrinsics,
            refinement_iterations=iterations,
            iteration_stats=tuple(stats),
            feature_4k=backbone.feature_4k,
            refined_feature_4k=current,
            error_features=error,
            error_residual=residual,
        )

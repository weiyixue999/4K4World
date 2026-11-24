"""把 context 图像误差转换为逐 Gaussian/voxel error feature。"""

from contextlib import nullcontext
import torch
import torch.nn as nn
import torch.nn.functional as F
from gsplat import rasterization as gsplat_rasterization
from .multiviewfusion import scatter_mean_by_owner


class GaussianErrorAttributer(nn.Module):
    """输出与 Gaussian 行对齐的累计误差贡献特征。

    当前主线每个 voxel 只产生一个 Gaussian，所以输出也与 sparse voxel
    一一对应。MobileNet 在构造时绑定并冻结；``forward`` 只接收 Gaussian、
    context camera、GT RGB 和 mask。
    """

    allow_missing_checkpoint = True
    ddp_broadcast_buffers = False

    def __init__(
        self,
        feature_extractor,
        *,
        alpha_threshold=0.0001,
        eps=1e-08,
        near_plane=0.01,
        far_plane=500.0,
        radius_clip=0.1,
        packed=True,
        cnn_amp=True,
        normalize_feature_groups=True,
        feature_norm_eps=1e-06,
        output_dtype="float16",
    ):
        super().__init__()
        if feature_extractor is None:
            raise ValueError("feature_extractor is required")
        self.feature_extractor = feature_extractor
        self.alpha_threshold = float(alpha_threshold)
        self.eps = float(eps)
        self.near_plane = float(near_plane)
        self.far_plane = float(far_plane)
        self.radius_clip = float(radius_clip)
        self.packed = bool(packed)
        self.cnn_amp = bool(cnn_amp)
        self.normalize_feature_groups = bool(normalize_feature_groups)
        self.feature_norm_eps = float(feature_norm_eps)
        self.output_dtype = self._dtype(output_dtype)
        self.cnn_channels = int(getattr(feature_extractor, "out_channels", 0))
        layer_count = len(getattr(feature_extractor, "layer_indices", ()))
        self.loss_feature_channels = (
            3 + self.cnn_channels + 2 * (1 + layer_count)
            if self.cnn_channels > 0 and layer_count > 0
            else None
        )
        for parameter in self.feature_extractor.parameters():
            parameter.requires_grad_(False)
        self.feature_extractor.eval()

    @staticmethod
    def _dtype(value):
        value = str(value).lower()
        types = {
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if value not in types:
            raise ValueError(f"unsupported output_dtype={value!r}")
        return types[value]

    def train(self, mode=True):
        super().train(mode)
        self.feature_extractor.eval()
        return self

    @staticmethod
    def _camera_matrix(intrinsic, device):
        intrinsic = torch.as_tensor(intrinsic, device=device, dtype=torch.float32)
        if intrinsic.shape == (3, 3):
            return intrinsic
        if intrinsic.shape != (4,):
            raise RuntimeError("intrinsic must be [4] or [3,3]")
        fx, fy, cx, cy = intrinsic
        matrix = torch.eye(3, device=device, dtype=torch.float32)
        matrix[0, 0], matrix[1, 1] = (fx, fy)
        matrix[0, 2], matrix[1, 2] = (cx, cy)
        return matrix

    @staticmethod
    def _scaled_camera(matrix, src_hw, dst_hw):
        src_h, src_w = src_hw
        dst_h, dst_w = dst_hw
        scale_x, scale_y = (dst_w / src_w, dst_h / src_h)
        output = matrix.clone()
        output[0, 0] *= scale_x
        output[0, 2] *= scale_x
        output[1, 1] *= scale_y
        output[1, 2] *= scale_y
        return output

    @staticmethod
    def _unpack_covariance(covariance):
        if covariance is None or covariance.shape[-2:] == (3, 3):
            return covariance
        if covariance.ndim != 2 or covariance.shape[1] != 6:
            raise RuntimeError("covariance must be [N,6] or [N,3,3]")
        matrix = covariance.new_zeros((covariance.shape[0], 3, 3))
        matrix[:, 0, 0] = covariance[:, 0]
        matrix[:, 0, 1] = matrix[:, 1, 0] = covariance[:, 1]
        matrix[:, 0, 2] = matrix[:, 2, 0] = covariance[:, 2]
        matrix[:, 1, 1] = covariance[:, 3]
        matrix[:, 1, 2] = matrix[:, 2, 1] = covariance[:, 4]
        matrix[:, 2, 2] = covariance[:, 5]
        return matrix

    @classmethod
    def _gaussian_data(cls, gaussian):
        means = gaussian.get_xyz.detach()
        opacity = gaussian.get_opacity.detach().reshape(-1)
        covariance = getattr(gaussian, "get_covariance_precomp", None)
        if covariance is None:
            covariance = None
            quaternions = gaussian.get_rotation.detach()
            scales = gaussian.get_scaling.detach()
        else:
            covariance = cls._unpack_covariance(covariance.detach())
            quaternions = scales = None
        return {
            "means": means,
            "opacities": opacity,
            "quaternions": quaternions,
            "scales": scales,
            "covariance": covariance,
            "colors": gaussian.get_features.detach(),
            "sh_degree": int(gaussian.active_sh_degree),
        }

    def _rasterize(self, data, colors, view_matrix, camera_matrix, height, width, sh_degree):
        return gsplat_rasterization(
            means=data["means"],
            quats=data["quaternions"],
            scales=data["scales"],
            opacities=data["opacities"],
            colors=colors,
            viewmats=view_matrix[None],
            Ks=camera_matrix[None],
            width=int(width),
            height=int(height),
            near_plane=self.near_plane,
            far_plane=self.far_plane,
            radius_clip=self.radius_clip,
            sh_degree=sh_degree,
            packed=self.packed,
            backgrounds=None,
            rasterize_mode="classic",
            covars=data["covariance"],
        )

    def _cnn_errors(self, prediction, target):
        images = torch.stack((prediction, target))
        mean = images.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = images.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        images = (images - mean) / std
        amp = self.cnn_amp and images.device.type == "cuda"
        amp_context = torch.autocast("cuda", dtype=torch.float16) if amp else nullcontext()
        with torch.no_grad(), amp_context:
            maps = self.feature_extractor(images)
        maps = list(maps) if isinstance(maps, (tuple, list)) else [maps]
        if not maps or any((value.ndim != 4 or value.shape[0] != 2 for value in maps)):
            raise RuntimeError("feature_extractor must return [2,C,H,W] map(s)")
        return [(value[0] - value[1]).float() for value in maps]

    def _attribute(self, data, error, mask, view_matrix, camera_matrix):
        """利用虚拟颜色梯度计算 ``sum_pixel(T*alpha*error)``。"""
        channels, height, width = error.shape
        probe = data["means"].new_zeros((data["means"].shape[0], channels + 1), requires_grad=True)
        rendered, alpha, _ = self._rasterize(
            data, probe, view_matrix, camera_matrix, height, width, None
        )
        alpha = alpha[0, ..., 0].detach()
        valid = mask * (alpha > self.alpha_threshold)
        signal = error * valid[None]
        coverage_signal = valid
        upstream = torch.cat((signal.permute(1, 2, 0), coverage_signal[..., None]), dim=-1)[None]
        result = torch.autograd.grad(
            rendered,
            probe,
            grad_outputs=upstream,
            retain_graph=False,
            create_graph=False,
        )[0].detach()
        return (result[:, :channels], result[:, channels:].clamp_min(0.0))

    @staticmethod
    def _accumulated_feature(numerator, coverage, eps):
        """保留累计贡献；coverage 只用于识别完全不可见的 Gaussian。"""
        return numerator.masked_fill(coverage <= eps, 0.0)

    def _encode_group(self, feature, coverage):
        """归一化一组误差，并保留其归一化前的均值与对数方差。"""
        visible = coverage[:, 0] > self.eps
        if not bool(visible.any()):
            return (feature, feature.new_zeros((feature.shape[0], 2)))
        values = feature[visible].float()
        mean = values.mean()
        variance = values.var(unbiased=False)
        if self.normalize_feature_groups:
            rms = values.square().mean().sqrt()
            feature = feature / rms.clamp_min(self.feature_norm_eps)
        statistics = feature.new_zeros((feature.shape[0], 2))
        statistics[visible, 0] = mean.to(statistics.dtype)
        statistics[visible, 1] = torch.log(variance.clamp_min(self.feature_norm_eps)).to(
            statistics.dtype
        )
        return (feature, statistics)

    @torch.enable_grad()
    def forward(self, gaussian, *, camera_to_gaussian, intrinsics, gt_context, masks=None):
        """生成 ``[N,C_loss]`` sparse-voxel loss feature。

        ``camera_to_gaussian`` 为 context camera 到 Gaussian/base-frustum
        坐标系的变换 ``[V,4,4]``；内参是 GT 分辨率上的像素内参。
        """
        data = self._gaussian_data(gaussian)
        device = data["means"].device
        gt = torch.as_tensor(gt_context, device=device)
        if gt.ndim == 3:
            gt = gt[None]
        gt = gt.float() if gt.is_floating_point() else gt.float().div(255.0)
        if gt.ndim != 4 or gt.shape[1] != 3:
            raise RuntimeError("gt_context must be [V,3,H,W]")
        views, _, image_h, image_w = gt.shape
        poses = torch.as_tensor(camera_to_gaussian, device=device, dtype=torch.float32)
        intrinsics = torch.as_tensor(intrinsics, device=device, dtype=torch.float32)
        if poses.shape != (views, 4, 4):
            raise RuntimeError("camera_to_gaussian must be [V,4,4]")
        if intrinsics.shape not in {(views, 4), (views, 3, 3)}:
            raise RuntimeError("intrinsics must be [V,4] or [V,3,3]")
        if masks is None:
            masks = gt.new_ones((views, 1, image_h, image_w))
        else:
            masks = torch.as_tensor(masks, device=device, dtype=torch.float32)
            if masks.ndim == 3:
                masks = masks[:, None]
            if masks.shape != (views, 1, image_h, image_w):
                raise RuntimeError("masks must be [V,H,W] or [V,1,H,W]")
        count = data["means"].shape[0]
        rgb_num = data["means"].new_zeros((count, 3))
        rgb_cov = data["means"].new_zeros((count, 1))
        cnn_nums = cnn_covs = None
        for view_idx in range(views):
            view_matrix = torch.linalg.inv(poses[view_idx])
            camera = self._camera_matrix(intrinsics[view_idx], device)
            rendered, _, _ = self._rasterize(
                data,
                data["colors"],
                view_matrix,
                camera,
                image_h,
                image_w,
                data["sh_degree"],
            )
            prediction = rendered[0].permute(2, 0, 1).clamp(0.0, 1.0).detach()
            target, mask = (gt[view_idx], masks[view_idx, 0])
            numerator, coverage = self._attribute(
                data, prediction - target, mask, view_matrix, camera
            )
            rgb_num.add_(numerator)
            rgb_cov.add_(coverage)
            errors = self._cnn_errors(prediction, target)
            if cnn_nums is None:
                cnn_nums = [data["means"].new_zeros((count, e.shape[0])) for e in errors]
                cnn_covs = [data["means"].new_zeros((count, 1)) for _ in errors]
            if len(errors) != len(cnn_nums):
                raise RuntimeError("MobileNet output count changed between views")
            for layer, error in enumerate(errors):
                feature_hw = error.shape[-2:]
                feature_mask = F.interpolate(mask[None, None], size=feature_hw, mode="nearest")[
                    0, 0
                ]
                feature_camera = self._scaled_camera(camera, (image_h, image_w), feature_hw)
                numerator, coverage = self._attribute(
                    data, error, feature_mask, view_matrix, feature_camera
                )
                cnn_nums[layer].add_(numerator)
                cnn_covs[layer].add_(coverage)
        normalized_groups = []
        group_statistics = []
        rgb_feature = self._accumulated_feature(rgb_num, rgb_cov, self.eps)
        feature, statistics = self._encode_group(rgb_feature, rgb_cov)
        normalized_groups.append(feature)
        group_statistics.append(statistics)
        for numerator, coverage in zip(cnn_nums or (), cnn_covs or ()):
            feature = self._accumulated_feature(numerator, coverage, self.eps)
            feature, statistics = self._encode_group(feature, coverage)
            normalized_groups.append(feature)
            group_statistics.append(statistics)
        output = torch.cat(normalized_groups + group_statistics, dim=-1)
        if self.loss_feature_channels is None:
            self.loss_feature_channels = int(output.shape[1])
        elif output.shape[1] != self.loss_feature_channels:
            raise RuntimeError(
                f"expected {self.loss_feature_channels} channels, got {output.shape[1]}"
            )
        return output.to(self.output_dtype)


class GaussianErrorAttributer_bypixel2voxel(GaussianErrorAttributer):
    """沿已有 depth-point ownership 把二维误差提升到 sparse voxel。

    与 :class:`GaussianErrorAttributer` 的输出协议相同，区别仅在二维误差
    如何分配到 voxel：原类通过 Gaussian rasterization weight 归因；本类
    直接在 retained depth point 的 source pixel 采样误差，再按
    ``observations.owner`` 聚合。它不会投影 voxel center，也不会构造虚拟
    颜色或调用 ``autograd.grad``。

    ``observations`` 必须属于当前单个 scene，其中：

    * ``source_view [T]`` 指明 point 来自哪张 context image；
    * ``source_grid [T,2]`` 是 ``align_corners=False`` 的归一化像素坐标；
    * ``owner [T]`` 把 point 映射到当前 scene 的 ``[N]`` voxel 行；
    * ``confidence [T,1]`` 是可选的 depth confidence；
    * ``voxel_count`` 等于当前 scene 的 voxel 数 ``N``。
    """

    @staticmethod
    def _sample_map(feature_map, grid, *, mode="bilinear"):
        """从一张 ``[C,H,W]`` map 的归一化 point 坐标采样 ``[T,C]``。"""
        if feature_map.ndim != 3:
            raise RuntimeError(f"feature_map must be [C,H,W], got {tuple(feature_map.shape)}")
        if grid.ndim != 2 or grid.shape[1] != 2:
            raise RuntimeError(f"grid must be [T,2], got {tuple(grid.shape)}")
        if grid.shape[0] == 0:
            return feature_map.new_empty((0, feature_map.shape[0]))
        sampled = F.grid_sample(
            feature_map[None],
            grid.to(device=feature_map.device, dtype=feature_map.dtype).view(1, 1, -1, 2),
            mode=mode,
            padding_mode="zeros",
            align_corners=False,
        )
        return sampled[0, :, 0].transpose(0, 1)

    @staticmethod
    def _validate_observations(observations, *, views, voxel_count, device):
        required = ("source_view", "source_grid", "owner")
        missing = [name for name in required if not hasattr(observations, name)]
        if missing:
            raise RuntimeError(f"pixel-to-voxel observations are missing fields: {missing}")
        source_view = torch.as_tensor(
            observations.source_view, device=device, dtype=torch.long
        ).reshape(-1)
        source_grid = torch.as_tensor(observations.source_grid, device=device, dtype=torch.float32)
        owner = torch.as_tensor(observations.owner, device=device, dtype=torch.long).reshape(-1)
        point_count = int(owner.numel())
        if source_view.shape != (point_count,) or source_grid.shape != (point_count, 2):
            raise RuntimeError(
                f"source_view/source_grid/owner must describe the same T points; got {tuple(source_view.shape)}, {tuple(source_grid.shape)}, {tuple(owner.shape)}"
            )
        if point_count and bool(((source_view < 0) | (source_view >= int(views))).any()):
            raise RuntimeError("source_view contains an index outside context views")
        if point_count and bool(((owner < 0) | (owner >= int(voxel_count))).any()):
            raise RuntimeError("owner contains an index outside current scene voxels")
        confidence = getattr(observations, "confidence", None)
        if confidence is None:
            confidence = torch.ones((point_count, 1), device=device)
        else:
            confidence = torch.as_tensor(confidence, device=device, dtype=torch.float32)
            if confidence.ndim == 1:
                confidence = confidence[:, None]
            if confidence.shape != (point_count, 1):
                raise RuntimeError(f"confidence must be [T,1], got {tuple(confidence.shape)}")
            confidence = confidence.clamp_min(0.0)
        return (source_view, source_grid, owner, confidence)

    @staticmethod
    def _weight_sum(weights, owner, voxel_count):
        coverage = weights.new_zeros((int(voxel_count), 1))
        coverage.index_add_(0, owner, weights)
        return coverage

    @torch.no_grad()
    def forward(
        self,
        gaussian,
        *,
        observations,
        camera_to_gaussian,
        intrinsics,
        gt_context,
        masks=None,
    ):
        """返回与当前 scene sparse voxel 逐行对齐的 ``[N,C_loss]`` feature。"""
        data = self._gaussian_data(gaussian)
        device = data["means"].device
        gt = torch.as_tensor(gt_context, device=device)
        if gt.ndim == 3:
            gt = gt[None]
        gt = gt.float() if gt.is_floating_point() else gt.float().div(255.0)
        if gt.ndim != 4 or gt.shape[1] != 3:
            raise RuntimeError("gt_context must be [V,3,H,W]")
        views, _, image_h, image_w = gt.shape
        poses = torch.as_tensor(camera_to_gaussian, device=device, dtype=torch.float32)
        intrinsics = torch.as_tensor(intrinsics, device=device, dtype=torch.float32)
        if poses.shape != (views, 4, 4):
            raise RuntimeError("camera_to_gaussian must be [V,4,4]")
        if intrinsics.shape not in {(views, 4), (views, 3, 3)}:
            raise RuntimeError("intrinsics must be [V,4] or [V,3,3]")
        if masks is None:
            masks = gt.new_ones((views, 1, image_h, image_w))
        else:
            masks = torch.as_tensor(masks, device=device, dtype=torch.float32)
            if masks.ndim == 3:
                masks = masks[:, None]
            if masks.shape != (views, 1, image_h, image_w):
                raise RuntimeError("masks must be [V,H,W] or [V,1,H,W]")
        voxel_count = int(getattr(observations, "voxel_count", data["means"].shape[0]))
        if voxel_count != int(data["means"].shape[0]):
            raise RuntimeError(
                f"pixel-to-voxel output requires one Gaussian per voxel; got {data['means'].shape[0]} Gaussians and {voxel_count} voxels"
            )
        source_view, source_grid, owner, confidence = self._validate_observations(
            observations, views=views, voxel_count=voxel_count, device=device
        )
        point_count = int(owner.numel())
        point_rgb = gt.new_zeros((point_count, 3))
        point_cnn = None
        point_mask = gt.new_zeros((point_count, 1))
        for view_idx in range(views):
            chosen = (source_view == view_idx).nonzero(as_tuple=False).flatten()
            if chosen.numel() == 0:
                continue
            view_matrix = torch.linalg.inv(poses[view_idx])
            camera = self._camera_matrix(intrinsics[view_idx], device)
            rendered, _, _ = self._rasterize(
                data,
                data["colors"],
                view_matrix,
                camera,
                image_h,
                image_w,
                data["sh_degree"],
            )
            prediction = rendered[0].permute(2, 0, 1).clamp(0.0, 1.0)
            target = gt[view_idx]
            grid = source_grid[chosen]
            point_rgb[chosen] = self._sample_map(prediction - target, grid)
            point_mask[chosen] = self._sample_map(masks[view_idx], grid, mode="nearest")
            cnn_errors = self._cnn_errors(prediction, target)
            if point_cnn is None:
                point_cnn = [gt.new_zeros((point_count, error.shape[0])) for error in cnn_errors]
            if len(cnn_errors) != len(point_cnn):
                raise RuntimeError("MobileNet output count changed between views")
            for layer, error in enumerate(cnn_errors):
                point_cnn[layer][chosen] = self._sample_map(error, grid)
        weights = confidence.to(point_mask.dtype) * point_mask.clamp(0.0, 1.0)
        coverage = self._weight_sum(weights, owner, voxel_count)
        groups = [point_rgb] + list(point_cnn or ())
        normalized_groups = []
        group_statistics = []
        for point_feature in groups:
            voxel_feature, _ = scatter_mean_by_owner(
                point_feature, owner, voxel_count, weights=weights
            )
            feature, statistics = self._encode_group(voxel_feature, coverage)
            normalized_groups.append(feature)
            group_statistics.append(statistics)
        output = torch.cat(normalized_groups + group_statistics, dim=-1)
        if self.loss_feature_channels is None:
            self.loss_feature_channels = int(output.shape[1])
        elif output.shape[1] != self.loss_feature_channels:
            raise RuntimeError(
                f"expected {self.loss_feature_channels} channels, got {output.shape[1]}"
            )
        return output.to(self.output_dtype)

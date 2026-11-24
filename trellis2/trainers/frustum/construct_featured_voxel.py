"""构建 frustum voxel 的 raw image-feature observations。

主数据流::

    depth points 或 sparse coords
      -> frustum voxel coords
      -> image feature map
      -> source-pixel sampling 或 voxel-center projection
      -> raw observations: coords + owner/rank + per-observation feature

坐标约定：

* sparse coordinate 顺序固定为 ``[batch, plane, h, w]``；
* 三维点使用右乘列向量语义实现的齐次变换，pose 均为 camera-to-world；
* intrinsic 固定为 ``[fx, fy, cx, cy]``；
* ``plane_h/w``、``image_h/w``、``backbone input h/w`` 是三套独立尺寸；
* ``grid_sample`` 坐标最终转换到 ``[-1,1]``，且使用 ``align_corners=False``。

``FrustumDinoFeatureBackend``、``FrustumMobileNetFeatureBackend`` 和
``HighResolutionFeatureBackend`` 只负责 ``image -> feature map``。
``DepthPointVoxelFeatureSampler`` 从 depth point 的 source pixel 采样，
``SourcePointFeatureSampler`` 复用同一批 retained point 的来源坐标采样额外
高分辨率 feature，
``VoxelCenterFeatureProjector`` 则直接把已有 sparse voxel 投影到 feature
map；两者统一返回 raw observation。multi-view fusion、CNN-DINO gate、
average 等聚合都在 trainer 中显式执行。
"""

import math
import time
from contextlib import contextmanager
from types import SimpleNamespace
import torch
import torch.distributed as dist
import torch.nn.functional as F
from ...representations.frustumgs.voxel_geometry import build_planes_depth, points_to_voxels


def is_main_process():
    return not dist.is_available() or not dist.is_initialized() or dist.get_rank() == 0


def source_grid_from_depth_pixels(pixel_x, pixel_y, depth_h, depth_w):
    """把 depth 像素中心转换为 ``align_corners=False`` 的归一化坐标。"""
    grid_x = (pixel_x.float() + 0.5) / float(depth_w) * 2.0 - 1.0
    grid_y = (pixel_y.float() + 0.5) / float(depth_h) * 2.0 - 1.0
    return torch.stack([grid_x, grid_y], dim=-1)


def sample_native_feature_maps(feature_maps, source_view, source_grid):
    """从一组 native-resolution feature map 采样 source-point 特征。

    每张 feature map 可以具有不同的空间分辨率，但 view 数必须相同。
    ``source_grid`` 使用图像归一化坐标，因此同一坐标可以直接用于所有尺度，
    不需要先把 feature map resize 到统一大小。

    Args:
        feature_maps: 一张 ``[V,C,H,W]`` map，或多张不同尺寸的 map。
        source_view: ``[T]``，每个 observation 在当前 map batch 中的 view id。
        source_grid: ``[T,2]``，范围为 ``[-1,1]`` 的 ``[x,y]`` 坐标。

    Returns:
        ``[T,sum(C_i)]``，按输入 map 顺序拼接各尺度采样结果。
    """
    maps = list(feature_maps) if isinstance(feature_maps, (tuple, list)) else [feature_maps]
    if not maps or any((not torch.is_tensor(value) or value.ndim != 4 for value in maps)):
        raise RuntimeError("feature_maps must contain [V,C,H,W] tensor(s)")
    view_count = int(maps[0].shape[0])
    if any((int(value.shape[0]) != view_count for value in maps)):
        raise RuntimeError("all native feature maps must have the same view count")
    source_view = source_view.to(device=maps[0].device, dtype=torch.long).reshape(-1)
    source_grid = source_grid.to(device=maps[0].device, dtype=torch.float32)
    if source_grid.shape != (source_view.numel(), 2):
        raise RuntimeError(
            f"source_grid must be [T,2] and align with source_view, got {tuple(source_grid.shape)} and {tuple(source_view.shape)}"
        )
    if source_view.numel() and bool(((source_view < 0) | (source_view >= view_count)).any()):
        raise RuntimeError(
            f"source_view must be inside [0,{view_count}), got [{int(source_view.min())},{int(source_view.max())}]"
        )
    channels = sum((int(value.shape[1]) for value in maps))
    sampled_features = maps[0].new_empty((source_view.numel(), channels))
    for view_idx in range(view_count):
        chosen = (source_view == view_idx).nonzero(as_tuple=False).flatten()
        if chosen.numel() == 0:
            continue
        grid = source_grid[chosen].view(1, 1, -1, 2)
        sampled_parts = []
        for feature_map in maps:
            sampled = F.grid_sample(
                feature_map[view_idx : view_idx + 1],
                grid.to(dtype=feature_map.dtype),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )
            sampled_parts.append(sampled[0, :, 0].transpose(0, 1).to(sampled_features.dtype))
        sampled_features[chosen] = torch.cat(sampled_parts, dim=-1)
    return sampled_features


def filter_observations_by_voxel_mask(observations, keep_voxel):
    """删除 voxel 及其全部 point observations，并重编号 point owner。

    ``coords`` 是逐 voxel 的 ``[N,4]``；其余 tensor 字段是逐 point 的
    ``[T,...]``，其中 ``owner[t]`` 指向 ``coords`` 的行号。过滤保持原有
    顺序，因此保留 voxel 内的 ``rank`` 无需重新计算。
    """
    keep_voxel = keep_voxel.to(device=observations.coords.device, dtype=torch.bool).reshape(-1)
    voxel_count = int(observations.voxel_count)
    if keep_voxel.shape != (voxel_count,):
        raise RuntimeError(f"keep_voxel must be [{voxel_count}], got {tuple(keep_voxel.shape)}")
    kept_voxels = int(keep_voxel.sum().item())
    if kept_voxels == 0:
        raise RuntimeError("opacity filtering removed every voxel")
    owner = observations.owner.long()
    keep_point = keep_voxel[owner]
    old_to_new = torch.full((voxel_count,), -1, dtype=torch.long, device=owner.device)
    old_to_new[keep_voxel] = torch.arange(kept_voxels, device=owner.device)
    point_fields = (
        "cnn_features",
        "dino_features",
        "extra_features",
        "multiview_features",
        "source_rgb",
        "view_dir",
        "point_ndc_offset",
        "normalized_plane_depth",
        "confidence",
        "source_batch",
        "source_view",
        "source_grid",
        "rank",
    )
    values = vars(observations).copy()
    values["coords"] = observations.coords[keep_voxel]
    for name in point_fields:
        value = values.get(name)
        if value is not None:
            values[name] = value[keep_point]
    values["owner"] = old_to_new[owner[keep_point]]
    values["voxel_count"] = kept_voxels
    return SimpleNamespace(**values)


class DepthPointVoxelFeatureSampler:
    """方式二：从 depth point 的 source pixel 直接采样 image feature。

    总体数据流如下::

        pcd / mask / RGB images
            -> 根据 mask 取出有效点
            -> points_to_voxels 得到每个点的 [depth_plane, row, col]
            -> 每个 voxel 最多保留 30 个点
            -> MobileNet/DINO 提取二维特征并可选 NAF 上采样
            -> 按点对应的 depth 像素位置双线性采样 raw feature
            -> 返回 coords、owner、rank 和 observation features

    主要输入:
        pcd:
            ``[B,V,Hd,Wd,3]``，dataset 根据 depth/pose/K 已经反投影并对齐到
            base camera 坐标系的点云。
        frustum_mask:
            ``[B,V,Hd,Wd,1]``，有效 depth 且位于 base frustum 内的点。
        pcd_conf:
            ``[B,V,Hd,Wd,1]``，点置信度；只用于过滤，不参与 feature 加权。
        images:
            ``[B,V,3,Hi,Wi]``，RGB 图像，取值范围通常为 ``[0,1]``。
        c2ws:
            ``[B,V,4,4]``，每个 view 的 camera-to-world pose，已对齐到 base。
        plane_intrinsics:
            ``[B,4]``，base frustum plane 分辨率下的 ``[fx,fy,cx,cy]``。
        ref_view_indices:
            ``[B]``，base view 在当前 view 序列中的 index。
        feature_view_indices:
            ``[B,Vf]`` 或 ``None``，本次用于构建 voxel/feature 的 view id。

    主要输出:
        ``SimpleNamespace``，不经过任何 multi-view/average/gated fusion。

        coords:
            ``[M,4]``，sparse voxel 坐标，列为
            ``[batch_idx, plane_idx, row_idx, col_idx]``。
        cnn_features:
            ``[T,Ccnn]``，每个 retained depth-point observation 在 source pixel
            采样得到的 CNN/MobileNet raw feature。
        dino_features:
            ``[T,Cdino]`` 或 ``None``，每个 retained observation 的 DINO raw
            feature。
        extra_features:
            ``[T,Cextra]`` 或 ``None``，Plücker ray / intrinsic encoding 等几何
            附加特征。
        owner:
            ``[T]``，第 ``t`` 个 observation 属于 ``coords[owner[t]]``。
        rank:
            ``[T]``，第 ``t`` 个 observation 在所属 voxel 内的 slot id，
            用于 trainer 后续构造 ``[M,P,C]`` padded tensor。
        source_rgb / view_dir:
            ``[T,3]`` / ``[T,3]``，每个 retained depth point 的 source RGB
            和 base 坐标系单位观察方向。它们始终返回，供 point-query
            Gaussian head 使用。
        point_ndc_offset / normalized_plane_depth / confidence:
            ``[T,3]`` / ``[T,1]`` / ``[T,1]``。分别是每个 observation 在
            所属frustum voxel内的``[delta_plane,delta_row,delta_col]``局部
            NDC偏移、位于整个 plane 序列中的归一化连续深度，以及原始
            confidence。这里只负责严格对齐并返回，不执行位置编码或聚合。
        source_batch / source_view / source_grid:
            ``[T]`` / ``[T]`` / ``[T,2]``。记录每个 retained point 来自当前
            batch 的哪张 source image，以及其 ``[-1,1]`` 归一化像素中心。
            后续高分辨率分支直接复用它们，不再执行 voxelization 或重新筛点。
        voxel_count:
            ``int``，等于 ``M``。
        max_points_per_voxel:
            ``int``，等于 ``P``。

    边界:
        本类只做 voxelization 和 raw feature sampling；不构造最终 SparseTensor，
        不调用 multi-view fusion，不做 CNN-DINO gate，也不进入 encoder/decoder。

    这里特意采用“先确定 voxel 并截断点数，再提取点特征”的顺序。如果先给
    ``V * Hd * Wd`` 个深度点都生成 46 维特征，会产生很大的显存开销；而
    encoder 实际只需要每个 voxel 最多 ``max_points_per_voxel`` 个点。

    主要符号:
        B: batch size。
        V: 当前场景使用的视图数。
        Hd/Wd: depth map 高宽。
        Hi/Wi: RGB image 高宽。
        M: 非空 voxel 数。
        P: 每个 voxel 最多保留的点数，默认 30。
        C: 最终 point feature 维度，默认配置下为 40 + 6 = 46。
    """

    def __init__(
        self,
        trainer,
        max_points_per_voxel=30,
        point_conf_threshold=0.0,
        force_cnn_only=False,
        use_plucker_ray=None,
        fusion_model_name=None,
    ):
        """保存 trainer 共享模块及聚合上限。

        ``trainer`` 提供 MobileNet/NAF feature extractor、视锥尺寸和 depth
        plane 参数。Sampler 自身没有需要优化的参数，因此不继承 ``nn.Module``。
        """
        self.trainer = trainer
        self.max_points_per_voxel = int(max_points_per_voxel)
        self.point_conf_threshold = float(point_conf_threshold)
        self.force_cnn_only = bool(force_cnn_only)
        self.use_plucker_ray = None if use_plucker_ray is None else bool(use_plucker_ray)
        self.fusion_model_name = fusion_model_name
        self._active_cnn_cache_key = None

    def __call__(
        self,
        *,
        pcd=None,
        frustum_mask=None,
        pcd_conf=None,
        voxel_coords=None,
        images,
        c2ws,
        plane_intrinsics,
        ref_view_indices,
        feature_view_indices,
        image_intrinsics,
        multiview_feature_maps=None,
    ):
        """处理一个 batch，并返回 trainer 后续融合所需的 raw observations。

        Args:
            pcd: ``[B,V,Hd,Wd,3]``，已经对齐到 base camera 世界坐标系且
                完成 scene scale 的点云。
            frustum_mask: ``[B,V,Hd,Wd,1]``，同时满足原始 depth 有效、
                depth > 0、点位于 base image 视锥内。
            pcd_conf: ``[B,V,Hd,Wd,1]``，点置信度。DL3DV 使用 Pi3X
                预测置信度，当前没有置信度文件的数据集默认全部给 1。
            images: ``[B,V,3,Hi,Wi]``，范围为 [0,1] 的 RGB images。
            c2ws: ``[B,V,4,4]``，相机到 base/world 坐标系的变换。
            plane_intrinsics: ``[B,4]``，base image 在半分辨率 voxel plane
                上的 ``[fx,fy,cx,cy]``。
            ref_view_indices: ``[B]``，每个 sample 的 base view 下标。
            feature_view_indices: ``[B,K]``，trainer 统一决定本次用于构建
                voxel/feature 的 view，正式 V2 路径必须提供。
            image_intrinsics: ``[B,V,4]``，dataset 输出的 image-resolution
                pixel intrinsic，正式 V2 路径必须提供。

        Returns:
            ``SimpleNamespace``：
            ``coords`` 为 ``[sum(M_b),4]``，列依次为
            ``[batch, depth_plane, row, col]``；
            ``cnn_features/dino_features/extra_features`` 为每个 retained
            point observation 的 raw feature；
            ``owner/rank`` 描述每个 observation 属于哪个 sparse voxel。

        每个 sample 的图片分辨率和视锥内参可能不同，所以几何计算按 sample
        独立完成，最后再通过 batch coordinate 合并成一个 SparseTensor。
        """
        if voxel_coords is not None:
            raise RuntimeError(
                "DepthPointVoxelFeatureSampler consumes depth points, not voxel_coords"
            )
        if pcd is None or frustum_mask is None or pcd_conf is None:
            raise RuntimeError(
                "DepthPointVoxelFeatureSampler requires pcd, frustum_mask and pcd_conf"
            )
        if pcd.ndim != 5 or pcd.shape[-1] != 3:
            raise RuntimeError(f"pcd must be [B,V,Hd,Wd,3], got {tuple(pcd.shape)}")
        if frustum_mask.shape != (*pcd.shape[:-1], 1):
            raise RuntimeError(
                f"frustum_mask must be [B,V,Hd,Wd,1], got {tuple(frustum_mask.shape)}"
            )
        if pcd_conf.shape != frustum_mask.shape:
            raise RuntimeError(
                f"pcd_conf must match frustum_mask, got {tuple(pcd_conf.shape)} and {tuple(frustum_mask.shape)}"
            )
        if images.ndim != 5 or images.shape[:2] != pcd.shape[:2]:
            raise RuntimeError(
                f"x_ref_image and pcd must share B,V; got {tuple(images.shape)} and {tuple(pcd.shape)}"
            )
        if feature_view_indices is None:
            raise RuntimeError(
                "feature_view_indices is required; V2 trainer must own view selection"
            )
        if image_intrinsics is None:
            raise RuntimeError(
                "image_intrinsics is required; dataset must provide x_image_intrinsic"
            )
        if multiview_feature_maps is not None and (
            multiview_feature_maps.ndim != 5 or multiview_feature_maps.shape[:2] != pcd.shape[:2]
        ):
            raise RuntimeError(
                f"multiview_feature_maps must share [B,V] with pcd, got {tuple(multiview_feature_maps.shape)} and {tuple(pcd.shape)}"
            )
        sparse_coords = []
        cnn_features = []
        dino_features = []
        extra_features = []
        multiview_features = []
        source_rgbs = []
        view_dirs = []
        point_ndc_offsets = []
        normalized_plane_depths = []
        point_confidences = []
        source_batches = []
        source_views = []
        source_grids = []
        owners = []
        ranks = []
        voxel_offset = 0
        for batch_idx in range(pcd.shape[0]):
            view_ids = feature_view_indices[batch_idx].to(device=pcd.device, dtype=torch.long)
            if view_ids.ndim != 1 or view_ids.numel() == 0:
                raise RuntimeError("feature_view_indices must contain non-empty 1-D rows")
            if bool(((view_ids < 0) | (view_ids >= pcd.shape[1])).any()):
                raise RuntimeError(
                    f"feature view indices outside [0, {pcd.shape[1]}): {view_ids.detach().cpu().tolist()}"
                )
            ref_idx = int(ref_view_indices[batch_idx].detach().cpu())
            if not bool((view_ids == ref_idx).any()):
                raise RuntimeError(
                    f"feature views must include base view {ref_idx}: {view_ids.detach().cpu().tolist()}"
                )
            old_cache_key = self._active_cnn_cache_key
            self._active_cnn_cache_key = (
                int(batch_idx),
                tuple((int(index) for index in view_ids.detach().cpu().tolist())),
            )
            try:
                coords, obs = self._aggregate_scene(
                    pcd[batch_idx, view_ids],
                    frustum_mask[batch_idx, view_ids],
                    pcd_conf[batch_idx, view_ids],
                    images[batch_idx, view_ids],
                    c2ws[batch_idx, view_ids],
                    plane_intrinsics[batch_idx],
                    None
                    if multiview_feature_maps is None
                    else multiview_feature_maps[batch_idx, view_ids],
                )
            finally:
                self._active_cnn_cache_key = old_cache_key
            batch_column = torch.full(
                (coords.shape[0], 1), batch_idx, dtype=torch.int32, device=coords.device
            )
            sparse_coords.append(torch.cat([batch_column, coords.to(torch.int32)], dim=1))
            cnn_features.append(obs.cnn_features)
            if obs.dino_features is not None:
                dino_features.append(obs.dino_features)
            if obs.extra_features is not None:
                extra_features.append(obs.extra_features)
            if obs.multiview_features is not None:
                multiview_features.append(obs.multiview_features)
            source_rgbs.append(obs.source_rgb)
            view_dirs.append(obs.view_dir)
            point_ndc_offsets.append(obs.point_ndc_offset)
            normalized_plane_depths.append(obs.normalized_plane_depth)
            point_confidences.append(obs.confidence)
            source_batches.append(
                torch.full(
                    (obs.source_view.numel(),),
                    batch_idx,
                    dtype=torch.long,
                    device=obs.source_view.device,
                )
            )
            source_views.append(view_ids[obs.source_view.long()])
            source_grids.append(obs.source_grid)
            owners.append(obs.owner + voxel_offset)
            ranks.append(obs.rank)
            voxel_offset += coords.shape[0]
        return SimpleNamespace(
            coords=torch.cat(sparse_coords, dim=0),
            cnn_features=torch.cat(cnn_features, dim=0),
            dino_features=torch.cat(dino_features, dim=0) if dino_features else None,
            extra_features=torch.cat(extra_features, dim=0) if extra_features else None,
            multiview_features=torch.cat(multiview_features, dim=0) if multiview_features else None,
            source_rgb=torch.cat(source_rgbs, dim=0),
            view_dir=torch.cat(view_dirs, dim=0),
            point_ndc_offset=torch.cat(point_ndc_offsets, dim=0),
            normalized_plane_depth=torch.cat(normalized_plane_depths, dim=0),
            confidence=torch.cat(point_confidences, dim=0),
            source_batch=torch.cat(source_batches, dim=0),
            source_view=torch.cat(source_views, dim=0),
            source_grid=torch.cat(source_grids, dim=0),
            owner=torch.cat(owners, dim=0),
            rank=torch.cat(ranks, dim=0),
            voxel_count=int(voxel_offset),
            max_points_per_voxel=self.max_points_per_voxel,
        )

    def _aggregate_scene(
        self, pcd, mask, conf, images, c2ws, plane_intrinsic, multiview_feature_maps=None
    ):
        """采样一个场景的 raw point observations。

        输入已经去掉 batch 维：
            pcd: ``[V,Hd,Wd,3]``。
            mask/conf: ``[V,Hd,Wd,1]``。
            images: ``[V,3,Hi,Wi]``。

        本方法负责三个阶段：
            1. 根据 frustum mask 压紧有效点；
            2. 点到视锥 voxel 的离散映射；
            3. 每 voxel 最多保留 P 个点并提取 raw point feature。
        """
        view_count, depth_h, depth_w = pcd.shape[:3]
        confidence_map = conf[..., 0]
        confidence_valid = torch.isfinite(confidence_map) & (
            confidence_map >= self.point_conf_threshold
        )
        flat_mask = (mask[..., 0].bool() & confidence_valid).reshape(-1)
        valid_linear = flat_mask.nonzero(as_tuple=False).flatten()
        if valid_linear.numel() == 0:
            raise RuntimeError("No valid point is available for voxelization")
        points = pcd.reshape(-1, 3)[valid_linear].float()
        args = self._voxel_args()
        normalized_k = self._normalized_k(plane_intrinsic, pcd.device)
        coords, in_voxel = points_to_voxels(
            points, normalized_k, build_planes_depth(args, pcd.device, plane_intrinsic), args
        )
        if coords.numel() == 0:
            raise RuntimeError("No valid point fell inside the configured frustum voxel grid")
        valid_linear = valid_linear[in_voxel]
        unique_coords, owner_index, rank, selected = self._cap_points_per_voxel(coords)
        selected_linear = valid_linear[selected]
        selected_points = pcd.reshape(-1, 3)[selected_linear].float()
        selected_confidence = conf[..., 0].reshape(-1)[selected_linear].float().unsqueeze(-1)
        selected_coords = coords[selected].long()
        point_ndc_offset = self._point_offsets_inside_voxels(
            selected_points, selected_coords, plane_intrinsic, args
        )
        continuous_plane = (
            selected_coords[:, 0].to(dtype=point_ndc_offset.dtype) + point_ndc_offset[:, 0]
        )
        normalized_plane_depth = (continuous_plane / float(int(args.num_plane) - 1)).unsqueeze(-1)
        obs = self._sample_corresponding_features(
            images,
            selected_points,
            selected_linear,
            c2ws,
            plane_intrinsic,
            depth_h,
            depth_w,
            force_cnn_only=self.force_cnn_only,
            return_parts=True,
        )
        point_views, pixel_x, pixel_y = self._decode_linear_indices(
            selected_linear, depth_h, depth_w
        )
        obs.multiview_features = self._sample_source_feature_map(
            multiview_feature_maps, point_views, pixel_x, pixel_y, depth_h, depth_w
        )
        rgb_feature = self._sample_rgb_features(
            images, point_views, pixel_x, pixel_y, depth_h, depth_w
        )
        source_rgb = self._source_rgb_from_features(rgb_feature)
        origins = c2ws[point_views, :3, 3].float()
        view_dir = F.normalize(selected_points.float() - origins, dim=-1, eps=1e-06)
        obs.owner = owner_index
        obs.rank = rank
        obs.source_rgb = source_rgb
        obs.rgb_features = rgb_feature
        obs.view_dir = view_dir
        obs.point_ndc_offset = point_ndc_offset
        obs.normalized_plane_depth = normalized_plane_depth
        obs.confidence = selected_confidence
        obs.source_view = point_views
        obs.source_grid = source_grid_from_depth_pixels(pixel_x, pixel_y, depth_h, depth_w)
        auxiliary = [rgb_feature, view_dir, point_ndc_offset, selected_confidence]
        if obs.extra_features is not None:
            auxiliary.append(obs.extra_features.to(dtype=source_rgb.dtype))
        obs.extra_features = torch.cat(auxiliary, dim=-1)
        return (unique_coords, obs)

    @staticmethod
    def _sample_source_feature_map(feature_maps, point_views, pixel_x, pixel_y, depth_h, depth_w):
        """Sample one contextual descriptor from every point's source view."""
        if feature_maps is None:
            return None
        if feature_maps.ndim != 4 or feature_maps.shape[0] <= int(point_views.max()):
            raise RuntimeError(
                f"multiview feature maps must be [V,C,Hf,Wf], got {tuple(feature_maps.shape)}"
            )
        return sample_native_feature_maps(
            feature_maps,
            point_views,
            source_grid_from_depth_pixels(pixel_x, pixel_y, depth_h, depth_w),
        )

    @staticmethod
    def _point_offsets_inside_voxels(points, coords, plane_intrinsic, args):
        """Return dimensionless ``[delta_plane, delta_row, delta_col]`` offsets.

        Row/column use the continuous pinhole projection minus the discrete
        voxel center selected by ``torch.round``.  Plane offset uses the actual
        neighboring plane depth on the corresponding side, so its scale stays
        local even across the hybrid plane-depth transition.
        """
        intrinsic = plane_intrinsic.to(device=points.device, dtype=torch.float32)
        fx, fy, cx, cy = intrinsic.unbind(dim=0)
        z = points[:, 2]
        center_shift = float(getattr(args, "voxel_center_offset", 0.0))
        continuous_col = points[:, 0] / z * fx + cx
        continuous_row = points[:, 1] / z * fy + cy
        delta_col = continuous_col - (coords[:, 2].float() + center_shift)
        delta_row = continuous_row - (coords[:, 1].float() + center_shift)
        planes = build_planes_depth(args, points.device, plane_intrinsic)
        plane_idx = coords[:, 0].long()
        center_depth = planes[plane_idx]
        dz = z - center_depth
        left_idx = (plane_idx - 1).clamp_min(0)
        right_idx = (plane_idx + 1).clamp_max(planes.numel() - 1)
        left_diff = planes[left_idx] - center_depth
        right_diff = planes[right_idx] - center_depth
        left_same_side = (left_idx != plane_idx) & (left_diff * dz > 0)
        right_same_side = (right_idx != plane_idx) & (right_diff * dz > 0)
        choose_right = right_same_side & (~left_same_side | (right_diff.abs() <= left_diff.abs()))
        neighbor_idx = torch.where(choose_right, right_idx, left_idx)
        neighbor_diff = torch.where(choose_right, right_diff, left_diff)
        fallback_right = (neighbor_idx == plane_idx) & (right_idx != plane_idx)
        neighbor_idx = torch.where(fallback_right, right_idx, neighbor_idx)
        neighbor_diff = torch.where(fallback_right, right_diff, neighbor_diff)
        delta_plane = torch.where(
            dz.abs() > 1e-08,
            dz
            / neighbor_diff.abs().clamp_min(1e-08)
            * torch.sign((neighbor_idx - plane_idx).float())
            * torch.sign(neighbor_diff),
            torch.zeros_like(dz),
        )
        return torch.stack([delta_plane, delta_row, delta_col], dim=-1)

    def _sample_corresponding_features(
        self,
        images,
        points,
        linear_indices,
        c2ws,
        plane_intrinsic,
        depth_h,
        depth_w,
        force_cnn_only=False,
        return_parts=True,
    ):
        """为保留下来的点采样其“来源图像”上的二维 feature。

        这里不需要把三维点重新投影到所有相机。每个 pcd 点本来就是由某个
        depth 像素反投影得到的，``linear_indices`` 保存了它原始的
        ``(view, y_depth, x_depth)``。由于 RGB 与 depth 共享归一化内参，
        depth 像素的归一化坐标可以直接用于 RGB feature map 的采样，即使
        ``Hd/Wd != Hi/Wi`` 也成立。

        返回特征的默认组成：
            MobileNet ``features.6``: 40 维；
            可选 DINO patch feature: 384/1024 维，与 CNN 做 gated fusion；
            source camera Plücker ray: 6 维。
        """
        trainer = self.trainer
        backend = trainer.cnn_feature_backend
        point_views, pixel_x, pixel_y = self._decode_linear_indices(
            linear_indices, depth_h, depth_w
        )
        source_grid = source_grid_from_depth_pixels(pixel_x, pixel_y, depth_h, depth_w)
        cnn_features = None
        dino_features = None
        chunk_size = backend.view_chunk_size
        with backend.image_size_context(images.shape[-2], images.shape[-1]):
            for start in range(0, images.shape[0], chunk_size):
                end = min(start + chunk_size, images.shape[0])
                cache = getattr(trainer, "_cnn_feature_map_cache", None)
                cache_key = None
                feature_maps = None
                if cache is not None and self._active_cnn_cache_key is not None:
                    cache_key = (
                        self._active_cnn_cache_key,
                        int(start),
                        int(end),
                        backend.cache_signature(images),
                    )
                    feature_maps = cache.get(cache_key)
                if feature_maps is None:
                    feature_maps = backend.extract_feature_maps(images[start:end], images.device)
                    if cache_key is not None:
                        cache[cache_key] = feature_maps
                        trainer._cnn_feature_cache_misses += 1
                else:
                    trainer._cnn_feature_cache_hits += 1
                if is_main_process() and start == 0 and (trainer.step % 50 == 0):
                    upsample_info = backend.upsample_info()
                    feature_map_list = (
                        list(feature_maps)
                        if isinstance(feature_maps, (tuple, list))
                        else [feature_maps]
                    )
                    print(
                        f"[point-feature-map] rgb={tuple(images.shape[-2:])} feature={[tuple(value.shape[-2:]) for value in feature_map_list]} channels={[int(value.shape[1]) for value in feature_map_list]} upsample={upsample_info.upsample} target={upsample_info.target} mode={upsample_info.mode}",
                        flush=True,
                    )
                feature_map_list = (
                    list(feature_maps)
                    if isinstance(feature_maps, (tuple, list))
                    else [feature_maps]
                )
                if cnn_features is None:
                    cnn_features = torch.empty(
                        (points.shape[0], sum((value.shape[1] for value in feature_map_list))),
                        dtype=feature_map_list[0].dtype,
                        device=feature_map_list[0].device,
                    )
                chosen = (
                    ((point_views >= start) & (point_views < end)).nonzero(as_tuple=False).flatten()
                )
                if chosen.numel() > 0:
                    cnn_features[chosen] = sample_native_feature_maps(
                        feature_map_list, point_views[chosen] - start, source_grid[chosen]
                    )
                del feature_maps
        if cnn_features is None:
            raise RuntimeError("MobileNet produced no feature maps")
        if getattr(trainer, "use_dino_point_feature", False) and (not force_cnn_only):
            dino_features = self._sample_dino_point_features(
                images, point_views, pixel_x, pixel_y, depth_h, depth_w
            )
        extra_parts = []
        use_plucker_ray = (
            bool(trainer.use_plucker_ray)
            if self.use_plucker_ray is None
            else bool(self.use_plucker_ray)
        )
        if use_plucker_ray:
            origins = c2ws[point_views, :3, 3].float()
            directions = F.normalize(points.float() - origins, dim=-1, eps=1e-06)
            moments = torch.cross(origins, directions, dim=-1)
            plucker = torch.cat([directions, moments], dim=-1)
            if trainer.plucker_include_input:
                encoded_ray = [plucker]
            else:
                encoded_ray = []
            for frequency in range(max(trainer.plucker_num_freqs, 0)):
                scale = 2.0**frequency
                encoded_ray.extend([torch.sin(plucker * scale), torch.cos(plucker * scale)])
            if encoded_ray:
                extra_parts.append(torch.cat(encoded_ray, dim=-1).to(dtype=cnn_features.dtype))
        if getattr(trainer, "use_view_dir_feature", False):
            origins = c2ws[point_views, :3, 3].float()
            directions = F.normalize(points.float() - origins, dim=-1, eps=1e-06)
            encoded_dir = []
            if getattr(trainer, "view_dir_include_input", True):
                encoded_dir.append(directions)
            for frequency in range(max(int(getattr(trainer, "view_dir_num_freqs", 0)), 0)):
                scale = 2.0**frequency
                encoded_dir.extend([torch.sin(directions * scale), torch.cos(directions * scale)])
            if encoded_dir:
                extra_parts.append(torch.cat(encoded_dir, dim=-1).to(dtype=cnn_features.dtype))
        return SimpleNamespace(
            cnn_features=cnn_features,
            dino_features=dino_features,
            extra_features=torch.cat(extra_parts, dim=-1) if extra_parts else None,
        )

    @staticmethod
    def _decode_linear_indices(linear_indices, depth_h, depth_w):
        """Return source view/x/y for flattened ``[V,Hd,Wd]`` point indices."""
        view_stride = depth_h * depth_w
        point_views = torch.div(linear_indices, view_stride, rounding_mode="floor")
        pixel_indices = linear_indices.remainder(view_stride)
        pixel_y = torch.div(pixel_indices, depth_w, rounding_mode="floor")
        pixel_x = pixel_indices.remainder(depth_w)
        return (point_views, pixel_x, pixel_y)

    def _sample_dino_point_features(self, images, point_views, pixel_x, pixel_y, depth_h, depth_w):
        """Sample frozen DINO patch features at each point's source pixel.

        DINO deliberately does not use NAF here.  It stays at its native patch
        token resolution and is sampled with the same normalized depth-pixel
        coordinates used by the CNN branch.
        """
        trainer = self.trainer
        backend = trainer.dino_feature_backend
        if backend is None:
            raise RuntimeError("DINO point backend is not initialized")
        dino_features = None
        chunk_size = backend.view_chunk_size
        source_grid = source_grid_from_depth_pixels(pixel_x, pixel_y, depth_h, depth_w)
        with backend.point_feature_context(
            images, upsample_to_plane=bool(getattr(trainer, "dino_point_upsample_to_plane", False))
        ):
            for start in range(0, images.shape[0], chunk_size):
                end = min(start + chunk_size, images.shape[0])
                token_maps = backend.extract_feature_maps(images[start:end], images.device)
                token_map_list = (
                    list(token_maps) if isinstance(token_maps, (tuple, list)) else [token_maps]
                )
                if is_main_process() and start == 0 and (trainer.step % 50 == 0):
                    print(
                        f"[point-dino-map] rgb={tuple(images.shape[-2:])} feature={[tuple(value.shape[-2:]) for value in token_map_list]} channels={[int(value.shape[1]) for value in token_map_list]} upsample={backend.dino_upsample_to_plane}",
                        flush=True,
                    )
                if dino_features is None:
                    dino_features = torch.empty(
                        (
                            point_views.shape[0],
                            sum((int(value.shape[1]) for value in token_map_list)),
                        ),
                        dtype=token_map_list[0].dtype,
                        device=token_map_list[0].device,
                    )
                chosen = (
                    ((point_views >= start) & (point_views < end)).nonzero(as_tuple=False).flatten()
                )
                if chosen.numel() > 0:
                    dino_features[chosen] = sample_native_feature_maps(
                        token_map_list, point_views[chosen] - start, source_grid[chosen]
                    )
                del token_maps
        if dino_features is None:
            raise RuntimeError("DINO produced no feature maps")
        return dino_features

    @staticmethod
    def _sample_rgb_features(images, point_views, pixel_x, pixel_y, depth_h, depth_w):
        """Align RGB to the depth grid without discarding covered pixels.

        Equal resolutions are an identity.  When RGB is an integer factor
        finer than depth, PixelUnshuffle stores the complete source patch in
        channels (3, 12, 48, ...).  The inverse PixelShuffle case is supported
        when its channel divisibility requirement is satisfied.  Non-integer
        ratios fail loudly instead of silently interpolating RGB observations.
        """
        image_h, image_w = images.shape[-2:]
        if (image_h, image_w) == (depth_h, depth_w):
            aligned = images
        elif image_h % depth_h == 0 and image_w % depth_w == 0:
            factor_h, factor_w = (image_h // depth_h, image_w // depth_w)
            if factor_h != factor_w:
                raise RuntimeError("RGB-to-depth PixelUnshuffle factor must be isotropic")
            aligned = F.pixel_unshuffle(images, factor_h)
        elif depth_h % image_h == 0 and depth_w % image_w == 0:
            factor_h, factor_w = (depth_h // image_h, depth_w // image_w)
            if factor_h != factor_w:
                raise RuntimeError("RGB-to-depth PixelShuffle factor must be isotropic")
            if images.shape[1] % (factor_h * factor_h) != 0:
                raise RuntimeError(
                    f"RGB channels cannot be PixelShuffled to the requested depth grid: channels={images.shape[1]}, factor={factor_h}"
                )
            aligned = F.pixel_shuffle(images, factor_h)
        else:
            raise RuntimeError(
                f"RGB/depth sizes require an integer isotropic shuffle ratio, got RGB={image_h}x{image_w}, depth={depth_h}x{depth_w}"
            )
        return aligned[point_views, :, pixel_y, pixel_x]

    @staticmethod
    def _source_rgb_from_features(rgb_features):
        """Reduce a complete shuffled RGB patch to one 3-D DC base color."""
        if rgb_features.shape[1] % 3 != 0:
            raise RuntimeError(
                f"RGB feature channels must contain complete RGB samples, got {rgb_features.shape[1]}"
            )
        return rgb_features.reshape(rgb_features.shape[0], 3, -1).mean(dim=-1)

    @classmethod
    def _sample_source_rgb(cls, images, point_views, pixel_x, pixel_y, depth_h, depth_w):
        """Compatibility entry point returning the 3-D color used for DC."""
        rgb_features = cls._sample_rgb_features(
            images, point_views, pixel_x, pixel_y, depth_h, depth_w
        )
        return cls._source_rgb_from_features(rgb_features)

    def _voxel_args(self):
        """整理 points_to_voxels/build_planes_depth 所需的参数对象。

        plane_h/w 是 base image 的二分之一；depth plane 的生成参数与
        ``representations.frustumgs.voxel_geometry`` 保持完全一致。
        """
        trainer = self.trainer
        return SimpleNamespace(
            plane_h=int(trainer.plane_h),
            plane_w=int(trainer.plane_w),
            num_plane=int(trainer.num_plane),
            near_scale=float(getattr(trainer, "near_scale", 1.0)),
            far_scale=float(trainer.far_scale),
            first_level_scale=float(trainer.first_level_scale),
            first_level_num_plane=int(trainer.first_level_num_plane),
            delta_M=int(trainer.delta_M),
            plane_sampling_mode=str(trainer.plane_sampling_mode),
            voxel_center_offset=float(getattr(trainer, "voxel_center_offset", 0.0)),
        )

    def _normalized_k(self, intrinsic, device):
        """把 plane 像素内参 ``[fx,fy,cx,cy]`` 转成归一化 3x3 K。

        ``points_to_voxels`` 内部会再乘 ``plane_w/plane_h`` 恢复像素内参。
        这样不同 scene 即使分辨率不同，也可以使用各自的归一化相机模型。
        """
        k = torch.eye(3, dtype=torch.float32, device=device)
        k[0, 0] = intrinsic[0] / float(self.trainer.plane_w)
        k[1, 1] = intrinsic[1] / float(self.trainer.plane_h)
        k[0, 2] = intrinsic[2] / float(self.trainer.plane_w)
        k[1, 2] = intrinsic[3] / float(self.trainer.plane_h)
        return k

    def _cap_points_per_voxel(self, coords):
        """对重复 voxel 坐标分组，并限制每组最多 P 个点。

        Args:
            coords: ``[N,3]``，一行对应一个点，列为 ``[plane,row,col]``。

        Returns:
            unique_coords: ``[M,3]``，每个非空 voxel 一行。
            kept_owner: ``[N_keep]``，每个保留点属于第几个 unique voxel。
            kept_rank: ``[N_keep]``，保留点在其 voxel 内的槽位 0..P-1。
            selected: ``[N_keep]``，保留点在输入 coords 中的原始行下标。

        为避免昂贵的三列逐行比较，先把三维坐标无冲突地编码成一维整数：
        ``code = (plane * H + row) * W + col``，再排序和分组。
        """
        args = self._voxel_args()
        code = (coords[:, 0].long() * args.plane_h + coords[:, 1].long()) * args.plane_w + coords[
            :, 2
        ].long()
        order = torch.argsort(code)
        sorted_code = code[order]
        unique_code, counts = torch.unique_consecutive(sorted_code, return_counts=True)
        starts = torch.cumsum(counts, dim=0) - counts
        rank = torch.arange(code.numel(), device=coords.device) - torch.repeat_interleave(
            starts, counts
        )
        keep = rank < self.max_points_per_voxel
        selected = order[keep]
        kept_rank = rank[keep].long()
        kept_owner = torch.repeat_interleave(
            torch.arange(unique_code.numel(), device=coords.device),
            counts.clamp_max(self.max_points_per_voxel),
        )
        unique_coords = coords[order[starts.long()]]
        return (unique_coords, kept_owner, kept_rank, selected)


class SourcePointFeatureSampler:
    """复用 retained depth point 的来源像素，采样高分辨率二维特征。

    本类不读取点云、不执行 voxelization，也不重新限制每个 voxel 的点数。
    point 的行顺序、voxel owner、confidence 和 source pixel 全部来自第一次
    ``DepthPointVoxelFeatureSampler`` 返回的 observation，因此高低分辨率分支
    能严格按 observation 行对齐。

    两个 image feature source 保持独立：

    * ``local_backend`` 提取两层全分辨率小 CNN 的 packed local feature；
    * ``context_backend`` 提取 high-resolution MobileNet native feature maps。

    本类只返回两组 raw point feature，不做 144→192 learned fusion，也不在
    voxel 内做 mean；这两项学习和聚合操作继续由 trainer/model 显式负责。
    """

    def __init__(self, *, local_backend, context_backend):
        if local_backend is None or context_backend is None:
            raise ValueError(
                "SourcePointFeatureSampler requires independent local and context backends"
            )
        if local_backend is context_backend:
            raise ValueError("local_backend and context_backend must be different instances")
        if local_backend.feature_model is context_backend.feature_model:
            raise ValueError("local and context backends must own different feature models")
        self.local_backend = local_backend
        self.context_backend = context_backend

    def __call__(self, *, images, observations):
        """返回与 ``observations.owner`` 逐行对齐的 high-res raw feature。"""
        if images.ndim != 5 or images.shape[2] != 3:
            raise RuntimeError(
                f"high-resolution images must be [B,V,3,H,W], got {tuple(images.shape)}"
            )
        required = (
            "source_batch",
            "source_view",
            "source_grid",
            "owner",
            "confidence",
            "voxel_count",
        )
        missing = [name for name in required if not hasattr(observations, name)]
        if missing:
            raise RuntimeError(f"source-point observations are missing fields: {missing}")
        count = int(observations.owner.numel())
        source_batch = observations.source_batch.to(device=images.device, dtype=torch.long).reshape(
            -1
        )
        source_view = observations.source_view.to(device=images.device, dtype=torch.long).reshape(
            -1
        )
        source_grid = observations.source_grid.to(device=images.device, dtype=torch.float32)
        confidence = observations.confidence
        if (
            source_batch.numel() != count
            or source_view.numel() != count
            or source_grid.shape != (count, 2)
            or (confidence.shape != (count, 1))
        ):
            raise RuntimeError(
                f"source metadata, owner and confidence must describe the same T observations; T={count}, source_batch={tuple(source_batch.shape)}, source_view={tuple(source_view.shape)}, source_grid={tuple(source_grid.shape)}, confidence={tuple(confidence.shape)}"
            )
        if count == 0:
            raise RuntimeError("cannot sample high-resolution features for zero points")
        if bool(((source_batch < 0) | (source_batch >= images.shape[0])).any()):
            raise RuntimeError("source_batch contains an index outside high-res images")
        if bool(((source_view < 0) | (source_view >= images.shape[1])).any()):
            raise RuntimeError("source_view contains an index outside high-res images")
        local_features = self._sample_backend(
            images, source_batch, source_view, source_grid, self.local_backend
        )
        context_features = self._sample_backend(
            images, source_batch, source_view, source_grid, self.context_backend
        )
        return SimpleNamespace(
            local_features=local_features,
            context_features=context_features,
            owner=observations.owner,
            confidence=confidence,
            voxel_count=int(observations.voxel_count),
        )

    @staticmethod
    def _sample_backend(images, source_batch, source_view, source_grid, backend):
        """按 batch/view chunk 前向一个 backend，并立即采样所需 point。"""
        point_count = int(source_batch.numel())
        result = None
        filled = torch.zeros(point_count, dtype=torch.bool, device=images.device)
        chunk_size = int(backend.view_chunk_size)
        for batch_idx in range(images.shape[0]):
            for start in range(0, images.shape[1], chunk_size):
                end = min(start + chunk_size, images.shape[1])
                chosen = (
                    ((source_batch == batch_idx) & (source_view >= start) & (source_view < end))
                    .nonzero(as_tuple=False)
                    .flatten()
                )
                if chosen.numel() == 0:
                    continue
                maps = backend.extract_feature_maps(images[batch_idx, start:end], images.device)
                sampled = sample_native_feature_maps(
                    maps, source_view[chosen] - start, source_grid[chosen]
                )
                if result is None:
                    result = sampled.new_empty((point_count, sampled.shape[1]))
                elif result.shape[1] != sampled.shape[1]:
                    raise RuntimeError(
                        f"feature channel count changed between view chunks: {result.shape[1]} vs {sampled.shape[1]}"
                    )
                result[chosen] = sampled
                filled[chosen] = True
                del maps
        if result is None or not bool(filled.all()):
            missing = int((~filled).sum())
            raise RuntimeError(
                f"high-resolution backend did not sample all points; missing={missing}"
            )
        return result


class _FrustumImageFeatureBackend:
    """冻结的图像编码器适配器，保持 feature map 的原生分辨率。

    DINO 的输入向下取整到 patch 网格；MobileNet 直接使用当前图像。
    点采样统一使用图像归一化坐标，不放大 feature map。
    """

    def __init__(
        self,
        *,
        plane_w,
        plane_h,
        image_w,
        image_h,
        dino_input_w,
        dino_input_h,
        dino_patch_size=14,
        dino_upsample_to_plane=False,
        dino_amp=True,
        dino_feature_dtype="float16",
        feature_model,
        train_feature_model=False,
    ):
        if dino_upsample_to_plane:
            raise ValueError("Feature maps are sampled at native resolution")
        self.feature_model = feature_model
        self.train_feature_model = bool(train_feature_model)
        self.plane_h, self.plane_w = (plane_h, plane_w)
        self.image_h, self.image_w = (image_h, image_w)
        self.dino_input_h, self.dino_input_w = (dino_input_h, dino_input_w)
        self.dino_patch_size = dino_patch_size
        self.dino_amp = dino_amp
        self.dino_upsample_to_plane = False
        self.dino_feature_dtype = getattr(torch, dino_feature_dtype)

    @property
    def view_chunk_size(self):
        return 1

    def sync_sizes(self, *, plane_h, plane_w, image_h, image_w):
        self.plane_h, self.plane_w = (plane_h, plane_w)
        self.image_h, self.image_w = (image_h, image_w)
        self.dino_input_h, self.dino_input_w = (image_h, image_w)

    def set_trainable(self, enabled):
        self.train_feature_model = bool(enabled)

    @contextmanager
    def image_size_context(self, image_h, image_w, *, plane_h=None, plane_w=None):
        previous = (self.dino_input_h, self.dino_input_w)
        self.dino_input_h, self.dino_input_w = (image_h, image_w)
        try:
            yield
        finally:
            self.dino_input_h, self.dino_input_w = previous

    @contextmanager
    def point_feature_context(self, images, *, upsample_to_plane=False):
        if upsample_to_plane:
            raise ValueError("Feature maps are sampled at native resolution")
        previous = (self.dino_input_h, self.dino_input_w)
        patch = self.dino_patch_size
        self.dino_input_h = max(patch, images.shape[-2] // patch * patch)
        self.dino_input_w = max(patch, images.shape[-1] // patch * patch)
        try:
            yield
        finally:
            self.dino_input_h, self.dino_input_w = previous

    def cache_signature(self, images):
        return (tuple(images.shape), self.dino_input_h, self.dino_input_w, str(images.device))

    def upsample_info(self):
        return SimpleNamespace(upsample=False, target="native", mode="sample")

    def extract_feature_maps(self, images, device):
        images = images.to(device)
        inputs = F.interpolate(
            images,
            size=(self.dino_input_h, self.dino_input_w),
            mode="bilinear",
            align_corners=False,
        )
        mean = inputs.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
        std = inputs.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
        inputs = (inputs - mean) / std
        device_type = torch.device(device).type
        with (
            torch.set_grad_enabled(self.train_feature_model),
            torch.autocast(
                device_type, dtype=torch.float16, enabled=self.dino_amp and device_type == "cuda"
            ),
        ):
            outputs = self.feature_model(inputs)
        outputs = list(outputs) if isinstance(outputs, (list, tuple)) else [outputs]
        maps = []
        for output in outputs:
            if output.ndim == 3:
                batch, tokens, channels = output.shape
                height = self.dino_input_h // self.dino_patch_size
                width = self.dino_input_w // self.dino_patch_size
                output = (
                    output.reshape(batch, height, width, channels).permute(0, 3, 1, 2).contiguous()
                )
            maps.append(output.to(self.dino_feature_dtype))
        return maps[0] if len(maps) == 1 else tuple(maps)


class FrustumDinoFeatureBackend(_FrustumImageFeatureBackend):
    """DINO token maps -> native spatial maps."""


class FrustumMobileNetFeatureBackend(_FrustumImageFeatureBackend):
    """MobileNet multi-scale native maps using the same sampling protocol."""


class HighResolutionFeatureBackend:
    """Thin ``high-resolution image -> feature map`` backend.

    The feature network remains a trainer-owned model so that DDP, optimizer
    and checkpoint handling stay outside this utility.  This class only
    converts the dataset's compact uint8 RGB tensors, applies the requested
    normalization and validates the feature-map protocol.  It deliberately
    contains no camera or voxel geometry.

    ``feature_model`` may return one ``[V,C,Hf,Wf]`` tensor or a sequence of
    native-resolution maps.  This backend never resizes those maps.  A sampler
    later evaluates every map at the same normalized source-pixel location and
    concatenates the sampled channels.

    Separate feature sources use separate instances of this class.  For
    example, a trainable full-resolution local CNN and a frozen high-resolution
    MobileNet have independent models, normalization policies and optimizer
    ownership even though they implement the same backend protocol.
    """

    _NORMALIZATIONS = {"zero_one", "imagenet", "minus_one_one"}

    def __init__(
        self,
        feature_model,
        *,
        view_chunk_size=1,
        amp=True,
        feature_dtype="float16",
        normalization="imagenet",
        train_feature_model=False,
        expected_feature_channels=192,
        feature_model_kwargs=None,
    ):
        if feature_model is None:
            raise ValueError("HighResolutionFeatureBackend requires feature_model")
        self.feature_model = feature_model
        self._view_chunk_size = int(view_chunk_size)
        if self._view_chunk_size <= 0:
            raise ValueError("view_chunk_size must be positive")
        self.amp = bool(amp)
        self.feature_dtype = self._resolve_dtype(feature_dtype)
        self.normalization = str(normalization).lower()
        if self.normalization not in self._NORMALIZATIONS:
            raise ValueError(
                f"normalization must be one of {sorted(self._NORMALIZATIONS)}, got {normalization!r}"
            )
        self.train_feature_model = bool(train_feature_model)
        self.feature_model_kwargs = dict(feature_model_kwargs or {})
        self.expected_feature_channels = (
            None if expected_feature_channels is None else int(expected_feature_channels)
        )
        if self.expected_feature_channels is not None and self.expected_feature_channels <= 0:
            raise ValueError("expected_feature_channels must be positive")
        module = feature_model.module if hasattr(feature_model, "module") else feature_model
        channel_query = getattr(module, "output_channels_for_factor", None)
        if callable(channel_query):
            configured_channels = channel_query(self.feature_model_kwargs.get("downscale_factor"))
        else:
            configured_channels = getattr(module, "out_channels", None)
        if (
            configured_channels is not None
            and self.expected_feature_channels is not None
            and (int(configured_channels) != self.expected_feature_channels)
        ):
            raise RuntimeError(
                f"High-resolution feature model channel mismatch: model.out_channels={configured_channels}, expected={self.expected_feature_channels}"
            )
        if not self.train_feature_model:
            trainable = [
                name for name, parameter in module.named_parameters() if parameter.requires_grad
            ]
            if trainable:
                raise RuntimeError(
                    f"High-resolution feature model must be frozen in its model config (set args.trainable=false); trainable parameters include {trainable[:5]}"
                )
            self.feature_model.eval()
        self.plane_h = self.plane_w = None
        self.image_h = self.image_w = None

    @property
    def view_chunk_size(self):
        return self._view_chunk_size

    def sync_sizes(self, *, plane_h, plane_w, image_h, image_w):
        """Keep the common feature-backend lifecycle interface."""
        self.plane_h = int(plane_h)
        self.plane_w = int(plane_w)
        self.image_h = int(image_h)
        self.image_w = int(image_w)

    def set_trainable(self, trainable):
        """Control whether feature extraction records an autograd graph."""
        trainable = bool(trainable)
        module = (
            self.feature_model.module
            if hasattr(self.feature_model, "module")
            else self.feature_model
        )
        if trainable and (not any((parameter.requires_grad for parameter in module.parameters()))):
            raise RuntimeError(
                "Cannot unfreeze HighResolutionFeatureBackend after trainer initialization; enable training in the model config so DDP and the optimizer own its parameters"
            )
        self.train_feature_model = trainable
        self.feature_model.train(trainable)

    def extract_feature_maps(self, images, device):
        """Return one or more dense maps from ``images=[V,3,H,W]``."""
        if images.ndim != 4 or images.shape[1] != 3:
            raise RuntimeError(
                f"High-resolution images must be [V,3,H,W], got {tuple(images.shape)}"
            )
        inputs = images.to(device=device, non_blocking=True)
        if not inputs.is_floating_point():
            inputs = inputs.float().div_(255.0)
        else:
            inputs = inputs.float()
        inputs = self._normalize(inputs)
        device_type = torch.device(device).type
        with (
            torch.set_grad_enabled(self.train_feature_model),
            torch.autocast(
                device_type=device_type,
                dtype=torch.float16,
                enabled=self.amp and device_type == "cuda",
            ),
        ):
            outputs = self.feature_model(inputs, **self.feature_model_kwargs)
        maps = list(outputs) if isinstance(outputs, (tuple, list)) else [outputs]
        if not maps:
            raise RuntimeError("High-resolution feature model returned no maps")
        for index, value in enumerate(maps):
            if not torch.is_tensor(value) or value.ndim != 4:
                raise RuntimeError(
                    f"High-resolution feature model must return [V,C,Hf,Wf] map(s); map {index} has type/shape {type(value).__name__}/{getattr(value, 'shape', None)}"
                )
            if value.shape[0] != images.shape[0]:
                raise RuntimeError(
                    f"Feature map {index} batch {value.shape[0]} does not match image batch {images.shape[0]}"
                )
            if value.shape[1] <= 0 or value.shape[-2] <= 0 or value.shape[-1] <= 0:
                raise RuntimeError(
                    f"Feature map {index} has an empty channel/spatial axis: {tuple(value.shape)}"
                )
        feature_channels = sum((int(value.shape[1]) for value in maps))
        if (
            self.expected_feature_channels is not None
            and feature_channels != self.expected_feature_channels
        ):
            raise RuntimeError(
                f"High-resolution feature output channel mismatch: maps={[int(value.shape[1]) for value in maps]} sum to {feature_channels}, expected {self.expected_feature_channels}"
            )
        maps = [value.contiguous().to(dtype=self.feature_dtype) for value in maps]
        return tuple(maps) if isinstance(outputs, (tuple, list)) else maps[0]

    def cache_signature(self, images):
        """Describe cached features without retaining the image tensor."""
        return (
            tuple(images.shape),
            str(images.device),
            str(images.dtype),
            self.normalization,
            str(self.feature_dtype),
            tuple(sorted(self.feature_model_kwargs.items())),
        )

    def _normalize(self, images):
        if self.normalization == "zero_one":
            return images
        if self.normalization == "minus_one_one":
            return images.mul(2.0).sub(1.0)
        mean = images.new_tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
        std = images.new_tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
        return (images - mean) / std

    @staticmethod
    def _resolve_dtype(value):
        if isinstance(value, torch.dtype):
            return value
        key = str(value).lower()
        aliases = {
            "float32": torch.float32,
            "fp32": torch.float32,
            "float16": torch.float16,
            "fp16": torch.float16,
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
        }
        if key not in aliases:
            raise ValueError(f"Unsupported feature_dtype: {value!r}")
        return aliases[key]


class DepthPointVoxelShuffleFeatureSampler(DepthPointVoxelFeatureSampler):
    """Depth-point observation builder using deterministic shuffle feature grids.

    This is the independent ``shuffle`` alternative to the existing
    ``sampler`` feature path.  Voxelization, point capping, owner/rank and local
    NDC offsets are inherited unchanged.  Only the image observation is
    replaced by a fixed 128x240 feature grid built from:

    * RGB pixel-unshuffle(4): 48 channels;
    * DINOv2-B/14 blocks [2,5,8,11], each 768 -> pixel-shuffle(4):
      4 * 48 = 192 channels;
    * MobileNetV3-Large features [1,3,6,12] transformed to the plane grid:
      64 + 24 + 10 + 7 = 105 channels.

    The returned ``cnn_features`` therefore has 345 channels.  Confidence and
    local NDC offset remain separate raw observations and are concatenated by
    the trainer, producing the configured 349-D QueryFeatureFusion token.
    No CNN-DINO gate, NAF, interpolation sampling or trainable fusion is run in
    this class.
    """

    RGB_CHANNELS = 48
    DINO_CHANNELS = 192
    CNN_CHANNELS = 105
    VISUAL_CHANNELS = 345

    @staticmethod
    def _model(module):
        return module.module if hasattr(module, "module") else module

    @staticmethod
    def _to_plane_by_shuffle(feature, plane_h, plane_w, label):
        source_h, source_w = feature.shape[-2:]
        if (source_h, source_w) == (plane_h, plane_w):
            return feature
        if source_h % plane_h == 0 and source_w % plane_w == 0:
            factor_h, factor_w = source_h // plane_h, source_w // plane_w
            if factor_h != factor_w:
                raise RuntimeError(f"{label} has anisotropic downscale factor")
            return F.pixel_unshuffle(feature, factor_h)
        if plane_h % source_h == 0 and plane_w % source_w == 0:
            factor_h, factor_w = plane_h // source_h, plane_w // source_w
            if factor_h != factor_w:
                raise RuntimeError(f"{label} has anisotropic upscale factor")
            factor = factor_h
            if feature.shape[1] % (factor * factor) != 0:
                raise RuntimeError(
                    f"{label} channels={feature.shape[1]} not divisible by {factor * factor}"
                )
            return F.pixel_shuffle(feature, factor)
        raise RuntimeError(
            f"{label} spatial size {source_h}x{source_w} cannot be shuffled to "
            f"{plane_h}x{plane_w}"
        )

    def _shuffle_feature_maps(self, images, depth_h, depth_w):
        if tuple(images.shape[-2:]) != (512, 960):
            raise RuntimeError(
                f"shuffle mode requires RGB 512x960, got {tuple(images.shape[-2:])}"
            )
        if (depth_h, depth_w) != (128, 240):
            raise RuntimeError(
                f"shuffle mode requires depth/plane 128x240, got {depth_h}x{depth_w}"
            )
        trainer = self.trainer
        cnn = trainer.training_models.get("cnn_feature", trainer.models.get("cnn_feature"))
        dino = trainer.training_models.get("dino_feature", trainer.models.get("dino_feature"))
        if cnn is None or dino is None:
            raise RuntimeError("shuffle mode requires cnn_feature and dino_feature models")
        cnn_impl, dino_impl = self._model(cnn), self._model(dino)
        if getattr(cnn_impl, "variant", None) != "large":
            raise RuntimeError("shuffle mode requires MobileNetV3-Large")
        if tuple(getattr(cnn_impl, "layer_indices", ())) != (1, 3, 6, 12):
            raise RuntimeError("shuffle mode requires MobileNet layers [1,3,6,12]")
        if tuple(getattr(dino_impl, "block_indices", ())) != (2, 5, 8, 11):
            raise RuntimeError("shuffle mode requires DINO blocks [2,5,8,11]")

        rgb = F.pixel_unshuffle(images, 4)
        mean = images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        normalized = (images - mean) / std
        patch_size = int(dino_impl.patch_size)
        dino_h, dino_w = 294, 560
        if dino_h % patch_size != 0 or dino_w % patch_size != 0:
            raise RuntimeError(
                f"DINO shuffle input {dino_h}x{dino_w} must be divisible by patch size {patch_size}"
            )
        dino_images = F.interpolate(
            images, size=(dino_h, dino_w), mode="bilinear", align_corners=False
        )
        dino_normalized = (dino_images - mean) / std
        amp = images.is_cuda
        with torch.autocast(device_type=images.device.type, dtype=torch.float16, enabled=amp):
            cnn_maps = cnn(normalized)
            dino_chunks = [[] for _ in dino_impl.block_indices]
            chunk_size = int(getattr(trainer, "shuffle_dino_view_chunk_size", 1))
            for start in range(0, images.shape[0], chunk_size):
                block_tokens = dino(dino_normalized[start : start + chunk_size])
                for output_list, tokens in zip(dino_chunks, block_tokens):
                    output_list.append(tokens)
            dino_tokens = tuple(torch.cat(parts, dim=0) for parts in dino_chunks)

        cnn_parts = [
            self._to_plane_by_shuffle(value, depth_h, depth_w, f"MobileNet[{index}]")
            for index, value in zip((1, 3, 6, 12), cnn_maps)
        ]
        patch_h = dino_h // patch_size
        patch_w = dino_w // patch_size
        dino_parts = []
        for block_index, tokens in zip(dino_impl.block_indices, dino_tokens):
            if tokens.shape[1] != patch_h * patch_w:
                raise RuntimeError(
                    f"DINO block {block_index} produced {tokens.shape[1]} tokens, "
                    f"expected {patch_h}x{patch_w}"
                )
            token_map = tokens.reshape(
                tokens.shape[0], patch_h, patch_w, tokens.shape[-1]
            ).permute(0, 3, 1, 2).contiguous()
            token_map = F.interpolate(
                token_map, size=(32, 60), mode="bilinear", align_corners=False
            )
            dino_parts.append(F.pixel_shuffle(token_map, 4))

        visual = torch.cat(
            [rgb.to(dtype=cnn_parts[0].dtype), *dino_parts, *cnn_parts], dim=1
        ).to(dtype=torch.float16 if images.is_cuda else torch.float32).contiguous()
        if visual.shape[1] != self.VISUAL_CHANNELS:
            raise RuntimeError(
                f"shuffle visual feature must have {self.VISUAL_CHANNELS} channels, "
                f"got {visual.shape[1]}"
            )
        return visual

    def build_base_condition_feature_map(self, base_images):
        """Build the dense base-view condition map at frustum-plane resolution.

        Purpose:
            Reuse the shuffle branch's exact RGB/CNN spatial rearrangement for
            decoder conditioning.  No NAF, bilinear feature interpolation or
            DINO feature is used here.

        Input:
            ``base_images``: ``[B,3,512,960]`` RGB in ``[0,1]``.

        Output:
            ``[B,153,128,240]`` consisting of RGB PixelUnshuffle(4), followed
            by MobileNetV3-Large features.1/3/6/12 transformed with only
            PixelShuffle/PixelUnshuffle.  Their channel counts are
            ``48 + 64 + 24 + 10 + 7 = 153``.
        """
        if tuple(base_images.shape[-2:]) != (512, 960):
            raise RuntimeError(
                "shuffle base condition requires RGB 512x960, got "
                f"{tuple(base_images.shape[-2:])}"
            )
        trainer = self.trainer
        cnn = trainer.training_models.get(
            "cnn_feature", trainer.models.get("cnn_feature")
        )
        if cnn is None:
            raise RuntimeError("shuffle base condition requires cnn_feature")
        cnn_impl = self._model(cnn)
        if getattr(cnn_impl, "variant", None) != "large":
            raise RuntimeError("shuffle base condition requires MobileNetV3-Large")
        if tuple(getattr(cnn_impl, "layer_indices", ())) != (1, 3, 6, 12):
            raise RuntimeError(
                "shuffle base condition requires MobileNet layers [1,3,6,12]"
            )

        mean = base_images.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = base_images.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        normalized = (base_images - mean) / std
        with torch.autocast(
            device_type=base_images.device.type,
            dtype=torch.float16,
            enabled=base_images.is_cuda,
        ):
            cnn_maps = cnn(normalized)
        cnn_parts = [
            self._to_plane_by_shuffle(value, 128, 240, f"MobileNet[{index}]")
            for index, value in zip((1, 3, 6, 12), cnn_maps)
        ]
        condition = torch.cat(
            [F.pixel_unshuffle(base_images, 4).to(cnn_parts[0].dtype), *cnn_parts],
            dim=1,
        ).contiguous()
        if condition.shape[1:] != (153, 128, 240):
            raise RuntimeError(
                "shuffle base condition must be [B,153,128,240], got "
                f"{tuple(condition.shape)}"
            )
        return condition

    def _sample_corresponding_features(
        self,
        images,
        points,
        linear_indices,
        c2ws,
        plane_intrinsic,
        depth_h,
        depth_w,
        force_cnn_only=False,
        return_parts=True,
    ):
        if force_cnn_only:
            raise RuntimeError("shuffle mode does not support force_cnn_only")
        point_views, pixel_x, pixel_y = self._decode_linear_indices(
            linear_indices, depth_h, depth_w
        )
        feature_maps = self._shuffle_feature_maps(images, depth_h, depth_w)
        features = feature_maps[point_views, :, pixel_y, pixel_x]
        return SimpleNamespace(
            cnn_features=features,
            dino_features=None,
            extra_features=None,
        )

    @staticmethod
    def _sample_rgb_features(images, point_views, pixel_x, pixel_y, depth_h, depth_w):
        return DepthPointVoxelFeatureSampler._sample_rgb_features(
            images, point_views, pixel_x, pixel_y, depth_h, depth_w
        )


# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
# Research/noncommercial terms: licenses/GaussianSplatting.txt.
# Original contact: george.drettakis@inria.fr

import time
import torch
import numpy as np
from torch import nn
import os
import json
from plyfile import PlyData, PlyElement
from .utils import strip_symmetric, build_rotation, build_scaling_rotation
from torchvision.utils import save_image
from tqdm import tqdm
from .utils import PlaneSampler, inverse_sigmoid
import math


class GaussianModel:
    def setup_functions(self):

        def build_covariance_from_scaling_rotation(scaling, scaling_modifier, rotation):
            L = build_scaling_rotation(scaling_modifier * scaling, rotation)
            actual_covariance = L @ L.transpose(1, 2)
            symm = strip_symmetric(actual_covariance)
            return symm

        self.scaling_activation = torch.exp
        self.scaling_inverse_activation = torch.log
        self.covariance_activation = build_covariance_from_scaling_rotation
        self.opacity_activation = torch.sigmoid
        self.inverse_opacity_activation = inverse_sigmoid
        self.rotation_activation = torch.nn.functional.normalize

    def __init__(self, sh_degree):
        self.max_sh_degree = sh_degree
        self._xyz = torch.empty(0)
        self._features_dc = torch.empty(0)
        self._features_rest = torch.empty(0)
        self._scaling = torch.empty(0)
        self._rotation = torch.empty(0)
        self._opacity = torch.empty(0)
        self._covariance_precomp = None
        self.setup_functions()

    @property
    def get_scaling(self):
        if self._scaling is None:
            raise RuntimeError(
                "This Gaussian uses precomputed Cartesian covariance; scale parameters are intentionally unavailable"
            )
        max_log_scale = 3.0
        return self.scaling_activation(torch.clamp(self._scaling, min=-20.0, max=max_log_scale))

    @property
    def get_rotation(self):
        if self._rotation is None:
            raise RuntimeError(
                "This Gaussian uses precomputed Cartesian covariance; rotation parameters are intentionally unavailable"
            )
        return self.rotation_activation(self._rotation)

    @property
    def get_xyz(self):
        return self._xyz

    @property
    def get_features(self):
        features_dc = self._features_dc
        features_rest = self._features_rest
        return torch.cat((features_dc, features_rest), dim=1)

    @property
    def get_features_dc(self):
        return self._features_dc

    @property
    def get_features_rest(self):
        return self._features_rest

    @property
    def get_opacity(self):
        return self.opacity_activation(self._opacity)

    @property
    def get_covariance_precomp(self):
        return self._covariance_precomp

    def get_covariance(self, scaling_modifier=1):
        self._validate_shape_representation()
        if self._covariance_precomp is not None:
            return self._covariance_precomp * scaling_modifier**2
        return self.covariance_activation(self.get_scaling, scaling_modifier, self._rotation)

    def _validate_shape_representation(self):
        """Require exactly one authoritative Gaussian-shape representation."""
        has_covariance = self._covariance_precomp is not None
        has_scaling = self._scaling is not None
        has_rotation = self._rotation is not None
        if has_scaling != has_rotation:
            raise RuntimeError("Gaussian scale and rotation must either both exist or both be None")
        if has_covariance == has_scaling:
            raise RuntimeError(
                "Gaussian shape representation must be mutually exclusive: use either scale/rotation or precomputed covariance"
            )

    def filter_invalid_gaussians_(self, max_log_scale=3.0):
        self._validate_shape_representation()
        if self._xyz.numel() == 0:
            return (0, 0)
        keep = torch.ones((self._xyz.shape[0],), dtype=torch.bool, device=self._xyz.device)
        keep = keep & torch.isfinite(self._xyz).all(dim=1)
        keep = keep & torch.isfinite(self._features_dc.flatten(start_dim=1)).all(dim=1)
        keep = keep & torch.isfinite(self._features_rest.flatten(start_dim=1)).all(dim=1)
        keep = keep & torch.isfinite(self._opacity).all(dim=1)
        if self._covariance_precomp is not None:
            keep = keep & torch.isfinite(self._covariance_precomp).all(dim=1)
        else:
            keep = keep & torch.isfinite(self._scaling).all(dim=1)
            keep = keep & torch.isfinite(self._rotation).all(dim=1)
        before = int(keep.numel())
        if keep.all():
            return (before, before)
        self._xyz = self._xyz[keep]
        self._features_dc = self._features_dc[keep]
        self._features_rest = self._features_rest[keep]
        self._opacity = self._opacity[keep]
        if self._covariance_precomp is not None:
            self._covariance_precomp = self._covariance_precomp[keep]
        else:
            self._scaling = self._scaling[keep]
            self._rotation = self._rotation[keep]
        return (before, int(keep.sum().item()))


class FGModel(GaussianModel):
    """Frustum Gaussian geometry, covariance conversion and PLY export."""

    GAUSSIAN_SH_DEGREE = 3
    GAUSSIAN_SH_REST_CHANNELS = 45
    GAUSSIAN_FEATURE_CHANNELS = 56

    def __init__(
        self,
        K_frustum_x=0.45,
        K_frustum_y=0.8,
        sh_degree=1,
        plane_h=1728 // 3,
        plane_w=3072 // 3,
        num_plane=864,
        first_level_scale=20.0,
        first_level_num_plane=832,
        near_scale=1.0,
        far_scale=100.0,
        delta_M=0.04,
        plane_sampling_mode="hybrid_uniform_disparity",
        pixel_coverage=0.1,
        axial_scale_ratio=1.0,
        axial_scale_mode="lateral_geomean",
        axial_scale_first_interval_ratio=0.2,
        min_scale_resize=0.01,
        max_scale_resize=2.0,
        scale_factor_mode="bounded_sigmoid",
        position_offset_range=1.0,
        opacity_mode="layered_base_delta",
    ):
        super().__init__(sh_degree=sh_degree)
        self.num_plane = num_plane
        self.plane_h = None
        self.plane_w = None
        if plane_h is not None or plane_w is not None:
            self.configure_spatial_size(plane_h=plane_h, plane_w=plane_w)
        self.K_frustum_x = K_frustum_x
        self.K_frustum_y = K_frustum_y
        self.K_frustum_cx = 0.5
        self.K_frustum_cy = 0.5
        self.near = near_scale
        self.far = far_scale
        self.first_level_scale = first_level_scale
        self.first_level_num_plane = first_level_num_plane
        self.delta_M = delta_M
        self.plane_sampling_mode = str(plane_sampling_mode).lower()
        if self.plane_sampling_mode == "hybrid_uniform_disparity":
            self.disparity_levels = PlaneSampler.hybrid_increasing(
                self.near,
                self.far,
                self.first_level_scale,
                self.first_level_num_plane,
                self.num_plane - self.first_level_num_plane,
                delta_M=self.delta_M,
            )
            self.planes_depth = torch.flip(
                torch.reciprocal(self.disparity_levels).unsqueeze(0), dims=[1]
            )
        elif self.plane_sampling_mode == "pixel_footprint":
            self.disparity_levels = torch.empty(0, dtype=torch.float32)
            self.planes_depth = torch.empty((1, 0), dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported plane_sampling_mode={self.plane_sampling_mode!r}")
        self.pixel_coverage = float(pixel_coverage)
        self.axial_scale_ratio = float(axial_scale_ratio)
        self.axial_scale_mode = str(axial_scale_mode)
        self.axial_scale_first_interval_ratio = float(axial_scale_first_interval_ratio)
        self.min_scale_resize = float(min_scale_resize)
        self.max_scale_resize = float(max_scale_resize)
        self.scale_factor_mode = str(scale_factor_mode)
        self.position_offset_range = float(position_offset_range)
        self.opacity_mode = str(opacity_mode).lower()
        if self.pixel_coverage <= 0:
            raise ValueError("pixel_coverage must be positive")
        if self.position_offset_range <= 0:
            raise ValueError("position_offset_range must be positive")
        if self.opacity_mode not in {"layered_base_delta", "direct"}:
            raise ValueError(
                f"opacity_mode must be 'layered_base_delta' or 'direct', got {self.opacity_mode!r}"
            )
        if self.scale_factor_mode != "bounded_sigmoid":
            raise ValueError(f"Unsupported scale_factor_mode={self.scale_factor_mode!r}")
        if not 0 <= self.min_scale_resize < 1 < self.max_scale_resize:
            raise ValueError(
                f"Scale resize range must satisfy 0 <= min < 1 < max, got [{self.min_scale_resize}, {self.max_scale_resize}]"
            )
        if torch.cuda.is_available():
            cur_gpu_id = torch.cuda.current_device()
            device = torch.device(f"cuda:{cur_gpu_id}")
        else:
            device = torch.device("cpu")
        self.planes_depth = self.planes_depth.to(device)

    def configure_spatial_size(self, *, plane_h, plane_w):
        """Set the scene frustum-plane size before composing Gaussians."""
        self.plane_h = int(plane_h)
        self.plane_w = int(plane_w)
        if self.plane_h <= 0 or self.plane_w <= 0:
            raise ValueError(
                f"plane_h and plane_w must be positive, got {self.plane_h}x{self.plane_w}"
            )

    @staticmethod
    def _multiply_quaternions(left, right):
        """Hamilton product for scalar-first quaternions ``[w, x, y, z]``."""
        lw, lx, ly, lz = left.unbind(dim=-1)
        rw, rx, ry, rz = right.unbind(dim=-1)
        return torch.stack(
            [
                lw * rw - lx * rx - ly * ry - lz * rz,
                lw * rx + lx * rw + ly * rz - lz * ry,
                lw * ry - lx * rz + ly * rw + lz * rx,
                lw * rz + lx * ry - ly * rx + lz * rw,
            ],
            dim=-1,
        )

    def set_scene_plane_geometry(self, intrinsic):
        """Set this scene's plane intrinsic and, when requested, its depths.

        ``intrinsic`` must be ``[fx, fy, cx, cy]`` in pixels at the current
        ``plane_h x plane_w`` resolution.  No fallback or rescaling is done.
        """
        intrinsic = torch.as_tensor(intrinsic, dtype=torch.float32)
        if intrinsic.ndim != 1 or intrinsic.shape[0] != 4:
            raise ValueError(
                f"intrinsic must contain [fx, fy, cx, cy], got shape={tuple(intrinsic.shape)}"
            )
        fx, fy, cx, cy = intrinsic
        if fx.item() <= 0 or fy.item() <= 0:
            raise ValueError(f"fx and fy must be positive, got fx={fx.item()}, fy={fy.item()}")
        if self.plane_h is None or self.plane_w is None:
            raise RuntimeError(
                "FGModel spatial size is not configured; call configure_spatial_size() first"
            )
        self.K_frustum_x = float(fx.item() / self.plane_w)
        self.K_frustum_y = float(fy.item() / self.plane_h)
        self.K_frustum_cx = float(cx.item() / self.plane_w)
        self.K_frustum_cy = float(cy.item() / self.plane_h)
        if self.plane_sampling_mode == "pixel_footprint":
            depths = PlaneSampler.pixel_footprint_depths(
                near=self.near,
                num_planes=self.num_plane,
                fx_pixel=fx,
                fy_pixel=fy,
                device=intrinsic.device,
            )
            self.planes_depth = depths.unsqueeze(0)
            self.disparity_levels = torch.flip(torch.reciprocal(depths), dims=[0])

    def compute_layer_value(self, points_layer, planes_depth):
        """
        points_layer: Tensor [N, 1], layer index for each point
                    values in {-1, 0, 1, ..., 383}
        planes_depth: list or 1D tensor, length = 384

        return:
            values: Tensor [N, 1]
        """
        device = points_layer.device
        dtype = torch.float32
        planes_depth = planes_depth.squeeze()
        if not torch.is_tensor(planes_depth):
            planes_depth = torch.tensor(planes_depth, device=device, dtype=dtype)
        else:
            planes_depth = planes_depth.to(device=device, dtype=dtype)
        N = points_layer.shape[0]
        values = torch.ones((N, 1), device=device, dtype=dtype)
        valid_mask = (points_layer > 0) & (points_layer < self.num_plane - 1)
        if valid_mask.any():
            l = points_layer[valid_mask].long().squeeze()
            depth_diff = (planes_depth[l + 1] - planes_depth[l - 1]) / 1.5
            values[valid_mask] = depth_diff
        return values

    @staticmethod
    def interp_plane_depth(s: torch.Tensor, planes_depth: torch.Tensor):
        """
        s: [N] 浮点索引
        planes_depth: [1, num_plane]
        return: [N] 插值后的深度
        """
        k = torch.floor(s).long()
        frac = s - k
        k1 = torch.clamp(k + 1, max=planes_depth.size(1) - 1)
        z0 = planes_depth[0, k]
        z1 = planes_depth[0, k1]
        return z0 * (1 - frac) + z1 * frac

    def load_planes2gs(self, feats, coords, sh_degree=1, scales_are_ndc=False):
        if self.plane_h is None or self.plane_w is None:
            raise RuntimeError(
                "FGModel spatial size is not configured; call configure_spatial_size() first"
            )
        device = feats.device
        dtype = feats.dtype
        self._K_norm = torch.tensor(
            [
                [self.K_frustum_x, 0, self.K_frustum_cx],
                [0, self.K_frustum_y, self.K_frustum_cy],
                [0, 0, 1],
            ],
            device=device,
            dtype=dtype,
        )
        self.K_plane = torch.tensor(
            [
                [self.K_frustum_x * self.plane_w, 0, self.K_frustum_cx * self.plane_w],
                [0, self.K_frustum_y * self.plane_h, self.K_frustum_cy * self.plane_h],
                [0, 0, 1],
            ],
            device=device,
            dtype=dtype,
        )
        f = feats
        voxel_idx = coords
        s = voxel_idx[:, 0]
        h = voxel_idx[:, 1]
        w = voxel_idx[:, 2]
        fx, fy, cx, cy = (
            self.K_plane[0, 0],
            self.K_plane[1, 1],
            self.K_plane[0, 2],
            self.K_plane[1, 2],
        )
        z = self.interp_plane_depth(s, self.planes_depth)
        u = (w - cx) / fx
        v = (h - cy) / fy
        X = u * z
        Y = v * z
        Z = z
        xyz = torch.stack([X, Y, Z], dim=1)
        sh_channels = 3 * (int(sh_degree) + 1) ** 2
        required_channels = sh_channels + 1 + 3 + 4
        if f.shape[-1] < required_channels:
            raise RuntimeError(
                f"load_planes2gs received too few channels for sh_degree={sh_degree}: got {f.shape[-1]}, expected at least {required_channels}"
            )
        f_dc = f[:, :3]
        f_rest = f[:, 3:sh_channels]
        f_opacities = f[:, sh_channels : sh_channels + 1]
        f_scale = f[:, sh_channels + 1 : sh_channels + 4]
        f_rotation = f[:, sh_channels + 4 : sh_channels + 8]
        f_dc = f_dc.view(-1, 3, 1)
        rest_basis = (int(sh_degree) + 1) ** 2 - 1
        if rest_basis == 0:
            f_rest = f.new_empty((f.shape[0], 3, 0))
        else:
            f_rest = f_rest.view(-1, 3, rest_basis)
        self._xyz = xyz.to(dtype=torch.float)
        self._features_dc = f_dc.to(dtype=torch.float).transpose(1, 2).contiguous()
        self._features_rest = f_rest.to(dtype=torch.float).transpose(1, 2).contiguous()
        self._opacity = f_opacities.to(torch.float)
        scale_parameters = f_scale.to(torch.float)
        rotation_parameters = f_rotation.to(torch.float)
        if scales_are_ndc:
            self._covariance_precomp = self._unproject_covariance(
                scale_parameters, rotation_parameters, fx, fy, cx, cy
            )
            self._scaling = None
            self._rotation = None
        else:
            self._scaling = scale_parameters
            self._rotation = rotation_parameters
            self._covariance_precomp = None
        self._validate_shape_representation()
        self.active_sh_degree = sh_degree
        self.max_sh_degree = max(int(getattr(self, "max_sh_degree", 0)), int(sh_degree))

    def construct_list_of_attributes(self):
        l = ["x", "y", "z", "nx", "ny", "nz"]
        for i in range(self._features_dc.shape[1] * self._features_dc.shape[2]):
            l.append("f_dc_{}".format(i))
        for i in range(self._features_rest.shape[1] * self._features_rest.shape[2]):
            l.append("f_rest_{}".format(i))
        l.append("opacity")
        for i in range(3):
            l.append("scale_{}".format(i))
        for i in range(4):
            l.append("rot_{}".format(i))
        return l

    def _unproject_covariance(self, log_scales, quaternions, fx, fy, cx, cy):
        """Transform depth-weighted NDC covariance into camera-space covariance.

        The composer represents a Gaussian in
        ``q = [Z * x_ndc, Z * y_ndc, Z]`` coordinates.  For a general pixel
        intrinsic ``[fx, fy, cx, cy]``, the corresponding camera coordinate is

        ``[X, Y, Z] = linear @ q``

        with principal-point-dependent x/z and y/z coupling.  Keeping those
        off-diagonal terms makes the covariance conversion valid even when the
        principal point is not exactly at the image center.
        """
        scales = torch.exp(torch.clamp(log_scales, min=-20.0, max=3.0))
        rotations = build_rotation(quaternions)
        covariance_ndc = rotations @ torch.diag_embed(scales.square()) @ rotations.transpose(-1, -2)
        fx = torch.as_tensor(fx, device=scales.device, dtype=scales.dtype)
        fy = torch.as_tensor(fy, device=scales.device, dtype=scales.dtype)
        cx = torch.as_tensor(cx, device=scales.device, dtype=scales.dtype)
        cy = torch.as_tensor(cy, device=scales.device, dtype=scales.dtype)
        linear = torch.zeros((3, 3), device=scales.device, dtype=scales.dtype)
        linear[0, 0] = float(self.plane_w) / (2.0 * fx)
        linear[0, 2] = (float(self.plane_w) * 0.5 - cx) / fx
        linear[1, 1] = float(self.plane_h) / (2.0 * fy)
        linear[1, 2] = (float(self.plane_h) * 0.5 - cy) / fy
        linear[2, 2] = 1.0
        covariance_3d = linear @ covariance_ndc @ linear.transpose(-1, -2)
        return torch.stack(
            [
                covariance_3d[:, 0, 0],
                covariance_3d[:, 0, 1],
                covariance_3d[:, 0, 2],
                covariance_3d[:, 1, 1],
                covariance_3d[:, 1, 2],
                covariance_3d[:, 2, 2],
            ],
            dim=-1,
        )

    @staticmethod
    def _covariance6_to_matrix(covariance):
        matrix = covariance.new_zeros((covariance.shape[0], 3, 3))
        matrix[:, 0, 0] = covariance[:, 0]
        matrix[:, 0, 1] = matrix[:, 1, 0] = covariance[:, 1]
        matrix[:, 0, 2] = matrix[:, 2, 0] = covariance[:, 2]
        matrix[:, 1, 1] = covariance[:, 3]
        matrix[:, 1, 2] = matrix[:, 2, 1] = covariance[:, 4]
        matrix[:, 2, 2] = covariance[:, 5]
        return matrix

    @staticmethod
    def _rotation_matrix_to_quaternion(matrix):
        """Convert proper rotation matrices to scalar-first quaternions."""
        m00, m01, m02 = (matrix[:, 0, 0], matrix[:, 0, 1], matrix[:, 0, 2])
        m10, m11, m12 = (matrix[:, 1, 0], matrix[:, 1, 1], matrix[:, 1, 2])
        m20, m21, m22 = (matrix[:, 2, 0], matrix[:, 2, 1], matrix[:, 2, 2])
        eps = torch.finfo(matrix.dtype).eps
        q_abs = torch.sqrt(
            torch.clamp(
                torch.stack(
                    [
                        1.0 + m00 + m11 + m22,
                        1.0 + m00 - m11 - m22,
                        1.0 - m00 + m11 - m22,
                        1.0 - m00 - m11 + m22,
                    ],
                    dim=-1,
                ),
                min=0.0,
            )
        )
        candidates = torch.stack(
            [
                torch.stack([q_abs[:, 0].square(), m21 - m12, m02 - m20, m10 - m01], dim=-1),
                torch.stack([m21 - m12, q_abs[:, 1].square(), m10 + m01, m02 + m20], dim=-1),
                torch.stack([m02 - m20, m10 + m01, q_abs[:, 2].square(), m12 + m21], dim=-1),
                torch.stack([m10 - m01, m20 + m02, m21 + m12, q_abs[:, 3].square()], dim=-1),
            ],
            dim=1,
        )
        candidates = candidates / (2.0 * q_abs.clamp_min(eps)[..., None])
        best = q_abs.argmax(dim=-1)
        row = torch.arange(matrix.shape[0], device=matrix.device)
        return torch.nn.functional.normalize(candidates[row, best], dim=-1)

    def _decompose_precomputed_covariance(self, chunk_size=65536):
        """Convert packed covariance to scale/quaternion without one huge solver call.

        ``torch.linalg.eigh`` dispatches a batched cuSOLVER kernel.  Passing a
        million or more 3x3 matrices in one launch is not reliable on every
        CUDA/cuSOLVER combination and can return ``CUSOLVER_STATUS_INVALID_VALUE``
        even when every covariance entry is finite.  PLY export is offline, so
        bounded chunks are both safer and substantially less memory hungry.
        """
        if self._covariance_precomp is None:
            raise RuntimeError("No precomputed covariance is available to decompose")
        covariance6 = self._covariance_precomp.detach()
        scale_chunks = []
        quaternion_chunks = []
        for start in range(0, covariance6.shape[0], int(chunk_size)):
            covariance = self._covariance6_to_matrix(covariance6[start : start + int(chunk_size)])
            eigenvalues, rotations = torch.linalg.eigh(covariance)
            scales = torch.sqrt(torch.clamp(eigenvalues, min=torch.finfo(eigenvalues.dtype).eps))
            reflection = torch.linalg.det(rotations) < 0
            rotations[reflection, :, 0] *= -1
            scale_chunks.append(torch.log(scales))
            quaternion_chunks.append(self._rotation_matrix_to_quaternion(rotations))
        return (torch.cat(scale_chunks, dim=0), torch.cat(quaternion_chunks, dim=0))

    def save_ply(self, path):
        self._validate_shape_representation()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        xyz = self._xyz.detach().cpu().numpy()
        normals = np.zeros_like(xyz)
        f_dc = (
            self._features_dc.detach()
            .transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        f_rest = (
            self._features_rest.detach()
            .transpose(1, 2)
            .flatten(start_dim=1)
            .contiguous()
            .cpu()
            .numpy()
        )
        opacities = self._opacity.detach().cpu().numpy()
        if self._covariance_precomp is None:
            scale_tensor = self._scaling.detach()
            rotation_tensor = self._rotation.detach()
        else:
            scale_tensor, rotation_tensor = self._decompose_precomputed_covariance()
        scale = scale_tensor.cpu().numpy()
        rotation = rotation_tensor.cpu().numpy()
        dtype_full = [(attribute, "f4") for attribute in self.construct_list_of_attributes()]
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        attributes = np.concatenate(
            (xyz, normals, f_dc, f_rest, opacities, scale, rotation), axis=1
        )
        elements[:] = list(map(tuple, attributes))
        el = PlyElement.describe(elements, "vertex")
        PlyData([el]).write(path)

    def load_planes2gs_path(self, path, sh_degree=1):
        K_plane = self.K_plane
        data = torch.load(path, map_location="cpu")
        f = data["feature"]
        voxel_idx = data["idx"]
        s = voxel_idx[:, 0]
        h = voxel_idx[:, 1]
        w = voxel_idx[:, 2]
        fx, fy, cx, cy = (K_plane[0, 0], K_plane[1, 1], K_plane[0, 2], K_plane[1, 2])
        z = self.planes_depth[0, s].to("cpu")
        u = (w - cx) / fx
        v = (h - cy) / fy
        X = u * z
        Y = v * z
        Z = z
        xyz = torch.stack([X, Y, Z], dim=1)
        f_dc = f[:, :3]
        f_rest = f[:, 3:12]
        f_opacities = f[:, 12:13]
        f_scale = f[:, 13:16]
        f_rotation = f[:, 16:20]
        f_dc = f_dc.view(-1, 3, 1)
        f_rest = f_rest.view(-1, 3, (sh_degree + 1) ** 2 - 1)
        self._xyz = xyz.to(device="cuda", dtype=torch.float)
        self._features_dc = f_dc.to(device="cuda", dtype=torch.float).transpose(1, 2).contiguous()
        self._features_rest = (
            f_rest.to(device="cuda", dtype=torch.float).transpose(1, 2).contiguous()
        )
        self._opacity = f_opacities.to("cuda", torch.float)
        self._scaling = f_scale.to("cuda", torch.float)
        self._rotation = f_rotation.to("cuda", torch.float)
        self._covariance_precomp = None
        self.active_sh_degree = sh_degree


class FG_Composer:
    def __init__(self, fg_model):
        self.fg_model = fg_model
        self.pixel_coverage = fg_model.pixel_coverage
        self.axial_scale_ratio = fg_model.axial_scale_ratio
        self.axial_scale_mode = fg_model.axial_scale_mode
        self.axial_scale_first_interval_ratio = fg_model.axial_scale_first_interval_ratio
        self.min_scale_resize = fg_model.min_scale_resize
        self.max_scale_resize = fg_model.max_scale_resize
        self.scale_factor_mode = fg_model.scale_factor_mode
        self.position_offset_range = fg_model.position_offset_range
        self.opacity_mode = fg_model.opacity_mode
        self.num_plane = fg_model.num_plane
        self.plane_h = fg_model.plane_h
        self.plane_w = fg_model.plane_w

    def configure_spatial_size(self, *, plane_h, plane_w):
        """Synchronize the frustum-plane size used for coordinate composition."""
        self.plane_h = int(plane_h)
        self.plane_w = int(plane_w)
        if self.plane_h <= 0 or self.plane_w <= 0:
            raise ValueError(
                f"plane_h and plane_w must be positive, got {self.plane_h}x{self.plane_w}"
            )

    def _require_spatial_size(self):
        if self.plane_h is None or self.plane_w is None:
            raise RuntimeError(
                "FG_Composer spatial size is not configured; call configure_spatial_size() first"
            )

    @property
    def planes_depth(self):
        planes_depth = self.fg_model.planes_depth
        if planes_depth.shape != (1, self.num_plane):
            raise RuntimeError(
                "Scene plane geometry is not initialized: call FGModel.set_scene_plane_geometry(intrinsic) before composing Gaussians"
            )
        return planes_depth

    @staticmethod
    def _opacity_base_logit(num_heads: int, *, device, dtype) -> torch.Tensor:
        """Return layer-count-aware base opacity logit for a Gaussian cell.

        Each head starts from the opacity that makes all heads compose to a
        target voxel opacity of 0.5 when they overlap equally.  The network
        predicts a learnable logit delta initialized to zero and composes

            opacity = sigmoid(logit(base_opacity) + delta).

        Here ``num_heads`` is our per-voxel Gaussian layer count.
        """
        num_heads = max(int(num_heads), 1)
        base_opacity = 1.0 - 0.5 ** (1.0 / float(num_heads))
        base = torch.tensor(base_opacity, device=device, dtype=torch.float32)
        base_logit = inverse_sigmoid(base).to(dtype=dtype)
        return base_logit

    def opacity_logits_from_raw(
        self, feats: torch.Tensor, *, num_heads: int = 1, channels_per_head: int = 14
    ) -> torch.Tensor:
        """按 composer 布局解析 raw Gaussian，返回 ``[N,H]`` opacity logit。"""
        num_heads = int(num_heads)
        channels_per_head = int(channels_per_head)
        base_channels = num_heads * channels_per_head
        if num_heads <= 0 or channels_per_head < 4:
            raise ValueError("invalid Gaussian head layout")
        if feats.ndim != 2 or feats.shape[1] < base_channels:
            raise ValueError(
                f"Expected raw Gaussian [N,C] with C >= {base_channels}, got {tuple(feats.shape)}"
            )
        opacity_logits = feats[:, :base_channels].reshape(
            feats.shape[0], num_heads, channels_per_head
        )[..., 3]
        if self.opacity_mode == "layered_base_delta":
            opacity_logits = opacity_logits + self._opacity_base_logit(
                num_heads, device=feats.device, dtype=feats.dtype
            )
        return opacity_logits

    def opacity_from_raw(
        self, feats: torch.Tensor, *, num_heads: int = 1, channels_per_head: int = 14
    ) -> torch.Tensor:
        """将 decoder raw Gaussian 的 opacity 转成真实 ``[N,H]`` alpha。"""
        return torch.sigmoid(
            self.opacity_logits_from_raw(
                feats, num_heads=num_heads, channels_per_head=channels_per_head
            ).float()
        )

    def _get_scale_activation_constant(
        self, max_scale: float, min_scale: float
    ) -> tuple[float, float]:
        """Return constants for scale activation function."""
        inverse_sigmoid = lambda x: math.log(x / (1 - x))
        constant_a = (max_scale - min_scale) / (1 - min_scale) / (max_scale - 1)
        constant_b = inverse_sigmoid(torch.tensor((1.0 - min_scale) / (max_scale - min_scale)))
        return (constant_a, constant_b)

    def _scale_activation(
        self, base: torch.Tensor, learned_delta: torch.Tensor, min_scale: float, max_scale: float
    ) -> torch.Tensor:
        constant_a, constant_b = self._get_scale_activation_constant(max_scale, min_scale)
        constant_a = torch.as_tensor(
            constant_a, device=learned_delta.device, dtype=learned_delta.dtype
        )
        constant_b = torch.as_tensor(
            constant_b, device=learned_delta.device, dtype=learned_delta.dtype
        )
        delta_mul = 1.0
        scale_factor = (max_scale - min_scale) * torch.sigmoid(
            constant_a * delta_mul * learned_delta + constant_b
        ) + min_scale
        return base * scale_factor

    def _xyz_activation(self, delta_xyz):
        return self.position_offset_range * torch.tanh(delta_xyz)

    def compose_xyz(self, coords, geo_feats):
        delta_xyz = self._xyz_activation(geo_feats[:, 8:11])
        final_coords = coords + delta_xyz
        return torch.stack(
            [
                final_coords[:, 0].clamp(0, self.num_plane - 1),
                final_coords[:, 1].clamp(0, self.plane_h - 1),
                final_coords[:, 2].clamp(0, self.plane_w - 1),
            ],
            dim=1,
        )

    def _base_scale_from_frustum_cell(self, coords, geo_feats):
        """Return depth-weighted NDC base scales for the frustum voxel cells."""
        planes_depth = self.planes_depth.to(device=geo_feats.device, dtype=geo_feats.dtype)
        plane_s = coords[:, 0]
        depth = FGModel.interp_plane_depth(plane_s, planes_depth)
        scale_ndc_x = depth * (2.0 * self.pixel_coverage / float(self.plane_w))
        scale_ndc_y = depth * (2.0 * self.pixel_coverage / float(self.plane_h))
        if self.axial_scale_mode == "first_interval":
            first_interval = (planes_depth[0, 1] - planes_depth[0, 0]).abs()
            scale_ndc_z = torch.full_like(
                scale_ndc_x,
                self.axial_scale_ratio * self.axial_scale_first_interval_ratio * first_interval,
            )
        elif self.axial_scale_mode == "lateral_geomean":
            scale_ndc_z = self.axial_scale_ratio * torch.sqrt(scale_ndc_x * scale_ndc_y)
        elif self.axial_scale_mode == "first_interval_isotropic":
            first_interval = (planes_depth[0, 1] - planes_depth[0, 0]).abs()
            return torch.full(
                (coords.shape[0], 3), first_interval, dtype=geo_feats.dtype, device=geo_feats.device
            )
        else:
            raise RuntimeError(f"Unsupported axial_scale_mode={self.axial_scale_mode!r}")
        base_scale = torch.stack([scale_ndc_x, scale_ndc_y, scale_ndc_z], dim=-1)
        return base_scale

    def compose_scale(self, coords, geo_feats):
        base_scale_gaussians = self._base_scale_from_frustum_cell(coords, geo_feats)
        learned_delta = geo_feats[:, 1:4]
        min_scale = float(self.min_scale_resize)
        max_scale = float(self.max_scale_resize)
        final_scale = self._scale_activation(
            base_scale_gaussians.to(geo_feats.device), learned_delta, min_scale, max_scale
        )
        final_scale = torch.log(final_scale)
        return final_scale

    def compose_multi_gaussian_feats(
        self,
        coords: torch.Tensor,
        feats: torch.Tensor,
        num_heads: int = 4,
        channels_per_head: int = 14,
        sh_degree: int = 1,
        base_offsets: torch.Tensor | None = None,
    ):
        self._require_spatial_size()
        sh_degree = int(sh_degree)
        sh_rest_channels = 3 * ((sh_degree + 1) ** 2 - 1)
        base_channels = num_heads * channels_per_head
        sh_channels = num_heads * sh_rest_channels
        if feats.shape[-1] < base_channels:
            raise ValueError(
                f"Expected at least {base_channels} channels for {num_heads} heads, got {feats.shape[-1]}"
            )
        if feats.shape[-1] not in {base_channels, base_channels + sh_channels}:
            raise ValueError(
                f"Expected decoder features to contain either base Gaussian channels ({base_channels}) or base+SH channels ({base_channels + sh_channels}), got {feats.shape[-1]}"
            )
        base_feats = feats[:, :base_channels]
        sh_feats = (
            feats[:, base_channels : base_channels + sh_channels]
            if feats.shape[-1] >= base_channels + sh_channels
            else None
        )
        num_voxels = base_feats.shape[0]
        head_feats = (
            base_feats.reshape(num_voxels, num_heads, channels_per_head)
            .permute(1, 0, 2)
            .reshape(-1, channels_per_head)
        )
        texture_feats = head_feats[:, :3]
        geo_feats = head_feats[:, 3:]
        coords = coords.to(device=feats.device)
        coords_all = coords.unsqueeze(0).expand(num_heads, -1, -1).reshape(-1, coords.shape[-1])
        if base_offsets is None:
            anchors = coords_all
        else:
            if base_offsets.shape != coords.shape:
                raise ValueError(
                    f"base_offsets must match voxel coords, got {tuple(base_offsets.shape)} vs {tuple(coords.shape)}"
                )
            offsets_all = (
                base_offsets.to(device=feats.device, dtype=feats.dtype)
                .unsqueeze(0)
                .expand(num_heads, -1, -1)
                .reshape(-1, coords.shape[-1])
            )
            anchors = coords_all.to(dtype=feats.dtype) + offsets_all
        final_coords = self.compose_xyz(anchors, geo_feats)
        final_scale = self.compose_scale(coords_all, geo_feats)
        opacity_logits = (
            self.opacity_logits_from_raw(
                feats, num_heads=num_heads, channels_per_head=channels_per_head
            )
            .transpose(0, 1)
            .reshape(-1, 1)
        )
        if sh_rest_channels == 0:
            sh_rest = feats.new_empty((head_feats.shape[0], 0))
        elif sh_feats is None:
            sh_rest = torch.zeros(
                (head_feats.shape[0], sh_rest_channels), dtype=feats.dtype, device=feats.device
            )
        else:
            sh_rest = (
                sh_feats.reshape(num_voxels, num_heads, sh_rest_channels)
                .permute(1, 0, 2)
                .reshape(-1, sh_rest_channels)
            )
        geo_feats_mod = torch.cat([opacity_logits, final_scale, geo_feats[:, 4:8]], dim=1)
        pred_feats = torch.cat([texture_feats, sh_rest, geo_feats_mod], dim=1)
        return (pred_feats, final_coords)

import math

import torch
import torch.nn.functional as F


class CameraUtils:
    """统一整理视锥平面与渲染图像所使用的相机参数。

    内参统一使用 ``[fx, fy, cx, cy]`` 格式；位姿统一使用 camera-to-world
    的 4×4 矩阵。该类只处理 shape、广播和分辨率缩放，不修改相机坐标系。
    """

    def __init__(self, *, plane_w=None, plane_h=None, image_w=None, image_h=None):
        """记录 plane 和 image 的分辨率。

        Args:
            plane_w: frustum voxel plane 的宽度，也是 plane intrinsic 所在宽度。
            plane_h: frustum voxel plane 的高度，也是 plane intrinsic 所在高度。
            image_w: 输入图像及渲染目标图像的宽度。
            image_h: 输入图像及渲染目标图像的高度。

        这些分辨率用于把 plane intrinsic 等比例缩放为 image intrinsic。
        """
        self.plane_w = None
        self.plane_h = None
        self.image_w = None
        self.image_h = None
        sizes = (plane_w, plane_h, image_w, image_h)
        if any(size is not None for size in sizes):
            if not all(size is not None for size in sizes):
                raise ValueError("plane/image spatial sizes must be configured together")
            self.configure_spatial_size(
                plane_w=plane_w,
                plane_h=plane_h,
                image_w=image_w,
                image_h=image_h,
            )

    def configure_spatial_size(self, *, plane_w, plane_h, image_w, image_h):
        """Set the scene plane/image sizes required for intrinsic scaling."""
        self.plane_w = int(plane_w)
        self.plane_h = int(plane_h)
        self.image_w = int(image_w)
        self.image_h = int(image_h)
        for name in ("plane_w", "plane_h", "image_w", "image_h"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive, got {getattr(self, name)}")

    def intrinsics_as_tensor(self, intrinsic, batch_size, device=None):
        """把 batch 级相机内参统一整理为 ``[B, 4]`` float32 tensor。

        Args:
            intrinsic: 内参，支持 ``[4]``、``[1,4]``、``[B,4]``，以及长度
                为 ``B*4`` 的一维数据。每行格式为 ``[fx, fy, cx, cy]``。
            batch_size: batch 数量 B。
            device: 输出 tensor 所在设备。

        Returns:
            定义在 frustum plane 分辨率上的 ``[B,4]`` 内参。

        单套 ``[4]`` 或 ``[1,4]`` 内参会广播给整个 batch。
        """
        if intrinsic is None:
            raise RuntimeError("frustum intrinsic is required")
        out = (
            intrinsic
            if torch.is_tensor(intrinsic)
            else torch.tensor(intrinsic, dtype=torch.float32)
        )
        out = out.to(device=device, dtype=torch.float32)
        if out.ndim == 1:
            if out.numel() == 4:
                out = out.view(1, 4).expand(batch_size, -1)
            elif out.numel() == batch_size * 4:
                out = out.view(batch_size, 4)
            else:
                raise RuntimeError(
                    f"Unexpected intrinsic length {out.numel()} for batch size {batch_size}"
                )
        elif out.ndim == 2 and out.shape[-1] == 4:
            if out.shape[0] == 1 and batch_size > 1:
                out = out.expand(batch_size, -1)
            elif out.shape[0] != batch_size:
                raise RuntimeError(
                    f"Unexpected intrinsic shape {tuple(out.shape)} for batch size {batch_size}"
                )
        else:
            raise RuntimeError(f"Unexpected intrinsic shape {tuple(out.shape)}")
        return out

    def resolve_image_intrinsics(
        self,
        frustum_intrinsic,
        batch_size,
        view_count,
        *,
        device=None,
        image_intrinsic=None,
        frustum_intrinsics=None,
    ):
        """得到每个 batch、每个 view 在图像分辨率上的内参。

        默认将 plane intrinsic 从 ``plane_w×plane_h`` 缩放到
        ``image_w×image_h``，并广播成 ``[B,V,4]``。如果传入
        ``image_intrinsic``，则优先使用显式的图像内参。

        Args:
            frustum_intrinsic: plane 内参，支持 ``intrinsics_as_tensor`` 的输入。
            batch_size: batch 数量 B。
            view_count: 每个样本的视角数量 V。
            device: 输出 tensor 所在设备。
            image_intrinsic: 可选的显式图像内参，可按 batch/view 提供。
            frustum_intrinsics: 可选的已整理 ``[B,4]`` plane 内参，避免重复转换。

        Returns:
            图像分辨率上的内参，shape 为 ``[B,V,4]``。
        """
        if None in (self.plane_w, self.plane_h, self.image_w, self.image_h):
            raise RuntimeError(
                "CameraUtils spatial size is not configured; call configure_spatial_size() first"
            )
        if frustum_intrinsics is None:
            frustum_intrinsics = self.intrinsics_as_tensor(
                frustum_intrinsic,
                batch_size,
                device=device,
            )
        default = self.scale_intrinsics(
            frustum_intrinsics,
            src_w=self.plane_w,
            src_h=self.plane_h,
            dst_w=self.image_w,
            dst_h=self.image_h,
        )
        if torch.is_tensor(image_intrinsic):
            if image_intrinsic.ndim == 3 and view_count == 1 and image_intrinsic.shape[1] != 1:
                image_intrinsic = image_intrinsic[:, :1, :]
        if image_intrinsic is not None:
            return self.view_intrinsics_as_tensor(
                image_intrinsic,
                batch_size,
                view_count,
                device=device,
                default=default,
            )
        return default[:, None, :].expand(batch_size, view_count, 4)

    @staticmethod
    def scale_intrinsics(intrinsics, *, src_w, src_h, dst_w, dst_h):
        """在图像分辨率变化时缩放 pinhole 内参。

        Args:
            intrinsics: ``[B,4]``，每行为 ``[fx, fy, cx, cy]``。
            src_w/src_h: 当前内参所对应的源图像宽高。
            dst_w/dst_h: 目标图像宽高。

        Returns:
            缩放后的新 tensor；不会原地修改输入。

        ``fx/cx`` 按宽度比例缩放，``fy/cy`` 按高度比例缩放。
        """
        out = intrinsics.clone()
        out[:, 0] *= float(dst_w) / float(src_w)
        out[:, 1] *= float(dst_h) / float(src_h)
        out[:, 2] *= float(dst_w) / float(src_w)
        out[:, 3] *= float(dst_h) / float(src_h)
        return out

    @staticmethod
    def view_intrinsics_as_tensor(intrinsic, batch_size, view_count, device=None, default=None):
        """把不同组织形式的 view 内参统一整理为 ``[B,V,4]``。

        Args:
            intrinsic: 支持 ``[4]``、``[B,4]``、``[V,4]``（仅 B=1）、
                ``[B*V,4]`` 或 ``[B,V,4]``。
            batch_size: batch 数量 B。
            view_count: 每个样本的视角数量 V。
            device: 输出 tensor 所在设备。
            default: 当 intrinsic 为 None 时使用的 ``[B,4]`` 默认内参。

        Returns:
            float32 的 ``[B,V,4]`` view 内参。

        一套内参会广播到所有 batch/view；``[B,4]`` 会沿 view 维广播。
        """
        if intrinsic is None:
            if default is None:
                raise RuntimeError("image intrinsic is required when no default is provided")
            return (
                default[:, None, :]
                .expand(batch_size, view_count, 4)
                .to(
                    device=device,
                    dtype=torch.float32,
                )
            )

        out = (
            intrinsic
            if torch.is_tensor(intrinsic)
            else torch.tensor(intrinsic, dtype=torch.float32)
        )
        out = out.to(device=device, dtype=torch.float32)
        if out.ndim == 1:
            if out.numel() == 4:
                out = out.view(1, 1, 4).expand(batch_size, view_count, 4)
            elif out.numel() == batch_size * view_count * 4:
                out = out.view(batch_size, view_count, 4)
            else:
                raise RuntimeError(f"Unexpected view intrinsic length {out.numel()}")
        elif out.ndim == 2 and out.shape[-1] == 4:
            if out.shape[0] == batch_size:
                out = out[:, None, :].expand(batch_size, view_count, 4)
            elif out.shape[0] == view_count and batch_size == 1:
                out = out[None, :, :]
            elif out.shape[0] == batch_size * view_count:
                out = out.view(batch_size, view_count, 4)
            else:
                raise RuntimeError(f"Unexpected view intrinsic shape {tuple(out.shape)}")
        elif out.ndim == 3 and out.shape[-1] == 4:
            if out.shape[:2] != (batch_size, view_count):
                raise RuntimeError(f"Unexpected view intrinsic shape {tuple(out.shape)}")
        else:
            raise RuntimeError(f"Unexpected view intrinsic shape {tuple(out.shape)}")
        return out

    @staticmethod
    def view_poses_as_tensor(c2w, batch_size, view_count, device=None):
        """把 camera-to-world 位姿统一整理为 ``[B,V,4,4]``。

        Args:
            c2w: 支持单个 ``[4,4]``、按 batch 的 ``[B,4,4]``、按 view
                的 ``[V,4,4]``（仅 B=1）、展平的 ``[B*V,4,4]``，或完整
                的 ``[B,V,4,4]``。
            batch_size: batch 数量 B。
            view_count: 每个样本的视角数量 V。
            device: 输出 tensor 所在设备。

        Returns:
            float32 的 ``[B,V,4,4]`` camera-to-world 位姿。

        当 c2w 为 None 时，返回广播后的单位矩阵，表示相机与 frustum
        坐标系重合。该函数不会在 c2w 和 w2c 之间做求逆转换。
        """
        if c2w is None:
            eye = torch.eye(4, dtype=torch.float32, device=device)
            return eye.view(1, 1, 4, 4).expand(batch_size, view_count, 4, 4)

        out = c2w if torch.is_tensor(c2w) else torch.tensor(c2w, dtype=torch.float32)
        out = out.to(device=device, dtype=torch.float32)
        if out.ndim == 2 and out.shape == (4, 4):
            out = out.view(1, 1, 4, 4).expand(batch_size, view_count, 4, 4)
        elif out.ndim == 3 and out.shape[-2:] == (4, 4):
            if out.shape[0] == batch_size:
                out = out[:, None, :, :].expand(batch_size, view_count, 4, 4)
            elif out.shape[0] == view_count and batch_size == 1:
                out = out[None, :, :, :]
            elif out.shape[0] == batch_size * view_count:
                out = out.view(batch_size, view_count, 4, 4)
            else:
                raise RuntimeError(f"Unexpected c2w shape {tuple(out.shape)}")
        elif out.ndim == 4 and out.shape[-2:] == (4, 4):
            if out.shape[:2] != (batch_size, view_count):
                raise RuntimeError(f"Unexpected c2w shape {tuple(out.shape)}")
        else:
            raise RuntimeError(f"Unexpected c2w shape {tuple(out.shape)}")
        return out

    @staticmethod
    def spiral_cameras(
        c2ws,
        base_index,
        frame_count=168,
        *,
        focus_depth_scale=0.6,
        far_scale=0.775,
        near_scale=0.55,
        radius_scale=0.304442124488,
        vertical_radius_ratio=0.159274672571,
        transition_yaw_degrees=5.0,
        transition_pitch_degrees=5.0,
        exit_pitch_degrees=-3.0,
    ):
        """生成此前评测采用的三段式、首尾均为base相机的轨迹。"""
        dtype, device = c2ws.dtype, c2ws.device
        base = c2ws[int(base_index)]
        poses = torch.linalg.inv(base).unsqueeze(0) @ c2ws
        origins = poses[:, :3, 3]
        directions = F.normalize(poses[:, :3, 2], dim=-1)
        base_origin = origins[int(base_index)]
        base_forward = directions[int(base_index)]
        identity = torch.eye(3, dtype=dtype, device=device)
        projectors = identity.unsqueeze(0) - directions[:, :, None] * directions[:, None, :]
        relative_origins = origins - base_origin
        denominator = torch.einsum("i,nij,j->", base_forward, projectors, base_forward)
        numerator = torch.einsum("i,nij,nj->", base_forward, projectors, relative_origins)
        raw_depth = numerator / denominator.clamp_min(torch.finfo(dtype).eps)
        if not bool(torch.isfinite(raw_depth)) or float(raw_depth) <= 0.0:
            positive_depths = origins[:, 2][origins[:, 2] > 0]
            raw_depth = (
                positive_depths.median()
                if positive_depths.numel()
                else torch.tensor(1.0, dtype=dtype, device=device)
            )
        focus_depth = raw_depth * float(focus_depth_scale)
        focus = base_origin + focus_depth * base_forward

        progress = torch.linspace(0.0, 1.0, frame_count, device=device, dtype=dtype)
        lateral_radius = focus_depth * float(radius_scale)
        vertical_radius = lateral_radius * float(vertical_radius_ratio)
        axial_scale = torch.empty_like(progress)
        horizontal_offset = torch.zeros_like(progress)
        vertical_offset = torch.zeros_like(progress)

        enter = progress < 0.2
        spiral = (progress >= 0.2) & (progress <= 0.8)
        leave = progress > 0.8
        enter_t = (progress[enter] / 0.2).clamp(0.0, 1.0)
        leave_t = ((progress[leave] - 0.8) / 0.2).clamp(0.0, 1.0)
        enter_smooth = 0.5 - 0.5 * torch.cos(math.pi * enter_t)
        leave_smooth = 0.5 - 0.5 * torch.cos(math.pi * leave_t)
        axial_scale[enter] = 1.0 + (far_scale - 1.0) * enter_smooth
        axial_scale[leave] = far_scale + (1.0 - far_scale) * leave_smooth

        join_tangent = 2.0 * math.pi * (0.2 / 0.6) * lateral_radius
        max_yaw = math.radians(float(transition_yaw_degrees))
        transition_power = None
        for power in range(2, 17):
            enter_shape = -enter_t.pow(power) * (1.0 - enter_t)
            leave_shape = leave_t * (1.0 - leave_t).pow(power)
            ratios = torch.cat(
                [
                    (join_tangent * enter_shape).abs()
                    / (focus_depth * axial_scale[enter]).clamp_min(torch.finfo(dtype).eps),
                    (join_tangent * leave_shape).abs()
                    / (focus_depth * axial_scale[leave]).clamp_min(torch.finfo(dtype).eps),
                ]
            )
            if float(torch.atan(ratios.max())) <= max_yaw + 1e-7:
                transition_power = power
                break
        if transition_power is None:
            raise RuntimeError("Cannot satisfy transition yaw bound with power <= 16")
        horizontal_offset[enter] = join_tangent * enter_shape
        horizontal_offset[leave] = join_tangent * leave_shape
        transition_pitch = math.radians(float(transition_pitch_degrees))
        vertical_offset[enter] = -(
            focus_depth
            * axial_scale[enter]
            * torch.tan(transition_pitch * torch.sin(math.pi * enter_t).square())
        )
        exit_pitch = math.radians(float(exit_pitch_degrees))
        vertical_offset[leave] = -(
            focus_depth
            * axial_scale[leave]
            * torch.tan(exit_pitch * torch.sin(math.pi * leave_t).square())
        )

        spiral_t = ((progress[spiral] - 0.2) / 0.6).clamp(0.0, 1.0)
        theta = 2.0 * math.pi * spiral_t
        axial_scale[spiral] = (
            far_scale + (near_scale - far_scale) * torch.sin(math.pi * spiral_t).square()
        )
        horizontal_offset[spiral] = lateral_radius * torch.sin(theta)
        vertical_offset[spiral] = -vertical_radius * (1.0 - torch.cos(theta))

        base_right = poses[int(base_index), :3, 0]
        base_down = poses[int(base_index), :3, 1]
        centers = (
            focus[None]
            - (focus_depth * axial_scale)[:, None] * base_forward[None]
            + horizontal_offset[:, None] * base_right[None]
            + vertical_offset[:, None] * base_down[None]
        )
        forward = F.normalize(focus[None] - centers, dim=-1)
        right = F.normalize(torch.cross(base_down.expand_as(forward), forward, dim=-1), dim=-1)
        down = F.normalize(torch.cross(forward, right, dim=-1), dim=-1)
        path = torch.eye(4, dtype=dtype, device=device).repeat(frame_count, 1, 1)
        path[:, :3, 0] = right
        path[:, :3, 1] = down
        path[:, :3, 2] = forward
        path[:, :3, 3] = centers
        return path, {
            "estimated_focus_depth": float(raw_depth.detach().cpu()),
            "scaled_focus_depth": float(focus_depth.detach().cpu()),
            "lateral_radius": float(lateral_radius.detach().cpu()),
            "vertical_radius": float(vertical_radius.detach().cpu()),
            "transition_curve_power": int(transition_power),
        }

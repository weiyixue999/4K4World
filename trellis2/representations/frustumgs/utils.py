import torch


def strip_lowerdiag(L):
    uncertainty = torch.zeros((L.shape[0], 6), dtype=torch.float, device="cuda")

    uncertainty[:, 0] = L[:, 0, 0]
    uncertainty[:, 1] = L[:, 0, 1]
    uncertainty[:, 2] = L[:, 0, 2]
    uncertainty[:, 3] = L[:, 1, 1]
    uncertainty[:, 4] = L[:, 1, 2]
    uncertainty[:, 5] = L[:, 2, 2]
    return uncertainty


def strip_symmetric(sym):
    return strip_lowerdiag(sym)


def build_rotation(r):
    norm = torch.linalg.vector_norm(r, dim=-1).clamp_min(torch.finfo(r.dtype).eps)

    q = r / norm[:, None]

    R = torch.zeros((q.size(0), 3, 3), device=q.device, dtype=q.dtype)

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - r * z)
    R[:, 0, 2] = 2 * (x * z + r * y)
    R[:, 1, 0] = 2 * (x * y + r * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - r * x)
    R[:, 2, 0] = 2 * (x * z - r * y)
    R[:, 2, 1] = 2 * (y * z + r * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def build_scaling_rotation(s, r):
    L = torch.zeros((s.shape[0], 3, 3), dtype=s.dtype, device=s.device)
    R = build_rotation(r)

    L[:, 0, 0] = s[:, 0]
    L[:, 1, 1] = s[:, 1]
    L[:, 2, 2] = s[:, 2]

    L = R @ L
    return L


def inverse_sigmoid(x):
    return torch.log(x / (1 - x))


class PlaneSampler:
    def __init__(self, near_disp, far_disp):
        self.near = near_disp
        self.far = far_disp

    # @staticmethod
    # def linear_increasing_depth_delta_given_farplane(near=1.0, far=10.0, num_planes=320, delta_M=0.04):
    #     num_gaps = num_planes - 1
    #     total = far - near
    #     # 反解 delta_1
    #     delta_1 = 2 * total / num_gaps - delta_M
    #     if delta_1 <= 0:
    #         raise ValueError(
    #             f"Invalid delta_M={delta_M:.6f}, "
    #             f"must satisfy delta_M < {2*total/num_gaps:.6f}"
    #         )
    #     if delta_1>delta_M:
    #         raise ValueError(
    #             f"Invalid delta_M={delta_M:.6f},"
    #             f"must satisfy delta_M>{total/num_gaps}"
    #         )
    #     # 同下面函数一致
    #     gaps = torch.linspace(delta_1, delta_M, num_gaps)
    #     positions = torch.zeros(num_planes)
    #     positions[0] = near
    #     positions[1:] = near + torch.cumsum(gaps, dim=0)
    #     return positions

    @staticmethod
    def linear_increasing_depth_delta_given_farplane(
        near=1.0, far=15.0, num_planes=320, delta_M=0.04
    ):
        if delta_M != 0:
            num_gaps = num_planes - 1
            total = far - near
            # 反解 delta_1
            delta_1 = 2 * total / num_gaps - delta_M
            if delta_1 <= 0:
                raise ValueError(
                    f"Invalid delta_M={delta_M:.6f}, "
                    f"must satisfy delta_M < {2 * total / num_gaps:.6f}"
                )
            if delta_1 > delta_M:
                raise ValueError(
                    f"Invalid delta_M={delta_M:.6f},must satisfy delta_M>{total / num_gaps}"
                )
            # 同下面函数一致
            gaps = torch.linspace(delta_1, delta_M, num_gaps)
            positions = torch.zeros(num_planes)
            positions[0] = near
            positions[1:] = near + torch.cumsum(gaps, dim=0)
            return positions
        else:
            num_gaps = num_planes - 1
            total = far - near
            delta_M = total / num_gaps
            delta_1 = delta_M

            gaps = torch.linspace(delta_1, delta_M, num_gaps)
            positions = torch.zeros(num_planes)
            positions[0] = near
            positions[1:] = near + torch.cumsum(gaps, dim=0)
            return positions

    @staticmethod
    def linear_increasing_depth_delta_given_delta(delta_1, delta_N, num_planes):
        num_gaps = num_planes - 1
        gaps = torch.linspace(delta_1, delta_N, num_gaps)  # [250]
        positions = torch.zeros(num_planes)
        positions[0] = 1.0
        positions[1:] = 1.0 + torch.cumsum(gaps, dim=0)
        return positions

    @staticmethod
    def linear_increasing_disp_delta(p1, p2, num_planes):
        disp_1 = 1 / p1
        disp_2 = 1 / p2
        disparities = torch.linspace(disp_2, disp_1, num_planes)  # disparity 由小到大
        return disparities

    @staticmethod
    def pixel_footprint_depths(
        near,
        num_planes,
        fx_pixel,
        fy_pixel,
        *,
        device=None,
        dtype=torch.float32,
    ):
        """Generate planes whose depth gap matches one projected pixel.

        ``fx_pixel`` and ``fy_pixel`` are focal lengths measured in pixels at
        the frustum-plane resolution.  At depth ``z``, one plane pixel spans
        ``z / fx_pixel`` horizontally and ``z / fy_pixel`` vertically.  The
        geometric mean of those two footprints defines the next depth gap::

            delta_z = z / sqrt(fx_pixel * fy_pixel)
            z[i + 1] = z[i] + delta_z

        Consequently the requested plane count is fixed while the last/far
        depth is induced by the current scene intrinsic rather than forced to
        a configured ``far_scale``.

        Returns:
            Increasing depth tensor with shape ``[num_planes]``.
        """
        near = torch.as_tensor(near, device=device, dtype=dtype)
        fx_pixel = torch.as_tensor(fx_pixel, device=near.device, dtype=dtype)
        fy_pixel = torch.as_tensor(fy_pixel, device=near.device, dtype=dtype)
        if near.numel() != 1 or fx_pixel.numel() != 1 or fy_pixel.numel() != 1:
            raise ValueError("near, fx_pixel and fy_pixel must be scalar values")
        if int(num_planes) < 1:
            raise ValueError("num_planes must be positive")
        if near.item() <= 0 or fx_pixel.item() <= 0 or fy_pixel.item() <= 0:
            raise ValueError("near, fx_pixel and fy_pixel must be positive")

        relative_gap = torch.rsqrt(fx_pixel * fy_pixel)
        indices = torch.arange(int(num_planes), device=near.device, dtype=dtype)
        return near * torch.exp(indices * torch.log1p(relative_gap))

    @staticmethod
    def hybrid_increasing(near, far, change_depth, n1, n2, delta_M=0.04):
        depth_list1 = PlaneSampler.linear_increasing_depth_delta_given_farplane(
            near=near, far=change_depth, num_planes=n1, delta_M=delta_M
        )
        n_dis = int((1 / near - 1 / far) / (1 / change_depth - 1 / far) * n2)
        disparty_list1 = PlaneSampler.linear_increasing_disp_delta(near, far, n_dis)
        depth_list2 = torch.flip(1 / disparty_list1, dims=[0])
        depth_list = torch.cat([depth_list1, depth_list2[-n2:]], dim=0)
        # TODO: 为了适配原本的代码，这里需要处理成主代码的格式
        disparty_low2high = torch.flip(1 / depth_list, dims=[0])
        return disparty_low2high


# a = PlaneSampler.hybrid_increasing(1,500,15,320,64)

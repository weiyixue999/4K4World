import torch
import math
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from torch import nn
import numpy as np
import cv2
from trellis2.representations.frustumgs import FGModel
from torchvision.utils import save_image
try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False


class Camera(nn.Module):
    @staticmethod
    def getProjectionMatrix(znear, zfar, fovX, fovY):
        tanHalfFovY = math.tan((fovY / 2))
        tanHalfFovX = math.tan((fovX / 2))

        top = tanHalfFovY * znear
        bottom = -top
        right = tanHalfFovX * znear
        left = -right

        P = torch.zeros(4, 4)
        z_sign = 1.0

        P[0, 0] = 2.0 * znear / (right - left)
        P[1, 1] = 2.0 * znear / (top - bottom)
        P[0, 2] = (right + left) / (right - left)
        P[1, 2] = (top + bottom) / (top - bottom)
        P[3, 2] = z_sign
        P[2, 2] = z_sign * zfar / (zfar - znear)
        P[2, 3] = -(zfar * znear) / (zfar - znear)
        return P

    @staticmethod
    def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
        # 3dgs代码稀烂，读取colmap的时候加了个transpose，这里有transpose回来，所以这里的R是c2w t是colmap原始得到的w2c
        Rt = np.zeros((4, 4))
        Rt[:3, :3] = R.transpose() # R:c2w转换为了w2c
        Rt[:3, 3] = t # w2c
        Rt[3, 3] = 1.0

        C2W = np.linalg.inv(Rt)  #c
        cam_center = C2W[:3, 3]
        cam_center = (cam_center + translate) * scale
        C2W[:3, 3] = cam_center
        Rt = np.linalg.inv(C2W) 
        return np.float32(Rt)

    def __init__(self, R, T, FoVx, FoVy, image_width=960,image_height=540,
                 trans=np.array([0.0, 0.0, 0.0]), scale=1.0
                 ):
        super(Camera, self).__init__()

        self.R = R # c2w
        self.T = T # w2c
        self.FoVx = FoVx
        self.FoVy = FoVy

        self.data_device = torch.device("cuda")
        self.image_width = image_width
        self.image_height = image_height

        self.zfar = 500.0
        self.znear = 0.01

        self.trans = trans
        self.scale = scale

        self.world_view_transform = torch.tensor(Camera.getWorld2View2(R, T, trans, scale)).transpose(0, 1).cuda()
        self.projection_matrix = Camera.getProjectionMatrix(znear=self.znear, zfar=self.zfar, fovX=self.FoVx, fovY=self.FoVy).transpose(0,1).cuda()
        self.full_proj_transform = (self.world_view_transform.unsqueeze(0).bmm(self.projection_matrix.unsqueeze(0))).squeeze(0)
        self.camera_center = self.world_view_transform.inverse()[3, :3]
    

class GaussianRender:

    @staticmethod
    def focal2fov(focal):
        return 2*math.atan(1/(2*focal))
    @staticmethod
    def construct_viewpoint(fx_norm,fy_norm,R_c2w = np.eye(3),T_c2w = np.zeros(3),image_width=960//2,image_height=540//2):
        T_w2c = -R_c2w.T@T_c2w
        fovx =  GaussianRender.focal2fov(torch.tensor(fx_norm)) 
        fovy = GaussianRender.focal2fov(torch.tensor(fy_norm))
        return Camera(R=R_c2w, T=T_w2c, FoVx=fovx, FoVy=fovy,image_width=image_width,image_height=image_height)
    @staticmethod
    def render(
        viewpoint_camera,
        pc,
        scaling_modifier=1,
        separate_sh=SPARSE_ADAM_AVAILABLE,
        colors_precomp=None,
    ):
        """
        Render the scene. 
        
        Background tensor (bg_color) must be on GPU!
        """
        bg_color = [0, 0, 0] #if dataset.white_background else [0, 0, 0]
        background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
        # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
        screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
        try:
            screenspace_points.retain_grad()
        except:
            pass

        # Set up rasterization configuration
        tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
        tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

        raster_settings = GaussianRasterizationSettings(
            image_height=int(viewpoint_camera.image_height),
            image_width=int(viewpoint_camera.image_width),
            tanfovx=tanfovx,
            tanfovy=tanfovy,
            bg=background,
            scale_modifier=scaling_modifier,
            viewmatrix=viewpoint_camera.world_view_transform,
            projmatrix=viewpoint_camera.full_proj_transform,
            sh_degree=pc.active_sh_degree,
            campos=viewpoint_camera.camera_center,
            prefiltered=False,
            antialiasing=False,
            debug = False
        )

        rasterizer = GaussianRasterizer(raster_settings=raster_settings)

        means3D = pc.get_xyz
        means2D = screenspace_points
        opacity = pc.get_opacity

        # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
        # scaling / rotation by the rasterizer.

        cov3D_precomp = getattr(pc, "get_covariance_precomp", None)
        if cov3D_precomp is None:
            scales = pc.get_scaling
            rotations = pc.get_rotation
        else:
            # Precomputed covariance bypasses the rasterizer's scale/rotation
            # composition, so apply the requested scale modifier explicitly.
            cov3D_precomp = cov3D_precomp * (scaling_modifier ** 2)
            scales = None
            rotations = None
        

        # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
        # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
        shs = None
        # The default path remains byte-for-byte equivalent: callers that do
        # not provide colors_precomp still pass DC/SH to the CUDA rasterizer.
        # Optional view-dependent branches can instead evaluate color for the
        # current camera in PyTorch and provide a differentiable [N,3] tensor.
        if colors_precomp is not None:
            if colors_precomp.shape != (means3D.shape[0], 3):
                raise RuntimeError(
                    "colors_precomp must be [num_gaussians,3], got "
                    f"{tuple(colors_precomp.shape)} for {means3D.shape[0]} Gaussians"
                )
            colors_precomp = colors_precomp.to(
                device=means3D.device, dtype=means3D.dtype
            )
            dc = None
        elif separate_sh:
            dc, shs = pc.get_features_dc, pc.get_features_rest
        else:
            shs = pc.get_features


        # Rasterize visible Gaussians to image, obtain their radii (on screen). 
        if colors_precomp is not None:
            rendered_image, radii, depth_image = rasterizer(
                means3D=means3D,
                means2D=means2D,
                shs=None,
                colors_precomp=colors_precomp,
                opacities=opacity,
                scales=scales,
                rotations=rotations,
                cov3D_precomp=cov3D_precomp,
            )
        elif separate_sh:
            rendered_image, radii, depth_image = rasterizer(
                means3D = means3D,
                means2D = means2D,
                dc = dc,
                shs = shs,
                colors_precomp = colors_precomp,
                opacities = opacity,
                scales = scales,
                rotations = rotations,
                cov3D_precomp = cov3D_precomp)
        else:
            rendered_image, radii, depth_image = rasterizer(
                means3D = means3D,
                means2D = means2D,
                shs = shs,
                colors_precomp = colors_precomp,
                opacities = opacity,
                scales = scales,
                rotations = rotations,
                cov3D_precomp = cov3D_precomp)
        
        rendered_image = rendered_image.clamp(0, 1)
        out = {
            "render": rendered_image,
            "viewspace_points": screenspace_points,
            "visibility_filter" : (radii > 0).nonzero(),
            "radii": radii,
            "depth" : depth_image
            }
        return out
"""Depth Anything 3 在线深度接口。

DA3 的代码、权重加载、相机协议转换和工作分辨率均封装在这里。
Dataset 只传入 RGB、归一化内参和 OpenCV c2w，并接收统一的
``[V,H,W]`` 深度与置信度。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


PROJECT_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_REPO_ROOT = PROJECT_ROOT / "third_party" / "depth_anything_3"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "third_party" / "weights" / "da3" / "DA3-LARGE-1.1"


class DA3DepthProvider:
    """使用给定相机位姿运行 pose-conditioned DA3。

    DA3 接收 OpenCV world-to-camera 外参。官方 API 会在
    ``align_to_input_ext_scale=True`` 时把深度对齐到输入 pose 的尺度，
    因而这里不会再次缩放 Dataset 的相机平移。

    Dataset 已完成视野裁剪。默认工作长边为 630：1.875 比例的 RGB
    在 DA3 内部缩放为 630×336，两边均能被 patch size 14 整除。
    官方输入处理器同步缩放像素内参；此处将预测的深度/置信度恢复
    到调用方 RGB 尺寸。不会改动 GT、磁盘 mask 或深度的数值尺度。
    """

    def __init__(
        self,
        *,
        repo_root: str | Path = DEFAULT_REPO_ROOT,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        device: str = "cuda",
        num_views: int = 8,
        process_res: int = 630,
        process_res_method: str = "upper_bound_resize",
    ):
        self.repo_root = Path(repo_root).expanduser().resolve()
        self.checkpoint = Path(checkpoint).expanduser().resolve()
        self.device = torch.device(device)
        self.num_views = int(num_views)
        self.process_res = int(process_res)
        self.process_res_method = str(process_res_method)
        self.model = None
        if self.num_views < 1:
            raise ValueError("DA3 num_views must be positive")
        if self.process_res <= 0:
            raise ValueError("DA3 process_res must be positive")

    def _load_model(self):
        if self.model is not None:
            return self.model
        source_root = self.repo_root / "src"
        if not source_root.is_dir():
            raise FileNotFoundError(f"DA3 source directory not found: {source_root}")
        if not (self.checkpoint / "config.json").is_file():
            raise FileNotFoundError(f"DA3 config not found: {self.checkpoint / 'config.json'}")
        if not (self.checkpoint / "model.safetensors").is_file():
            raise FileNotFoundError(
                f"DA3 checkpoint not found: {self.checkpoint / 'model.safetensors'}"
            )
        if str(source_root) not in sys.path:
            sys.path.insert(0, str(source_root))
        from depth_anything_3.api import DepthAnything3

        model = DepthAnything3.from_pretrained(str(self.checkpoint)).eval().to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        self.model = model
        print(
            f"[DA3DepthProvider] loaded {self.checkpoint}; "
            f"num_views={self.num_views} process_res={self.process_res}",
            flush=True,
        )
        return model

    @staticmethod
    def prepare_inputs(
        images: torch.Tensor,
        normalized_intrinsics: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        """保持 Dataset 的图像几何；DA3 的 resize 只发生在 provider 内部。"""
        if images.ndim != 4 or images.shape[1] != 3:
            raise ValueError(f"images must be [V,3,H,W], got {tuple(images.shape)}")
        intrinsics = np.asarray(normalized_intrinsics, dtype=np.float32)
        if intrinsics.shape != (int(images.shape[0]), 3, 3):
            raise ValueError(
                f"normalized_intrinsics must be [{len(images)},3,3], got {intrinsics.shape}"
            )
        return images.contiguous(), np.ascontiguousarray(intrinsics)

    @classmethod
    def prepare_supervision_inputs(
        cls,
        images: torch.Tensor,
        normalized_intrinsics: np.ndarray,
    ) -> tuple[torch.Tensor, np.ndarray]:
        return cls.prepare_inputs(images, normalized_intrinsics)

    @staticmethod
    def _pixel_intrinsics(
        normalized_intrinsics: np.ndarray,
        height: int,
        width: int,
    ) -> np.ndarray:
        intrinsics = np.zeros_like(normalized_intrinsics, dtype=np.float32)
        intrinsics[:, 0, 0] = normalized_intrinsics[:, 0, 0] * width
        intrinsics[:, 1, 1] = normalized_intrinsics[:, 1, 1] * height
        intrinsics[:, 0, 2] = normalized_intrinsics[:, 0, 2] * width
        intrinsics[:, 1, 2] = normalized_intrinsics[:, 1, 2] * height
        intrinsics[:, 2, 2] = 1.0
        return np.ascontiguousarray(intrinsics)

    @staticmethod
    def _w2c(c2ws: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.linalg.inv(c2ws), dtype=np.float32)

    @torch.inference_mode()
    def __call__(
        self,
        images: torch.Tensor,
        normalized_intrinsics: np.ndarray,
        c2ws: np.ndarray,
        *,
        base_index: int = 0,
        inputs_prepared: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        del base_index  # DA3 同时使用全部输入位姿，不需要指定参考帧。
        if not inputs_prepared:
            images, normalized_intrinsics = self.prepare_inputs(
                images.float(), normalized_intrinsics
            )
        views, _, output_h, output_w = images.shape
        # 固定评测清单可能少于训练时的目标视图数；DA3 原生支持可变视图数。
        c2ws = np.asarray(c2ws, dtype=np.float32)
        if c2ws.shape != (int(views), 4, 4):
            raise ValueError(f"c2ws must be [{views},4,4], got {c2ws.shape}")

        # Supply K on the caller's RGB canvas. DA3's input processor performs
        # the working-resolution resize and scales K with that same transform.
        pixel_intrinsics = self._pixel_intrinsics(
            np.asarray(normalized_intrinsics, dtype=np.float32), output_h, output_w
        )
        # 官方 API 接收 HWC RGB；uint8 可避免额外的数值范围歧义。
        input_images = [
            np.ascontiguousarray(
                image.detach().cpu().permute(1, 2, 0).clamp(0, 1).mul(255).byte().numpy()
            )
            for image in images
        ]
        prediction = self._load_model().inference(
            input_images,
            extrinsics=self._w2c(c2ws),
            intrinsics=pixel_intrinsics,
            align_to_input_ext_scale=True,
            process_res=self.process_res,
            process_res_method=self.process_res_method,
        )

        depth = torch.from_numpy(np.asarray(prediction.depth, dtype=np.float32))
        confidence_array = prediction.conf
        confidence = (
            torch.ones_like(depth)
            if confidence_array is None
            else torch.from_numpy(np.asarray(confidence_array, dtype=np.float32))
        )
        if confidence_array is not None:
            # DA3 的 expp1 confidence 位于 [1,+inf)；映射到现有 point-feature
            # 所使用的 [0,1) 置信度协议，同时保持其单调排序。
            confidence = 1.0 - confidence.clamp_min(1.0).reciprocal()
        da3_h, da3_w = map(int, depth.shape[-2:])
        if (da3_h, da3_w) != (output_h, output_w):
            # Resize the sampling grid only; metric depth values do not scale
            # with image resolution. Extrinsics have already set their units.
            depth = F.interpolate(
                depth[:, None],
                size=(output_h, output_w),
                mode="bilinear",
                align_corners=False,
            )[:, 0]
            confidence = F.interpolate(
                confidence[:, None],
                size=(output_h, output_w),
                mode="bilinear",
                align_corners=False,
            )[:, 0]

        valid = torch.isfinite(depth) & (depth > 0) & torch.isfinite(confidence)
        depth = torch.where(valid, depth, torch.full_like(depth, -1.0))
        confidence = torch.where(valid, confidence.clamp_min(0), torch.zeros_like(confidence))
        return (
            depth.numpy().astype(np.float32, copy=False),
            confidence.numpy().astype(np.float32, copy=False),
            {
                "input_size": [da3_h, da3_w],
                "output_size": [output_h, output_w],
                "aligned_to_input_pose_scale": True,
            },
        )

"""Camera interpolation for visualization."""

import numpy as np
import torch
from scipy.spatial.transform import Rotation, Slerp


def interpolate_poses(poses, frames):
    cameras = poses.detach().float().cpu().numpy()
    times = np.arange(len(cameras))
    samples = np.linspace(0, len(cameras) - 1, frames)
    rotations = Slerp(times, Rotation.from_matrix(cameras[:, :3, :3]))(samples).as_matrix()
    result = np.broadcast_to(np.eye(4), (frames, 4, 4)).copy()
    result[:, :3, :3] = rotations
    for axis in range(3):
        result[:, axis, 3] = np.interp(samples, times, cameras[:, axis, 3])
    return torch.as_tensor(result, device=poses.device, dtype=poses.dtype)

"""Regression checks for fixed-cell frustum expansion and trajectory sampling."""
import importlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

extent = importlib.import_module('4k4World.utils.frustum_extent')
geometry = importlib.import_module('4k4World.representations.frustumgs.voxel_geometry')
fg = importlib.import_module('4k4World.representations.frustumgs.frustumgs')
Pipeline = importlib.import_module('4k4World.pipeline.frustum.reconstruction').ReconstructionPipeline
Camera = importlib.import_module('4k4World.pipeline.camera_utils').CameraUtils
build_points = importlib.import_module('4k4World.datasets.frustumGS.dataset_utils').build_dense_world_points


class ExpansionTest(unittest.TestCase):
    def pipeline(self, factor):
        p = Pipeline.__new__(Pipeline)
        p.frustum_plane_resolution = 'full'
        p.expand_FoV = factor
        p.fg_model = fg.FGModel(plane_h=512, plane_w=960, num_plane=402,
                               first_level_num_plane=384, first_level_scale=10, far_scale=75)
        p.fg_model.planes_depth = p.fg_model.planes_depth.cpu()
        p.composer = fg.FG_Composer(p.fg_model)
        p.camera_utils = Camera()
        p.cnn_feature_backend = Mock()
        p.dino_feature_backend = Mock()
        p.image_2k_backends = (Mock(), Mock())
        p._set_scene_spatial_size(torch.empty(1, 1, 3, 512, 960), torch.empty(1, 1, 3, 1024, 1920))
        return p

    def test_original_centers_depths_and_rotated_covariance_are_preserved(self):
        base, expanded = self.pipeline(1.0), self.pipeline(1.5)
        self.assertEqual((expanded.plane_w, expanded.plane_h), (1440, 768))
        k = torch.tensor([[[700., 680., 451., 279.]]])  # off-center principal point
        kb = base._plane_intrinsics(k, torch.tensor([0]))[0]
        ke = expanded._plane_intrinsics(k, torch.tensor([0]))[0]
        torch.testing.assert_close(ke, kb + torch.tensor([0, 0, 240, 128]))
        coords = torch.tensor([[3., 10., 22.], [100., 200., 600.]])
        shifted = coords + torch.tensor([0., 128., 240.])
        outputs = []
        for p, intrinsic, cells in [(base, kb, coords), (expanded, ke, shifted)]:
            m = p.fg_model
            m.set_scene_plane_geometry(intrinsic)
            scales = p.composer._base_scale_from_frustum_cell(cells, torch.zeros(2, 11))
            features = torch.zeros(2, 56)
            features[:, 49:52] = (scales * torch.tensor([1., 2., 3.])).log()
            features[:, 52:56] = torch.tensor([.8, .1, .3, .2])
            m.load_planes2gs(features, cells, sh_degree=3, scales_are_ndc=True)
            outputs.append((m.get_xyz, m._covariance_precomp, m.planes_depth))
        for a, b in zip(*outputs):
            torch.testing.assert_close(a, b)

    def test_voxel_membership_extends_without_rescaling(self):
        b = SimpleNamespace(plane_w=960, plane_h=512, num_plane=3)
        e = SimpleNamespace(plane_w=1440, plane_h=768, num_plane=3)
        kb = torch.tensor([[1., 0., .5], [0., 1., .5], [0., 0., 1.]])
        ke = torch.tensor([[960/1440, 0., .5], [0., 512/768, .5], [0., 0., 1.]])
        points = torch.tensor([[0., 0., 2.], [.4, -.2, 2.], [1.2, 0., 2.], [3., 0., 2.]])
        depths = torch.tensor([1., 2., 3.])
        cb, mb = geometry.points_to_voxels(points, kb, depths, b)
        ce, me = geometry.points_to_voxels(points, ke, depths, e)
        self.assertEqual(mb.tolist(), [True, True, False, False])
        self.assertEqual(me.tolist(), [True, True, True, False])
        torch.testing.assert_close(ce[:2], cb + torch.tensor([0, 128, 240], dtype=torch.int32))

    def test_dataset_retains_new_outer_observations(self):
        depths = np.ones((1, 1, 3), dtype=np.float32)
        intrinsic = np.array([[2., 1., 0., 0.]], np.float32)
        poses = np.eye(4, dtype=np.float32)[None]
        _, before = build_points(depths, intrinsic, poses, [1., 1., .5, .5])
        points, after = build_points(depths, intrinsic, poses, [1., 1., .5, .5],
                                      bounds=(-.25, 1.25, -.25, 1.25))
        self.assertEqual(before.reshape(-1).tolist(), [True, False, False])
        self.assertEqual(after.reshape(-1).tolist(), [True, True, False])
        np.testing.assert_allclose(points[0, 0, 1], [.5, 0, 1])

    def test_invalid_factors_and_padding(self):
        self.assertEqual(extent.frustum_padding(512, 960, True), (128, 240))
        self.assertEqual(extent.frustum_padding(512, 960, False), (0, 0))
        for value in [0, .9, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                extent.expansion_factor(value)

    def test_trajectory_is_independent_of_frame_count(self):
        poses = torch.eye(4).repeat(3, 1, 1)
        poses[:, 0, 3] = torch.tensor([-.2, 0., .2])
        path, meta = Camera.spiral_cameras(poses, 1, frame_count=120)
        denser, meta2 = Camera.spiral_cameras(poses, 1, frame_count=239)
        torch.testing.assert_close(path, denser[::2], atol=1e-6, rtol=1e-6)
        self.assertEqual(meta, meta2)
        for count in [2, 240, 360]:
            other, info = Camera.spiral_cameras(poses, 1, frame_count=count)
            self.assertEqual(meta, info)
            torch.testing.assert_close(other[[0, -1]], path[[0, -1]])


if __name__ == '__main__':
    unittest.main()

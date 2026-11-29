"""Tests for priority masks and frame changes in three-base reconstruction."""
import importlib
from types import SimpleNamespace
import unittest

import torch
from gsplat.cuda._torch_impl import _eval_sh_bases_fast

merge = importlib.import_module('4k4World.pipeline.multi_base')
FGModel = importlib.import_module('4k4World.representations.frustumgs.frustumgs').FGModel


class MultiBaseTest(unittest.TestCase):
    def test_base_selection(self):
        self.assertEqual(merge.select_bases([20, -30, 0, 40, -10]), (2, 1, 3))
        self.assertEqual(len(set(merge.select_bases([0, 0, 0]))), 3)
        with self.assertRaises(ValueError):
            merge.select_bases([0, 1])

    def test_finite_frustum_and_priority(self):
        points = torch.tensor([[0., 0, 2], [-2., 0, 2], [2., 0, 2],
                               [0., 0, -2], [0., 0, 6], [0., 3, 2]])
        center = torch.eye(4)
        left = center.clone(); left[0, 3] = -2
        k = torch.tensor([2., 2., 1., 1.])
        middle_mask = merge.inside_frustum(points, center, k, 2, 2, 1, 5)
        left_mask = merge.inside_frustum(points, left, k, 2, 2, 1, 5)
        self.assertEqual(middle_mask.tolist(), [True, False, False, False, False, False])
        self.assertEqual((~middle_mask & ~left_mask).tolist(), [False, False, True, True, True, True])

    def test_similarity_preserves_covariance_and_directional_color(self):
        torch.manual_seed(7)
        rotation = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64)).Q
        rotation[:, 0] *= torch.linalg.det(rotation)
        camera = torch.eye(4, dtype=torch.float64)
        camera[:3, :3] = rotation
        camera[:3, 3] = torch.tensor([2, 3, 4])
        xyz = torch.randn(5, 3, dtype=torch.float64)
        a = torch.randn(5, 3, 3, dtype=torch.float64)
        covariance = a @ a.transpose(-1, -2)
        features = torch.randn(5, 16, 3, dtype=torch.float64)
        class Model(SimpleNamespace):
            _covariance6_to_matrix = staticmethod(FGModel._covariance6_to_matrix)
            @property
            def get_features(self):
                return torch.cat([self._features_dc, self._features_rest], dim=1)
        model = Model(_xyz=xyz.clone(), _features_dc=features[:, :1].clone(),
                      _features_rest=features[:, 1:].clone(),
                      _covariance_precomp=covariance[:, [0, 0, 0, 1, 1, 2], [0, 1, 2, 1, 2, 2]])
        merge.transform_gaussians(model, camera, torch.tensor(2.5))
        torch.testing.assert_close(model._xyz, xyz * 2.5 @ rotation.T + camera[:3, 3])
        torch.testing.assert_close(model._covariance6_to_matrix(model._covariance_precomp),
                                   6.25 * (rotation @ covariance @ rotation.T))
        directions = torch.randn(100, 3, dtype=torch.float64)
        directions /= directions.norm(dim=-1, keepdim=True)
        old_color = torch.einsum('dk,nkc->ndc', _eval_sh_bases_fast(16, directions @ rotation), features)
        new_color = torch.einsum('dk,nkc->ndc', _eval_sh_bases_fast(16, directions), model.get_features)
        torch.testing.assert_close(new_color, old_color, rtol=1e-10, atol=1e-10)
        torch.testing.assert_close(model._features_dc, features[:, :1], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()

"""Multi-base caches must be scoped to one scene and preserve sampled features."""
import importlib
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

multi = importlib.import_module('4k4World.pipeline.multi_base')
Sampler = importlib.import_module('4k4World.pipeline.frustum.observations').SourcePointFeatureSampler


class MultiBaseCacheTest(unittest.TestCase):
    def test_feature_reuse_preserves_samples(self):
        class Backend:
            view_chunk_size = 1
            def __init__(self):
                self.feature_model = object()
                self.calls = 0
            def cache_signature(self, images):
                return tuple(images.shape)
            def extract_feature_maps(self, images, device):
                self.calls += 1
                return images * 2
        local, context = Backend(), Backend()
        sampler = Sampler(local_backend=local, context_backend=context)
        images = torch.arange(24).reshape(1, 2, 3, 2, 2).float()
        args = (images, torch.tensor([0, 0]), torch.tensor([0, 1]), torch.zeros(2, 2), local)
        expected = sampler._sample_backend(*args)
        sampler.feature_cache = {}
        first = sampler._sample_backend(*args)
        second = sampler._sample_backend(*args)
        self.assertEqual(local.calls, 4)
        torch.testing.assert_close(first, expected, rtol=0, atol=0)
        torch.testing.assert_close(second, expected, rtol=0, atol=0)

    def test_cache_cleanup_on_success_and_failure(self):
        for failed in (False, True):
            samplers = [SimpleNamespace(feature_cache=None) for _ in range(2)]
            engine = SimpleNamespace(image_2k_sampler=samplers[0], image_4k_sampler=samplers[1], output_resolution='4k')
            dataset = SimpleNamespace(cache_scene_inputs=nullcontext)
            def run(*args):
                for sampler in samplers:
                    self.assertEqual(sampler.feature_cache, {})
                    sampler.feature_cache['scene'] = torch.ones(1)
                if failed:
                    raise RuntimeError('test failure')
                return 'result'
            with patch.object(multi, '_reconstruct_three_bases', side_effect=run):
                if failed:
                    with self.assertRaisesRegex(RuntimeError, 'test failure'):
                        multi.reconstruct_three_bases(engine, dataset, 0, None)
                else:
                    self.assertEqual(multi.reconstruct_three_bases(engine, dataset, 0, None), 'result')
            self.assertTrue(all(s.feature_cache is None for s in samplers))

    def test_shared_depth_follows_camera_scale(self):
        Dataset = importlib.import_module('4k4World.datasets.frustumGS.rgbd').FrustumDepth2Voxel4KDatasetBasic
        dataset = object.__new__(Dataset)
        dataset.depth_source = 'unimatch'
        depth = np.array([[[2., 5.]]], dtype=np.float32)
        confidence, features = np.ones_like(depth), torch.ones(1)
        frames = [{'image_4k_path': 'one.png'}]
        images, intrinsics = torch.ones(1, 3, 2, 2), np.eye(3)[None]
        with patch.object(dataset, '_estimate_depth', return_value=(depth, confidence, features, 1.0)) as estimate:
            with dataset.cache_scene_inputs():
                first = dataset._scene_depth(images, intrinsics, frames, 0, 2.)
                second = dataset._scene_depth(images, intrinsics, frames, 0, 6.)
                np.testing.assert_array_equal(first[0], depth)
                np.testing.assert_array_equal(second[0], depth * 3)
                self.assertIs(first[1], second[1])
                self.assertIs(first[2], second[2])
                self.assertEqual(estimate.call_count, 1)
            self.assertIsNone(dataset._depth_cache)
            self.assertIsNone(dataset._image_cache)

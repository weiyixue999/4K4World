"""CPU regression tests for context-only pose scale selection."""
from importlib import import_module
import unittest

import numpy as np

normalize = import_module(
    '4k4World.datasets.frustumGS.dataset_utils'
).normalize_spherical_pose_scale


def orbit_frames(half_angle):
    frames = []
    for angle in np.radians(np.linspace(-half_angle, half_angle, 5)):
        center = 28 * np.array([np.sin(angle), 0., np.cos(angle)])
        forward = -center / 28
        right = np.cross([0., 1., 0.], forward)
        right /= np.linalg.norm(right)
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = np.stack([right, np.cross(forward, right), forward], axis=1)
        pose[:3, 3] = center
        frames.append(dict(c2w=pose, normalized_intrinsic=np.array([1., 1., .5, .5])))
    return frames


def path_length(frames):
    centers = np.stack([f['c2w'][:3, 3] for f in frames]).astype(np.float64)
    return float(np.linalg.norm(np.diff(centers, axis=0), axis=1).sum())


class PoseNormalizationTest(unittest.TestCase):
    def test_distant_focus_keeps_original_poses(self):
        frames = orbit_frames(2)
        length = path_length(frames)
        self.assertGreater(28 / length, 4)
        before = [f['c2w'].copy() for f in frames]
        scale = normalize(frames)
        self.assertEqual(scale, 1.)
        self.assertEqual(path_length(frames), length)
        for frame, pose in zip(frames, before):
            np.testing.assert_array_equal(frame['c2w'], pose)
            np.testing.assert_array_equal(frame['normalized_intrinsic'], [1., 1., .5, .5])

    def test_path_length_does_not_depend_on_input_order_or_yaw_wrap(self):
        frames = orbit_frames(2)
        frames = [frames[i] for i in [2, 4, 0, 3, 1]]
        before = [f['c2w'].copy() for f in frames]
        self.assertEqual(normalize(frames), 1.)
        for frame, pose in zip(frames, before):
            np.testing.assert_array_equal(frame['c2w'], pose)

    def test_threshold_sides(self):
        for angle, skipped in [(6., True), (8., False)]:
            with self.subTest(angle=angle):
                frames = orbit_frames(angle)
                length = path_length(frames)
                self.assertEqual(28 / length > 4, skipped)
                expected = 1. if skipped else 4.5 / 28
                self.assertAlmostEqual(normalize(frames), expected, places=6)

    def test_normal_orbit_respects_requested_radius(self):
        frames = orbit_frames(30)
        self.assertAlmostEqual(normalize(frames, 3.), 3 / 28, places=7)

    def test_zero_or_tiny_translation_keeps_original_poses(self):
        for factor in [0., 1e-12]:
            with self.subTest(factor=factor):
                frames = orbit_frames(30)
                for frame in frames:
                    frame['c2w'][:3, 3] *= factor
                before = [f['c2w'].copy() for f in frames]
                self.assertEqual(normalize(frames), 1.)
                for frame, pose in zip(frames, before):
                    np.testing.assert_array_equal(frame['c2w'], pose)

    def test_unconstrained_orbit_keeps_existing_skip_behavior(self):
        frames = orbit_frames(30)
        for frame in frames:
            frame['c2w'][:3, :3] = np.eye(3)
        before = [f['c2w'].copy() for f in frames]
        self.assertEqual(normalize(frames), 1.)
        for frame, pose in zip(frames, before):
            np.testing.assert_array_equal(frame['c2w'], pose)

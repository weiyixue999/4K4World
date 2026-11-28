"""CPU checks for reconstruction and rendering camera geometry."""
import importlib
import tempfile
import unittest
from unittest import mock
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from infer import render_camera

Dataset = importlib.import_module(
    "4k4World.datasets.frustumGS.rgbd"
).FrustumDepth2Voxel4KDatasetBasic


class ImageModesTest(unittest.TestCase):
    def test_pyramid_and_intrinsics(self):
        for size in [(384, 720), (720, 384), (512, 512)]:
            for mode in ["crop", "resize"]:
                for include_4k in [False, True]:
                    with self.subTest(size=size, mode=mode, include_4k=include_4k):
                        with tempfile.TemporaryDirectory() as directory:
                            path = Path(directory) / "image.png"
                            Image.new("RGB", size, (40, 80, 120)).save(path)
                            dataset = Dataset(image_mode=mode, include_4k=include_4k)
                            normalized = np.array([1.2, 1.3, .43, .56], np.float32)
                            frame = {"image_4k_path": path, "normalized_intrinsic": normalized.copy()}
                            geometry = dataset._image_geometry(path)
                            low, k, image2, k2, image4, k4 = dataset._load_image_pyramid(frame, geometry)
                            self.assertEqual(tuple(low.shape), (3, 512, 960))
                            self.assertEqual(tuple(image2.shape), (3, 1024, 1920))
                            torch.testing.assert_close(k2, k * 2)
                            if include_4k:
                                self.assertEqual(tuple(image4.shape), (3, 2048, 3840))
                                torch.testing.assert_close(k4, k * 4)
                            else:
                                self.assertIsNone(image4)
                            if mode == "resize":
                                np.testing.assert_allclose(frame["normalized_intrinsic"], normalized)
                            else:
                                sw, sh = size
                                cw, ch = (round(sh * 1.875), sh) if sw / sh >= 1.875 else (sw, round(sw / 1.875))
                                left, top = (sw - cw) // 2, (sh - ch) // 2
                                expected = normalized * [sw / cw, sh / ch, sw / cw, sh / ch]
                                expected[2:] -= [left / cw, top / ch]
                                np.testing.assert_allclose(frame["normalized_intrinsic"], expected, rtol=1e-6)

    def test_crop_is_applied_to_original_pixels(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            image = Image.fromarray(np.random.default_rng(0).integers(0, 256, (301, 401, 3), dtype=np.uint8))
            image.save(path)
            ch = round(401 / 1.875)
            top = (301 - ch) // 2
            cropped = image.crop((0, top, 401, top + ch))
            for include_4k in [False, True]:
                with self.subTest(include_4k=include_4k):
                    dataset = Dataset(image_mode="crop", include_4k=include_4k)
                    frame = dict(image_4k_path=path, normalized_intrinsic=np.array([1., 1., .5, .5], np.float32))
                    low, _, medium, _, high, _ = dataset._load_image_pyramid(frame, dataset._image_geometry(path))
                    expected_low = np.asarray(cropped.resize((960, 512), Image.Resampling.LANCZOS), dtype=np.float32) / 255
                    expected_medium = np.asarray(cropped.resize((1920, 1024), Image.Resampling.LANCZOS))
                    np.testing.assert_array_equal(low.permute(1, 2, 0).numpy(), expected_low)
                    np.testing.assert_array_equal(medium.permute(1, 2, 0).numpy(), expected_medium)
                    if include_4k:
                        expected_high = np.asarray(cropped.resize((3840, 2048), Image.Resampling.LANCZOS))
                        np.testing.assert_array_equal(high.permute(1, 2, 0).numpy(), expected_high)

    def test_orbit_scale_defaults_to_4p5(self):
        normalize = importlib.import_module('4k4World.datasets.frustumGS.dataset_utils').normalize_spherical_pose_scale
        frames = []
        for angle in np.radians([-30., -15., 0., 15., 30.]):
            center = 28 * np.array([np.sin(angle), 0., np.cos(angle)])
            forward = -center / 28
            right = np.cross([0., 1., 0.], forward)
            down = np.cross(forward, right)
            pose = np.eye(4, dtype=np.float32)
            pose[:3, :3] = np.stack([right, down, forward], axis=1)
            pose[:3, 3] = center
            frames.append(dict(c2w=pose, normalized_intrinsic=np.array([1., 1., .5, .5])))
        rotations = [f['c2w'][:3, :3].copy() for f in frames]
        scale = normalize(frames)
        self.assertAlmostEqual(scale, 4.5 / 28, places=7)
        for frame, rotation in zip(frames, rotations):
            self.assertAlmostEqual(float(np.linalg.norm(frame['c2w'][:3, 3])), 4.5, places=5)
            np.testing.assert_array_equal(frame['c2w'][:3, :3], rotation)
            np.testing.assert_array_equal(frame['normalized_intrinsic'], [1., 1., .5, .5])

    def test_render_camera(self):
        original_k = torch.tensor([2800., 2850., 1010., 1900.])
        normalized = original_k / torch.tensor([2048., 3840., 2048., 3840.])
        record = SimpleNamespace(frames=[dict(width=2048, height=3840, normalized_intrinsic=normalized.numpy())])
        for resolution, factor in [("4k", 1), ("2k", .5)]:
            h, w = int(2048 * factor), int(3840 * factor)
            landscape_k = original_k * torch.tensor([3840 / 2048, 2048 / 3840] * 2) * factor
            batch = {
                f"x_{resolution}_ref_image": torch.empty((1, 1, 3, h, w), device="meta"),
                f"x_{resolution}_image_intrinsic": landscape_k[None, None],
                "x_image_intrinsic": landscape_k[None, None] / (4 * factor),
            }
            k, height, width = render_camera(batch, record, 0, resolution, "resize")
            self.assertEqual((height, width), (int(3840 * factor), int(2048 * factor)))
            torch.testing.assert_close(k, original_k * factor)
            k, height, width = render_camera(batch, record, 0, resolution, "crop")
            self.assertEqual((height, width), (h, w))
            torch.testing.assert_close(k, landscape_k)

    def test_mixed_sizes_native_depth_and_rays(self):
        sizes = [(203, 101), (117, 234), (199, 351)]
        for mode in ["crop", "resize"]:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                frames = []
                for index, size in enumerate(sizes):
                    path = Path(directory) / f"{index}.png"
                    Image.new("RGB", size, (50, 90, 150)).save(path)
                    k = np.array([1.2, 1.3, .43, .56], np.float32)
                    frames.append(dict(image_path=path, image_4k_path=path,
                                       normalized_intrinsic=k, c2w=np.eye(4, dtype=np.float32)))
                dataset = Dataset(image_mode=mode, include_4k=False, depth_long_side=64)
                pyramid, (native, native_k, valid, theta) = dataset._load_images(frames, 0)
                self.assertEqual(tuple(pyramid["low"].shape), (3, 3, 512, 960))
                depth_h, depth_w = (512, 960) if mode == "crop" else (32, 64)
                self.assertEqual(tuple(native.shape), (3, 3, depth_h, depth_w))
                if mode == "crop":
                    torch.testing.assert_close(native, pyramid["low"], rtol=0, atol=0)
                    torch.testing.assert_close(theta, torch.eye(2, 3)[None].repeat(3, 1, 1))
                # A camera ray must map to the same native pixel via K or via the crop/resize grid.
                ray = np.array([.02, .03, 1], np.float32)
                for index, frame in enumerate(frames):
                    fx, fy, cx, cy = frame["normalized_intrinsic"]
                    target = torch.tensor([2 * (fx * ray[0] + cx) - 1,
                                           2 * (fy * ray[1] + cy) - 1, 1])
                    mapped = (theta[index] @ target).numpy()
                    projected = native_k[index] @ ray
                    np.testing.assert_allclose(mapped, 2 * projected[:2] - 1, atol=1e-6)
                # Padded pixels and invalid depths must not alter a constant valid depth surface.
                depth = np.full((3, depth_h, depth_w), 2., np.float32)
                confidence = np.ones_like(depth)
                coords = torch.nn.functional.affine_grid(
                    torch.eye(2, 3)[None].expand(3, -1, -1),
                    [3, 1, depth_h // 8, depth_w // 8], align_corners=False
                ).permute(0, 3, 1, 2)
                warped, conf, mv = dataset._warp_depth(depth, confidence, coords, valid, theta, (512, 960))
                self.assertTrue(np.isfinite(warped).all())
                np.testing.assert_allclose(warped[:, 256, 480], 2.)
                self.assertTrue((conf[:, 256, 480] > 0).all())
                self.assertEqual(tuple(mv.shape), (3, 2, 64, 120))
                expected = theta[:, :, :2] @ torch.tensor([1 / 120, 1 / 64]) + theta[:, :, 2]
                torch.testing.assert_close(mv[:, :, 32, 60], expected, atol=1e-5, rtol=1e-5)

    def test_crop_depth_is_aligned_without_warp(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            Image.new("RGB", (401, 301), (40, 80, 120)).save(path)
            dataset = Dataset(image_mode="crop", include_4k=False)
            frames = [dict(image_path=path, image_4k_path=path,
                           normalized_intrinsic=np.array([1.2, 1.3, .5, .5], np.float32),
                           c2w=np.eye(4, dtype=np.float32)) for _ in range(2)]

            def estimate(images, intrinsics, selected, base_index):
                self.assertEqual(tuple(images.shape), (2, 3, 512, 960))
                for index, frame in enumerate(selected):
                    fx, fy, cx, cy = frame["normalized_intrinsic"]
                    np.testing.assert_allclose(intrinsics[index], [[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
                depth = np.full((2, 512, 960), 2., np.float32)
                return depth, np.ones_like(depth), None, 1.

            with mock.patch.object(dataset, "_estimate_depth", side_effect=estimate), \
                 mock.patch.object(dataset, "_warp_depth", side_effect=AssertionError("Crop depth must not be warped")):
                item = dataset.read_instance(
                    {"path": directory},
                    prepared_selection={"context_frames": frames, "context_base_idx": 0},
                )
            self.assertEqual(tuple(item["pcd"].shape), (2, 512, 960, 3))
            self.assertEqual(tuple(item["x_ref_image"].shape), (2, 3, 512, 960))

    def test_invalid_depth_is_not_interpolated_into_valid_pixels(self):
        depth = np.array([[[2., np.nan], [-1., 2.]]], np.float32)
        confidence = np.ones_like(depth)
        valid = torch.ones((1, 1, 2, 2), dtype=torch.bool)
        theta = torch.eye(2, 3)[None]
        warped, conf, _ = Dataset._warp_depth(depth, confidence, None, valid, theta, (4, 4))
        self.assertTrue(np.isfinite(warped).all())
        np.testing.assert_allclose(warped[warped > 0], 2.)
        self.assertTrue((conf[warped < 0] == 0).all())

    def test_opencv_manifest_preserves_camera_axes(self):
        import json
        from scipy.spatial.transform import Rotation
        loader = importlib.import_module("4k4World.datasets.frustumGS.frustum_dataset_infer")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "context").mkdir()
            poses, frames = [], {}
            for index, yaw in enumerate([-20., 0., 20.]):
                Image.new("RGB", (32, 24)).save(root / "context" / f"{index}.png")
                pose = np.eye(4, dtype=np.float32)
                pose[:3, :3] = Rotation.from_euler("y", yaw, degrees=True).as_matrix()
                pose[:3, 3] = [index - 1., .2, .3]
                poses.append(pose)
                frames[f"context/{index}.png"] = dict(
                    width=32, height=24, c2w=pose.tolist(),
                    intrinsics=dict(fx=30, fy=30, cx=16, cy=12),
                )
            manifest = root / "scene.json"
            for convention in [None, "opencv_c2w"]:
                data = dict(frames=frames)
                if convention is not None:
                    data["pose_convention"] = convention
                manifest.write_text(json.dumps(data))
                record = loader._load_record(manifest)
                self.assertEqual(record.base_index, 1)
                np.testing.assert_allclose(record.context_yaw_degrees, [-20, 0, 20], atol=1e-5)
                for frame, pose in zip(record.frames, poses):
                    np.testing.assert_array_equal(frame["c2w"], pose)
            data["pose_convention"] = "opengl_c2w"
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "opencv_c2w"):
                loader._load_record(manifest)

    def test_variable_view_count_and_odd_dimensions(self):
        loader = importlib.import_module("4k4World.datasets.frustumGS.frustum_dataset_infer")
        import json
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root / "context").mkdir()
            frames = {}
            for index in range(9):
                path = root / "context" / f"{index}.png"
                Image.new("RGB", (101 + index, 203 + index)).save(path)
                frames[f"context/{index}.png"] = dict(
                    width=101 + index, height=203 + index,
                    intrinsics=dict(fx=100, fy=110, cx=50, cy=100), c2w=np.eye(4).tolist()
                )
            manifest = root / "scene.json"
            for count in [2, 3, 5, 9]:
                manifest.write_text(json.dumps(dict(pose_convention="opencv_c2w", frames=dict(list(frames.items())[:count]))))
                self.assertEqual(len(loader._load_record(manifest).frames), count)


if __name__ == "__main__":
    unittest.main()

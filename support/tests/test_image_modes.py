"""CPU checks for reconstruction and rendering camera geometry."""
import importlib
import tempfile
import unittest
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
                                rh, rw, ch, cw, top, left = geometry
                                expected = normalized * [rw / cw, rh / ch, rw / cw, rh / ch]
                                expected[2:] -= [left / cw, top / ch]
                                np.testing.assert_allclose(frame["normalized_intrinsic"], expected, rtol=1e-6)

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


if __name__ == "__main__":
    unittest.main()

"""Camera fallback must retain all views and record the actual estimator."""
import importlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
from PIL import Image

preprocess = importlib.import_module("4k4World.datasets.preprocess_images")


class PoseFallbackTest(unittest.TestCase):
    @staticmethod
    def cameras(images, *args, **kwargs):
        count = len(images)
        return SimpleNamespace(
            images=tuple(images),
            intrinsics=np.repeat(np.eye(3)[None], count, axis=0),
            c2w=np.repeat(np.eye(4)[None], count, axis=0),
        )

    def run_preprocess(self, estimators, method="colmap"):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            images = root / "images"
            images.mkdir()
            for index in range(3):
                Image.new("RGB", (20, 30)).save(images / f"{index}.png")
            with mock.patch.dict(preprocess.ESTIMATORS, estimators):
                result = preprocess.prepare_scene(images, root / "scene", method=method)
            self.assertEqual(len(result["frames"]), 3)
            self.assertEqual(result["pose_convention"], "opencv_c2w")
            for frame in result["frames"].values():
                np.testing.assert_array_equal(frame["c2w"], np.eye(4))
            return result

    def test_successful_colmap_does_not_call_da3(self):
        da3 = mock.Mock(side_effect=AssertionError("DA3 should not run"))
        result = self.run_preprocess({"colmap": self.cameras, "da3": da3})
        self.assertEqual(result["pose_estimator"], "colmap")
        da3.assert_not_called()

    def test_colmap_failure_retries_all_views(self):
        da3 = mock.Mock(side_effect=self.cameras)
        result = self.run_preprocess({
            "colmap": mock.Mock(side_effect=RuntimeError("Unregistered input")),
            "da3": da3,
        })
        self.assertEqual(result["pose_estimator"], "da3")
        self.assertEqual(len(da3.call_args.args[0]), 3)

    def test_partial_colmap_output_falls_back(self):
        def partial(images, *args, **kwargs):
            return self.cameras(images[:2])
        result = self.run_preprocess({"colmap": partial, "da3": self.cameras})
        self.assertEqual(result["pose_estimator"], "da3")

    def test_da3_failure_is_not_swallowed(self):
        with self.assertRaisesRegex(RuntimeError, "DA3 failed"):
            self.run_preprocess({
                "colmap": mock.Mock(side_effect=RuntimeError("COLMAP failed")),
                "da3": mock.Mock(side_effect=RuntimeError("DA3 failed")),
            })

    def test_explicit_neural_estimator_skips_colmap(self):
        for method in ("da3", "pi3x"):
            with self.subTest(method=method):
                colmap = mock.Mock(side_effect=AssertionError("COLMAP should not run"))
                result = self.run_preprocess({"colmap": colmap, method: self.cameras}, method)
                self.assertEqual(result["pose_estimator"], method)
                colmap.assert_not_called()


if __name__ == "__main__":
    unittest.main()

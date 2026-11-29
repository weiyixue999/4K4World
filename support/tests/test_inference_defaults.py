"""CLI iteration overrides must preserve resolution-specific config defaults."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import infer


class InferenceDefaultsTest(unittest.TestCase):
    def test_default_image_mode_is_resize(self):
        with tempfile.TemporaryDirectory() as directory:
            argv = ["infer.py", "--input", directory, "--output", directory,
                    "--input-mode", "posed"]
            with (mock.patch.object(sys, "argv", argv),
                  mock.patch.object(infer, "configure_threads"),
                  mock.patch.object(infer, "run") as run):
                infer.main()
            self.assertEqual(run.call_args.args[0].image_mode, "resize")
            self.assertEqual(infer.Frustum4KInferenceDataset.__mro__[1]().image_mode, "resize")

    def test_config_defaults_and_explicit_override(self):
        for resolution, expected in [("4k", 2), ("2k", 0)]:
            for override in [None, 0]:
                with self.subTest(resolution=resolution, override=override):
                    config = json.loads((infer.ROOT / f"configs/{resolution}.json").read_text())
                    self.assertEqual(config["pipeline"]["refinement_iterations"], expected)
                    with tempfile.TemporaryDirectory() as directory:
                        args = SimpleNamespace(
                            config=None, iterations=override, depth_model="unimatch",
                            image_mode="crop", base=None, output=Path(directory), fov_mode="none",
                        )
                        with (
                            mock.patch.object(infer, "load_config", return_value=config),
                            mock.patch.object(infer, "Frustum4KInferenceDataset",
                                              return_value=SimpleNamespace(records=[])),
                            mock.patch.object(infer, "build_engine"),
                        ):
                            infer.run(args, Path(directory))
                    self.assertEqual(
                        config["pipeline"]["refinement_iterations"],
                        expected if override is None else override,
                    )

    def test_fov_modes_and_three_base_iteration_override(self):
        for mode in [None, "none", "expand", "folded", "three-base"]:
            for iterations in [None, 0, 2, 3]:
                with self.subTest(mode=mode, iterations=iterations), tempfile.TemporaryDirectory() as directory:
                    config = json.loads((infer.ROOT / "configs/4k.json").read_text())
                    args = SimpleNamespace(config=None, iterations=iterations, depth_model="unimatch",
                                           image_mode="resize", base=None, output=Path(directory),
                                           fov_mode=mode, expand_factor=2.0)
                    with (mock.patch.object(infer, "load_config", return_value=config),
                          mock.patch.object(infer, "Frustum4KInferenceDataset",
                                            return_value=SimpleNamespace(records=[])) as dataset,
                          mock.patch.object(infer, "build_engine") as build):
                        infer.run(args, Path(directory))
                    pipeline = build.call_args.args[0]["pipeline"]
                    effective = mode or "three-base"
                    self.assertEqual(pipeline["folded_frustum"], effective == "folded")
                    self.assertEqual(pipeline["expand_FoV"], 2.0 if effective == "expand" else 1.0)
                    self.assertEqual(dataset.call_args.kwargs["folded_frustum"], pipeline["folded_frustum"])
                    self.assertEqual(dataset.call_args.kwargs["expand_FoV"], pipeline["expand_FoV"])
                    self.assertEqual(pipeline["refinement_iterations"],
                                     0 if effective == "three-base" else 2 if iterations is None else iterations)

    def test_fov_aliases_and_conflicts(self):
        for flags, expected in [([], "three-base"), (["--folded-frustum"], "folded"),
                                (["--three-base"], "three-base"), (["--expand_FoV", "2"], "expand"),
                                (["--expand_FoV", "1"], "none"), (["--fov-mode", "none"], "none")]:
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as directory:
                argv = ["infer.py", "--input", directory, "--output", directory, "--input-mode", "posed"] + flags
                with (mock.patch.object(sys, "argv", argv), mock.patch.object(infer, "configure_threads"),
                      mock.patch.object(infer, "run") as run):
                    infer.main()
                pipeline = {"refinement_iterations": 2}
                self.assertEqual(infer.configure_fov(run.call_args.args[0], pipeline), expected)
        with self.assertRaises(ValueError):
            infer.configure_fov(SimpleNamespace(fov_mode="three-base", base="image.jpg"), {})
        with (mock.patch.object(sys, "argv", ["infer.py", "--input", ".", "--output", ".",
                                               "--fov-mode", "folded", "--three-base"]),
              mock.patch("sys.stderr"), self.assertRaises(SystemExit)):
            infer.main()


if __name__ == "__main__":
    unittest.main()

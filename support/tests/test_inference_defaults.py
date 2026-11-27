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
                            image_mode="crop", base=None, output=Path(directory),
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


if __name__ == "__main__":
    unittest.main()

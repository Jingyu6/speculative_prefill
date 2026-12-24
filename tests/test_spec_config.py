import importlib.util
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch


# Config parsing has no GPU dependency. Import it directly because the package's
# initialization imports vLLM and its GPU workers.
ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "_specprefill_config_under_test",
    ROOT / "speculative_prefill/vllm_patch/config.py",
)
config = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = config
SPEC.loader.exec_module(config)
SpecConfig = config.SpecConfig


class SpecConfigTests(unittest.TestCase):
    def test_default_config_without_path(self):
        default = SpecConfig.from_path()
        self.assertEqual(default.keep_strategy, "percentage")
        self.assertEqual(default.keep_kwargs, {"percentage": 0.5})

        default.keep_kwargs["percentage"] = 0.25
        self.assertEqual(SpecConfig.from_path().keep_kwargs, {"percentage": 0.5})

    def test_init_without_config_environment_variable(self):
        with patch.dict(os.environ, clear=True), patch.object(
            config, "_SPEC_CONFIG", None
        ), redirect_stdout(io.StringIO()):
            config.init_spec_config()
            self.assertEqual(config.get_spec_config().keep_kwargs, {"percentage": 0.5})

    def test_default_strategy_preserves_explicit_percentage(self):
        cfg = SpecConfig(keep_strategy=None, keep_kwargs={"percentage": 0.3})
        self.assertEqual(cfg.keep_strategy, "percentage")
        self.assertEqual(cfg.keep_kwargs, {"percentage": 0.3})

    def test_empty_yaml_uses_defaults(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            for contents in ("{}\n", "", "# defaults\n"):
                with self.subTest(contents=contents):
                    path.write_text(contents)
                    cfg = SpecConfig.from_path(path)
                    self.assertEqual(cfg.keep_strategy, "percentage")
                    self.assertEqual(cfg.keep_kwargs, {"percentage": 0.5})

    def test_rejects_misspelled_keep_option(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.yaml"
            path.write_text("keep_strategy: percentage\nkeep_kwargs: {percentages: 0.1}\n")
            with self.assertRaisesRegex(ValueError, "percentages"):
                SpecConfig.from_path(path)

    def test_rejects_invalid_selection_values(self):
        for key, value in (
            ("percentage", -0.1), ("percentage", 0), ("percentage", 1.1),
            ("percentage", True), ("percentage", ".5"), ("chunk", "false"),
            ("chunk_size", 0), ("chunk_size", 1.5),
        ):
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                SpecConfig(keep_strategy="percentage", keep_kwargs={key: value})

    def test_rejects_non_mapping_keep_options(self):
        with self.assertRaisesRegex(ValueError, "keep_kwargs"):
            SpecConfig(keep_kwargs=["percentage"])

    def test_existing_yaml_config(self):
        cfg = SpecConfig.from_path(ROOT / "configs/config_p1_full_lah8.yaml")
        self.assertEqual(cfg.keep_strategy, "percentage")
        self.assertEqual(cfg.keep_kwargs["percentage"], 0.1)
        self.assertEqual(cfg.keep_kwargs["chunk_size"], 32)
        self.assertEqual(cfg.look_ahead_cnt, 8)

    def test_explicit_strategy_without_kwargs(self):
        cfg = SpecConfig(keep_strategy="percentage")
        self.assertEqual(cfg.keep_kwargs, {})


if __name__ == "__main__":
    unittest.main()

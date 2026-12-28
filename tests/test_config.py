"""Tests for config loading (scribe/config.py): shipped defaults and config.local.yaml.

Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scribe import config as config_module  # noqa: E402
from scribe.config import ConfigError, load_config, set_config_values  # noqa: E402

SHIPPED_CONFIG = Path(__file__).resolve().parent.parent / "config.yaml"


class TestShippedConfig(unittest.TestCase):
    def test_names_no_audio_device(self):
        # A device index or name only exists on one computer. Shipping one makes
        # `scribe record` refuse to start everywhere else.
        cfg = load_config(SHIPPED_CONFIG)
        self.assertIsNone(cfg.get("audio.mic_device", "missing"))
        self.assertIsNone(cfg.get("audio.loopback_device", "missing"))


class TestLocalConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.shared = self.root / "config.yaml"
        self.local = self.root / "config.local.yaml"
        self.shared.write_text(
            "audio:\n  mic_device: null\n  chunk_frames: 2048\n\nwhisper:\n  model: medium  # note\n",
            encoding="utf-8",
        )
        self._saved_root = config_module.PROJECT_ROOT
        config_module.PROJECT_ROOT = self.root

    def tearDown(self):
        config_module.PROJECT_ROOT = self._saved_root
        self._tmp.cleanup()

    def test_works_without_a_local_file(self):
        self.assertIsNone(load_config().get("audio.mic_device"))

    def test_local_value_wins_and_the_rest_is_kept(self):
        self.local.write_text('audio:\n  mic_device: "Brio"\n', encoding="utf-8")
        cfg = load_config()
        self.assertEqual(cfg.get("audio.mic_device"), "Brio")
        self.assertEqual(cfg.get("audio.chunk_frames"), 2048)
        self.assertEqual(cfg.get("whisper.model"), "medium")

    def test_local_file_saved_with_a_bom_loads(self):
        # Windows PowerShell 5's `-Encoding utf8` writes one.
        self.local.write_text('audio:\n  mic_device: "Brio"\n', encoding="utf-8-sig")
        self.assertEqual(load_config().get("audio.mic_device"), "Brio")

    def test_explicit_path_ignores_the_local_file(self):
        self.local.write_text('audio:\n  mic_device: "Brio"\n', encoding="utf-8")
        self.assertIsNone(load_config(self.shared).get("audio.mic_device"))

    def test_saving_an_overridden_setting_updates_the_local_file(self):
        self.local.write_text("whisper:\n  model: small\n", encoding="utf-8")
        before = self.shared.read_text(encoding="utf-8")
        set_config_values({"whisper.model": "tiny"})
        self.assertEqual(load_config().get("whisper.model"), "tiny")
        self.assertEqual(self.shared.read_text(encoding="utf-8"), before)

    def test_saving_splits_between_the_two_files(self):
        self.local.write_text("whisper:\n  model: small\n", encoding="utf-8")
        set_config_values({"whisper.model": "tiny", "audio.chunk_frames": 1024})
        self.assertNotIn("chunk_frames", self.local.read_text(encoding="utf-8"))
        self.assertIn("chunk_frames: 1024", self.shared.read_text(encoding="utf-8"))
        self.assertEqual(load_config().get("whisper.model"), "tiny")

    def test_saving_leaves_an_unrelated_local_file_alone(self):
        self.local.write_text('audio:\n  mic_device: "Brio"\n', encoding="utf-8")
        set_config_values({"whisper.model": "tiny"})
        self.assertEqual(
            self.local.read_text(encoding="utf-8"), 'audio:\n  mic_device: "Brio"\n'
        )
        self.assertIn("model: tiny  # note", self.shared.read_text(encoding="utf-8"))

    # ---------------------------------------------------------- mistakes

    def _mistake(self, text):
        self.local.write_text(text, encoding="utf-8")
        with self.assertRaises(ConfigError) as caught:
            load_config()
        return str(caught.exception)

    def test_a_mistake_names_the_file_and_the_line(self):
        message = self._mistake("audio:\n  mic_device: [Brio\nwhisper:\n")
        self.assertIn("config.local.yaml has a mistake on line", message)

    def test_a_windows_path_in_double_quotes_gets_a_hint(self):
        # \\U is an invalid escape, so YAML complains.
        message = self._mistake('paths:\n  notes_dir: "C:\\Users\\me\\notes"\n')
        self.assertIn("on line 2", message)
        self.assertIn("single quotes", message)
        # \\n is a valid one, so YAML doesn't, and the folder name has a line break.
        message = self._mistake('paths:\n  notes_dir: "D:\\notes"\n')
        self.assertIn("paths.notes_dir", message)
        self.assertIn("single quotes", message)

    def test_single_quoted_windows_path_works(self):
        self.local.write_text("paths:\n  notes_dir: 'D:\\notes'\n", encoding="utf-8")
        self.assertEqual(load_config().get("paths.notes_dir"), "D:\\notes")

    def test_text_that_is_not_settings(self):
        self.assertIn("sections such as", self._mistake("Brio\n"))

    def test_an_empty_section_keeps_the_defaults(self):
        self.local.write_text("summarize:\n  # model: something\n", encoding="utf-8")
        self.assertEqual(load_config().get("summarize.model"), "claude-sonnet-4-6")

    def test_the_command_line_explains_instead_of_crashing(self):
        import contextlib
        import io

        from scribe.cli import main

        self.local.write_text("audio: [\n", encoding="utf-8")
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(main(["list"]), 2)
        self.assertIn("config.local.yaml has a mistake", err.getvalue())


if __name__ == "__main__":
    unittest.main()

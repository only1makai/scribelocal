"""Tests for scribe/transcribe/engine.py and how `scribe process` reports its failures.

faster-whisper itself is replaced: these cover what happens around it.
Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scribe import cli  # noqa: E402
from scribe.config import Config  # noqa: E402
from scribe.transcribe import engine  # noqa: E402

MKL_ERROR = RuntimeError("mkl_malloc: failed to allocate memory")


def write_wav(path: Path, samples: np.ndarray, rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.astype(np.int16).tobytes())


class EngineTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)
        self.wav = self.dir / "audio_mic.wav"
        write_wav(self.wav, np.zeros(16000))
        cache = mock.patch.dict(engine._MODEL_CACHE, clear=True)
        cache.start()
        self.addCleanup(cache.stop)

    def use_model(self, model) -> mock.Mock:
        """Replace WhisperModel. An exception makes loading fail; anything else is the model."""
        kwargs = {"side_effect": model} if isinstance(model, Exception) else {"return_value": model}
        patcher = mock.patch("faster_whisper.WhisperModel", **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()


class TestMemoryErrors(EngineTestCase):
    def test_each_wording_is_recognised_at_model_load(self):
        for error in (
            MKL_ERROR,
            MemoryError("Unable to allocate 1.17 GiB for an array"),
            MemoryError(),
            RuntimeError("std::bad_alloc"),
            RuntimeError("bad allocation"),
            RuntimeError("CUDA failed with error out of memory"),
        ):
            with self.subTest(error=repr(error)):
                self.use_model(error)
                with self.assertRaises(engine.NotEnoughMemoryError) as caught:
                    engine.load_model("medium", "cpu", "int8_float32")
                self.assertIn("medium", str(caught.exception))

    def test_other_load_failures_are_not_called_memory_errors(self):
        self.use_model(RuntimeError("Library cublas64_12.dll is not found"))
        with self.assertRaises(engine.TranscriptionError) as caught:
            engine.load_model("medium")
        self.assertNotIsInstance(caught.exception, engine.NotEnoughMemoryError)

    def test_a_failed_load_is_not_cached(self):
        self.use_model(MKL_ERROR)
        with self.assertRaises(engine.NotEnoughMemoryError):
            engine.load_model("medium")
        model = object()
        self.use_model(model)
        self.assertIs(engine.load_model("medium"), model)

    def _model_failing_midway(self, error):
        def segments():
            yield SimpleNamespace(text="hello", start=0.0, end=0.5)
            raise error

        return SimpleNamespace(
            transcribe=lambda *a, **k: (segments(), SimpleNamespace(duration=1.0))
        )

    def test_running_out_partway_through_is_reported_too(self):
        self.use_model(self._model_failing_midway(MKL_ERROR))
        with self.assertRaises(engine.NotEnoughMemoryError) as caught:
            engine.transcribe_track(self.wav, "mic", "Me")
        self.assertIn("audio_mic.wav", str(caught.exception))

    def test_any_failure_partway_through_is_a_transcription_error(self):
        self.use_model(self._model_failing_midway(RuntimeError("boom")))
        with self.assertRaises(engine.TranscriptionError) as caught:
            engine.transcribe_track(self.wav, "mic", "Me")
        self.assertNotIsInstance(caught.exception, engine.NotEnoughMemoryError)


class TestSmallerModel(unittest.TestCase):
    def test_steps_down_one_size(self):
        self.assertEqual(engine.smaller_model("medium"), "small")

    def test_nothing_below_the_smallest_or_for_a_custom_model(self):
        self.assertIsNone(engine.smaller_model("tiny"))
        self.assertIsNone(engine.smaller_model("C:/models/my-whisper"))


class TestProcessCommand(EngineTestCase):
    def setUp(self):
        super().setUp()
        self.session = self.dir / "2026-01-02_1000_lecture"
        self.session.mkdir()
        self.wav = self.session / "audio_mic.wav"
        write_wav(self.wav, np.zeros(16000))
        cfg = Config({
            "paths": {"notes_dir": str(self.dir)},
            "whisper": {"model": "medium", "device": "cpu", "compute_type": "int8_float32"},
        })
        patcher = mock.patch.object(cli, "load_config", return_value=cfg)
        patcher.start()
        self.addCleanup(patcher.stop)

    def run_cli(self, *args) -> tuple[int, str]:
        err = io.StringIO()
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            code = cli.main(["process", self.session.name, *args])
        return code, err.getvalue()

    def test_out_of_memory_says_what_to_do_and_leaves_the_audio_alone(self):
        self.use_model(MKL_ERROR)
        before = self.wav.read_bytes()
        code, err = self.run_cli("--transcribe-only")
        self.assertEqual(code, 1)
        self.assertIn("not enough free memory", err)
        self.assertIn(
            f"scribe process {self.session.name} --whisper-model small --transcribe-only", err
        )
        self.assertEqual(self.wav.read_bytes(), before)
        self.assertEqual([p.name for p in self.session.iterdir()], ["audio_mic.wav"])

    def test_no_smaller_model_is_suggested_below_tiny(self):
        self.use_model(MKL_ERROR)
        code, err = self.run_cli("--whisper-model", "tiny")
        self.assertEqual(code, 1)
        self.assertNotIn("--whisper-model", err)

    def test_override_reaches_the_loader(self):
        loader = self.use_model(MKL_ERROR)
        self.run_cli("--whisper-model", "base")
        self.assertEqual(loader.call_args.args, ("base",))

    def test_without_the_override_the_configured_model_is_used(self):
        loader = self.use_model(MKL_ERROR)
        self.run_cli()
        self.assertEqual(loader.call_args.args, ("medium",))

    def test_override_with_summarize_only_is_refused(self):
        code, err = self.run_cli("--summarize-only", "--whisper-model", "small")
        self.assertEqual(code, 2)
        self.assertIn("--whisper-model", err)


if __name__ == "__main__":
    unittest.main()

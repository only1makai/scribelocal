"""Tests for scribe/transcribe/blocks.py and the block loop in engine.py.

The audio is real WAV files decoded for real; only whisper is replaced, by a
model that "hears" each loud burst and reports when it was.
Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scribe.transcribe import blocks, engine  # noqa: E402

RATE = blocks.SAMPLE_RATE


def bursts(seconds: float, times: list[float], length: float = 0.5) -> np.ndarray:
    """Faint noise with a loud burst starting at each of `times`."""
    samples = np.random.default_rng(0).integers(-20, 20, int(seconds * RATE))
    for t in times:
        samples[int(t * RATE):int((t + length) * RATE)] = 12000
    return samples.astype(np.int16)


class BlocksTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.wav = Path(self._tmp.name) / "audio_mic.wav"

    def write(self, samples: np.ndarray, rate: int = RATE, channels: int = 1) -> None:
        with wave.open(str(self.wav), "wb") as wav:
            wav.setnchannels(channels)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(samples.astype(np.int16).tobytes())


class TestReadBlocks(BlocksTestCase):
    def test_blocks_join_back_into_the_original(self):
        samples = bursts(47.3, [3, 11, 24, 40])
        self.write(samples)
        pieces = list(blocks.read_blocks(self.wav, block_seconds=10, search_seconds=3))
        self.assertGreater(len(pieces), 4)
        joined = np.concatenate([audio for _, audio in pieces])
        np.testing.assert_array_equal(joined, samples.astype(np.float32) / 32768.0)
        # Each block's start is where the previous ones ended.
        position = 0
        for start, audio in pieces:
            self.assertAlmostEqual(start, position / RATE)
            self.assertLessEqual(audio.size, 10 * RATE)
            position += audio.size

    def test_a_short_recording_is_one_block(self):
        self.write(bursts(5, [1]))
        pieces = list(blocks.read_blocks(self.wav))
        self.assertEqual([(s, a.size) for s, a in pieces], [(0.0, 5 * RATE)])

    def test_an_empty_recording_has_no_blocks(self):
        self.write(np.zeros(0))
        self.assertEqual(list(blocks.read_blocks(self.wav)), [])

    def test_the_cut_lands_in_the_pause(self):
        # Loud from 0 to 20 s except for one pause at 8.0-8.8 s.
        samples = bursts(20, [0], length=20)
        samples[int(8.0 * RATE):int(8.8 * RATE)] = 0
        self.write(samples)
        _, (start, _) = list(blocks.read_blocks(self.wav, 10, 3))[:2]
        self.assertGreater(start, 8.0)
        self.assertLess(start, 8.8)

    def test_48khz_stereo_is_resampled_like_the_recorder_writes_it(self):
        self.write(np.zeros(48000 * 2 * 25), rate=48000, channels=2)
        total = sum(a.size for _, a in blocks.read_blocks(self.wav, 10, 3))
        self.assertAlmostEqual(total / RATE, 25, places=1)

    def test_same_samples_as_faster_whisper_decodes(self):
        from faster_whisper.audio import decode_audio

        self.write(np.repeat(bursts(90, [5, 30]), 2), rate=48000, channels=2)
        try:
            expected = decode_audio(str(self.wav))
        except TypeError:
            self.skipTest("this faster-whisper can't open files with this PyAV")
        actual = np.concatenate([a for _, a in blocks.read_blocks(self.wav, 10, 3)])
        np.testing.assert_array_equal(actual, expected)

    def test_audio_seconds(self):
        self.write(bursts(12.5, []))
        self.assertAlmostEqual(blocks.audio_seconds(self.wav), 12.5, places=2)


class BurstModel:
    """Reports one segment per loud burst, timed from the start of what it was given."""

    def __init__(self, languages=("en",)):
        self.languages = list(languages)
        self.asked: list[str | None] = []
        self.sizes: list[int] = []

    def transcribe(self, audio, language=None, **_kwargs):
        self.asked.append(language)
        self.sizes.append(audio.size)
        loud = np.abs(audio) > 0.1
        starts = np.flatnonzero(loud & ~np.concatenate([[False], loud[:-1]])) / RATE
        info = SimpleNamespace(
            language=language or self.languages.pop(0),
            duration=audio.size / RATE,
            duration_after_vad=float(loud.sum()) / RATE,
        )
        return (
            SimpleNamespace(text=f"burst {i}", start=s, end=s + 0.5) for i, s in enumerate(starts)
        ), info


class TestTranscribeInBlocks(BlocksTestCase):
    def transcribe(self, model, **kwargs):
        small = lambda path: blocks.read_blocks(path, block_seconds=10, search_seconds=3)  # noqa: E731
        with mock.patch.object(engine, "load_model", return_value=model), \
                mock.patch.object(engine, "read_blocks", small):
            return engine.transcribe_track(self.wav, "mic", "Me", **kwargs)

    def test_times_are_from_the_start_of_the_recording(self):
        times = [1.0, 9.0, 12.0, 25.0, 33.0, 41.5]
        self.write(bursts(45, times))
        model = BurstModel()
        segments = self.transcribe(model)
        self.assertGreater(len(model.sizes), 3)
        self.assertEqual(len(segments), len(times))
        for seg, expected in zip(segments, times):
            self.assertAlmostEqual(seg.start, expected, places=2)
            self.assertAlmostEqual(seg.end, expected + 0.5, places=2)

    def test_whisper_never_gets_more_than_one_block(self):
        self.write(bursts(60, [5]))
        model = BurstModel()
        self.transcribe(model)
        self.assertLessEqual(max(model.sizes), 10 * RATE)

    def test_language_is_detected_once_from_the_first_block_with_speech(self):
        self.write(bursts(45, [15, 25, 35]))  # nothing said in the first block
        model = BurstModel(languages=["cy", "es"])  # "cy" is a guess made on silence
        self.transcribe(model)
        self.assertEqual(model.asked[:3], [None, None, "es"])
        self.assertEqual(set(model.asked[2:]), {"es"})

    def test_configured_language_is_always_used(self):
        self.write(bursts(25, [1]))
        model = BurstModel()
        self.transcribe(model, language="fr")
        self.assertEqual(set(model.asked), {"fr"})

    def test_progress_covers_the_whole_recording(self):
        self.write(bursts(45, [1, 41]))
        lines, seen = [], []
        self.transcribe(
            BurstModel(), notify=lines.append, on_progress=lambda *args: seen.append(args)
        )
        self.assertTrue(lines and all("[mic]" in line for line in lines))
        self.assertAlmostEqual(seen[-1][1], 41.5, places=2)
        self.assertAlmostEqual(seen[-1][2], 45, places=1)


if __name__ == "__main__":
    unittest.main()

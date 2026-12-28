"""Tests for saving recordings as 16 kHz mono (scribe/audio/resample.py).

The sounds are generated, so nothing here says how a real voice comes out.
Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_clean_stop as clean_stop  # noqa: E402
from fixtures import sales_call  # noqa: E402
from scribe.audio import recorder as recorder_module  # noqa: E402
from scribe.audio.resample import SAVED_RATE, MonoResampler  # noqa: E402
from scribe.transcribe.merge import DedupSettings, merge_segments  # noqa: E402
from scribe.transcribe.segments import LevelTrack, annotate_levels  # noqa: E402

DEVICE_RATES = (8000, 16000, 22050, 44100, 48000, 96000)


def pcm(samples: np.ndarray, channels: int = 1) -> bytes:
    return np.repeat(np.rint(samples).astype(np.int16), channels).tobytes()


def tone(hertz: float, rate: int, seconds: float = 1.0, amplitude: float = 8000) -> np.ndarray:
    return amplitude * np.sin(2 * np.pi * hertz * np.arange(int(rate * seconds)) / rate)


def click(at: float, rate: int, seconds: float) -> np.ndarray:
    """A 2 ms bump centred on one instant, whatever the rate."""
    times = np.arange(int(rate * seconds)) / rate
    return 12000 * np.exp(-(((times - at) / 0.001) ** 2))


def convert(data: bytes, rate: int, channels: int = 1, frames: int = 4096) -> np.ndarray:
    resampler = MonoResampler(rate, channels)
    step = frames * channels * 2
    out = [resampler.feed(data[i:i + step]) for i in range(0, len(data), step)]
    return np.frombuffer(b"".join(out) + resampler.finish(), dtype=np.int16)


def centre(samples: np.ndarray, rate: int = SAVED_RATE) -> float:
    """The middle of a click, in seconds, finer than one sample."""
    weight = samples.astype(np.float64) ** 2
    return float((weight * np.arange(samples.size)).sum() / weight.sum() / rate)


class TestMonoResampler(unittest.TestCase):
    def test_a_recording_keeps_its_length_at_every_device_rate(self):
        for rate in DEVICE_RATES:
            with self.subTest(rate=rate):
                self.assertEqual(convert(pcm(tone(440, rate, 1.5)), rate).size, 24000)

    def test_speech_frequencies_come_through_unchanged(self):
        for rate in (22050, 44100, 48000, 96000):
            for hertz in (100, 1000, 3500, 7000):
                with self.subTest(rate=rate, hertz=hertz):
                    saved = convert(pcm(tone(hertz, rate)), rate)
                    error = saved - tone(hertz, SAVED_RATE)
                    # Away from the ends, where the tone starts and stops dead.
                    self.assertLess(np.abs(error[200:-200]).max(), 40)  # 0.5%

    def test_sound_too_high_to_save_does_not_fold_back_as_noise(self):
        for rate in (44100, 48000, 96000):
            for hertz in (8200, 11000, 15000, 20000):
                with self.subTest(rate=rate, hertz=hertz):
                    saved = convert(pcm(tone(hertz, rate)), rate)
                    self.assertLess(np.abs(saved[200:-200]).max(), 8)  # 60 dB down

    def test_buffer_size_makes_no_difference(self):
        data = pcm(tone(440, 44100) + tone(3000, 44100, amplitude=2000))
        whole = convert(data, 44100, frames=44100)
        for frames in (1, 37, 1024, 4096):
            with self.subTest(frames=frames):
                np.testing.assert_array_equal(convert(data, 44100, frames=frames), whole)

    def test_stereo_is_averaged(self):
        for rate in (16000, 48000):
            left = tone(500, rate)
            both = np.stack([left, np.zeros_like(left)], axis=1).reshape(-1)
            with self.subTest(rate=rate):
                saved = convert(pcm(both), rate, channels=2)
                error = saved - tone(500, SAVED_RATE, amplitude=4000)
                self.assertLess(np.abs(error[200:-200]).max(), 20)

    def test_mono_at_16_khz_is_saved_byte_for_byte(self):
        data = pcm(tone(440, SAVED_RATE))
        self.assertEqual(convert(data, SAVED_RATE).tobytes(), data)

    def test_loud_sound_does_not_wrap_around(self):
        square = np.sign(tone(300, 48000)) * 32767
        saved = convert(pcm(square), 48000)
        expected = np.sign(tone(300, SAVED_RATE))
        steady = np.abs(tone(300, SAVED_RATE)) > 4000
        self.assertTrue((np.sign(saved)[steady] == expected[steady]).all())

    def test_an_empty_recording(self):
        for rate in DEVICE_RATES:
            self.assertEqual(convert(b"", rate).size, 0)


class TestTimingBetweenTracks(unittest.TestCase):
    def test_a_click_stays_where_it_was_at_every_device_rate(self):
        for rate in DEVICE_RATES:
            for at in (0.05, 1.2345, 59.9):
                with self.subTest(rate=rate, at=at):
                    saved = convert(pcm(click(at, rate, 60)), rate)
                    self.assertAlmostEqual(centre(saved), at, delta=0.00002)

    def test_the_merge_gives_the_same_transcript_from_old_and_new_files(self):
        """The sales call, with levels measured from audio rather than typed in."""
        def merged(files):
            tracks = {"mic": sales_call.mic_track(), "system": sales_call.system_track()}
            for label, segments in tracks.items():
                annotate_levels(segments, LevelTrack.from_wav(files[label]))
            kept, stats = merge_segments(tracks, DedupSettings())
            return [(s.speaker, s.start, s.end, s.text) for s in kept], stats, tracks

        with tempfile.TemporaryDirectory() as folder:
            old, new = {}, {}
            for label, segments, rate in (
                ("mic", sales_call.mic_track(), 48000),
                ("system", sales_call.system_track(), 44100),
            ):
                data = pcm(self._speak(segments, rate), channels=2)
                old[label] = Path(folder) / f"old_{label}.wav"
                new[label] = Path(folder) / f"new_{label}.wav"
                self._save(old[label], data, rate, 2)
                self._save(new[label], convert(data, rate, 2).tobytes(), SAVED_RATE, 1)
            old_kept, old_stats, old_tracks = merged(old)
            new_kept, new_stats, new_tracks = merged(new)

        self.assertEqual(new_kept, old_kept)
        self.assertEqual(new_stats, old_stats)
        self.assertEqual(
            [(speaker, text) for speaker, _start, _end, text in new_kept],
            sales_call.expected_transcript(),
        )
        for label in old_tracks:
            for before, after in zip(old_tracks[label], new_tracks[label]):
                self.assertAlmostEqual(before.rms_dbfs, after.rms_dbfs, delta=0.1)

    @staticmethod
    def _speak(segments, rate) -> np.ndarray:
        """A buzz at each segment's level for as long as it lasts."""
        sound = np.zeros(int(rate * 160), dtype=np.float32)
        for seg in sorted(segments, key=lambda s: s.rms_dbfs):
            start, end = int(seg.start * rate), int(seg.end * rate)
            times = np.arange(start, end) / rate
            voice = sum(np.sin(2 * np.pi * hertz * times) for hertz in (180, 720, 2600))
            level = 32768 * 10 ** (seg.rms_dbfs / 20)
            sound[start:end] = voice * level / np.sqrt(1.5)
        return sound

    @staticmethod
    def _save(path, data, rate, channels):
        with wave.open(str(path), "wb") as wav:
            wav.setnchannels(channels)
            wav.setsampwidth(2)
            wav.setframerate(rate)
            wav.writeframes(data)


class TestRecorder(clean_stop.CleanStopTestCase):
    """The real recorder, with a microphone and speakers at different rates."""

    DEVICES = {0: (44100, 1), 1: (48000, 2)}  # index: (rate, channels)
    CLICK_AT = 1.7

    def setUp(self):
        super().setUp()

        def device(index, name):
            rate, channels = self.DEVICES.get(index, (48000, 2))
            return {"index": index, "name": name, "maxInputChannels": channels,
                    "defaultSampleRate": float(rate), "hostApi": 0}

        def open_stream(*, stream_callback, input=False, input_device_index=None, **_kwargs):
            if input:
                rate, channels = self.DEVICES[input_device_index]
                data = pcm(click(self.CLICK_AT, rate, 3), channels)
                step = 4096 * channels * 2
                for i in range(0, len(data), step):
                    stream_callback(data[i:i + step], 4096, None, 0)
            stream = clean_stop.FakeStream(self.audio, None)
            self.audio.streams.append(stream)
            return stream

        self.audio._device = device
        self.audio.open = open_stream

    def test_both_tracks_are_16_khz_mono_and_line_up(self):
        recorder = recorder_module.DualRecorder(self.notes / "call")
        recorder.start()
        stats = recorder.stop()
        for label, device_rate in (("mic", 44100), ("system", 48000)):
            with self.subTest(track=label):
                with wave.open(stats[label]["path"], "rb") as wav:
                    self.assertEqual(
                        (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()),
                        (16000, 1, 2),
                    )
                    samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
                self.assertEqual(samples.size, 3 * SAVED_RATE)
                self.assertAlmostEqual(centre(samples), self.CLICK_AT, delta=0.00002)
                self.assertEqual(stats[label]["seconds"], 3.0)
                self.assertEqual(stats[label]["sample_rate"], 16000)
                self.assertEqual(stats[label]["device_sample_rate"], device_rate)

    def test_a_conversion_that_fails_is_reported_like_a_failed_save(self):
        def feed(_self, _pcm):
            raise ValueError("bad buffer")

        self._patch(recorder_module.MonoResampler, "feed", feed)
        recorder = recorder_module.DualRecorder(self.notes / "call")
        recorder.start()
        self.assertEqual(recorder.stop()["mic"]["save_error"], "bad buffer")


if __name__ == "__main__":
    unittest.main()

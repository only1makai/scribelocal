"""Tests for the silent-track warning (scribe/audio/silence.py).

No real audio: the monitor is fed peaks and times directly, and the recorder is
driven by synthetic sample buffers handed to the callback PyAudio would call.
Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scribe.audio import silence as silence_module  # noqa: E402
from scribe.audio.silence import SilenceMonitor, SilenceSettings  # noqa: E402
from scribe.config import PROJECT_ROOT, Config, load_config  # noqa: E402
from tests.test_devices import FakePyAudio  # noqa: E402


def announcements(monitor, seconds, sound_at=lambda t: False, step=0.2):
    """Run the CLI's polling loop on a made-up clock; returns [(time, event)]."""
    monitor.start(0.0)
    events = []
    for i in range(1, int(round(seconds / step)) + 1):
        now = i * step
        if sound_at(now):
            monitor.hear(0.3, now)
        event = monitor.poll(now)
        if event:
            events.append((round(now), event))
    return events


class TestSilenceMonitor(unittest.TestCase):
    def test_flat_track_warns_at_30s_then_every_five_minutes(self):
        events = announcements(SilenceMonitor(), 3600)
        self.assertEqual(events[:3], [(30, "silent"), (330, "silent"), (630, "silent")])
        self.assertEqual(len(events), 12)  # an hour-long lecture: 12 lines, not 18,000

    def test_track_with_sound_never_warns(self):
        # A sentence every 20 s: long pauses, but not a dead track.
        events = announcements(SilenceMonitor(), 600, lambda t: t % 20 < 2)
        self.assertEqual(events, [])

    def test_track_that_dies_midway_warns_30s_later(self):
        events = announcements(SilenceMonitor(), 120, lambda t: t <= 60)
        self.assertEqual(events, [(90, "silent")])

    def test_sound_returning_is_announced_once(self):
        events = announcements(SilenceMonitor(), 100, lambda t: t >= 50)
        self.assertEqual(events, [(30, "silent"), (50, "back")])

    def test_long_pauses_do_not_warn_every_time(self):
        # 45 s quiet, 15 s talking, over and over for ten minutes.
        events = announcements(SilenceMonitor(), 600, lambda t: t % 60 >= 45)
        self.assertEqual([e for _, e in events].count("silent"), 2)
        self.assertEqual([e for _, e in events].count("back"), 2)

    def test_noise_below_the_threshold_is_silence(self):
        monitor = SilenceMonitor(SilenceSettings(threshold_dbfs=-60))
        monitor.start(0.0)
        monitor.hear(0.0009, 29.0)  # about -61 dBFS
        self.assertFalse(monitor.heard_anything)
        monitor.hear(0.0011, 29.0)  # about -59 dBFS
        self.assertTrue(monitor.heard_anything)

    def test_zero_disables_it(self):
        monitor = SilenceMonitor(SilenceSettings(warn_seconds=0))
        self.assertEqual(announcements(monitor, 600), [])


class TestSilenceSettings(unittest.TestCase):
    def test_shipped_config_and_code_defaults_agree(self):
        shipped = load_config(PROJECT_ROOT / "config.yaml")
        self.assertEqual(SilenceSettings.from_config(Config({})), SilenceSettings())
        self.assertEqual(SilenceSettings.from_config(shipped), SilenceSettings())

    def test_null_warn_seconds_means_off(self):
        cfg = Config({"audio": {"silence_warn_seconds": None}})
        self.assertEqual(SilenceSettings.from_config(cfg).warn_seconds, 0.0)


class FakeStream:
    def stop_stream(self):
        pass

    def close(self):
        pass


class RecordingPyAudio(FakePyAudio):
    """The device fake, plus open(): keeps each input stream's callback so the
    test can play the part of the sound card."""

    def __init__(self):
        super().__init__()
        self.callbacks = {}

    def get_default_output_device_info(self):
        return {"index": 5, "defaultSampleRate": 48000.0}

    def open(self, **kwargs):
        if kwargs.get("input"):
            self.callbacks[kwargs["input_device_index"]] = kwargs["stream_callback"]
        return FakeStream()


class TestRecorderDetectsSilence(unittest.TestCase):
    """The real DualRecorder and its real callback, with synthetic buffers."""

    MIC, SYSTEM = 0, 3  # indices in test_devices.DEVICE_TABLE

    def setUp(self):
        import scribe.audio.recorder as recorder_module

        self.clock = 1000.0
        self.pa = RecordingPyAudio()
        for patcher in (
            mock.patch.object(recorder_module.pyaudio, "PyAudio", lambda: self.pa),
            mock.patch.object(silence_module.time, "monotonic", lambda: self.clock),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.recorder = recorder_module.DualRecorder(Path(tmp.name) / "session")
        self.recorder.start()
        self.addCleanup(self.recorder.stop)
        self.mic, self.system = self.recorder.tracks

    def play(self, seconds, mic, system):
        """Deliver one buffer per second to each track; None = no delivery."""
        for _ in range(seconds):
            self.clock += 1
            for index, samples in ((self.MIC, mic), (self.SYSTEM, system)):
                if samples is not None:
                    self.pa.callbacks[index](samples.tobytes(), len(samples) // 2, None, 0)

    tone = (np.sin(np.linspace(0, 200, 8192)) * 3000).astype(np.int16)
    zeros = np.zeros(8192, dtype=np.int16)

    def test_flat_system_track_is_caught_and_the_mic_is_not(self):
        self.play(29, self.tone, self.zeros)
        self.assertFalse(self.system.silence.is_silent())
        self.play(1, self.tone, self.zeros)
        self.assertTrue(self.system.silence.is_silent())
        self.assertFalse(self.mic.silence.is_silent())

    def test_stream_that_delivers_no_buffers_is_caught_too(self):
        self.play(30, self.tone, None)
        self.assertTrue(self.system.silence.is_silent())

    def test_never_heard_tracks_are_named_at_the_end(self):
        self.play(5, self.tone, self.zeros)
        messages = silence_module.silent_recording_warnings(self.recorder.tracks)
        self.assertEqual(len(messages), 1)
        self.assertIn("Speakers (Realtek(R) Audio) [Loopback]", messages[0])


if __name__ == "__main__":
    unittest.main()

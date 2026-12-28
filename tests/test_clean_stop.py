"""Tests for stopping on Ctrl+C (scribe/interrupt.py, DualRecorder.stop, cli.py).

No real audio: the real DualRecorder and real WAV writing run against a fake
PyAudio, and the fake raises a real SIGINT at chosen moments - including inside
stream.close(), which is where the November crash happened.
Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import signal
import sys
import tempfile
import threading
import unittest
import wave
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import scribe.audio.recorder as recorder_module  # noqa: E402
from scribe import cli  # noqa: E402
from scribe import config as config_module  # noqa: E402

RATE = 16000
CHUNK = b"\x01\x02" * 1600  # 0.1 s of mono int16
CHUNKS = 5


def ctrl_c() -> None:
    signal.raise_signal(signal.SIGINT)


class FakeStream:
    def __init__(self, audio, callback):
        self.audio = audio
        self.closed = False
        if callback is not None:
            for _ in range(CHUNKS):
                callback(CHUNK, 1600, None, 0)

    def stop_stream(self):
        self.audio.wavs_readable_at_teardown.append(self.audio.wav_seconds())
        self.audio.on_stop_stream()

    def close(self):
        self.audio.on_close()
        self.closed = True


class FakePyAudio:
    """Two input devices (mic 0, loopback 1) and an output for the keepalive."""

    def __init__(self, session_root: Path):
        self.root = session_root
        self.streams: list[FakeStream] = []
        self.terminated = False
        self.wavs_readable_at_teardown: list[dict] = []
        self.on_stop_stream = lambda: None
        self.on_close = lambda: None

    def wav_seconds(self) -> dict:
        out = {}
        for path in self.root.rglob("*.wav"):
            with wave.open(str(path), "rb") as wav:
                out[path.name] = wav.getnframes() / wav.getframerate()
        return out

    @staticmethod
    def _device(index, name):
        return {"index": index, "name": name, "maxInputChannels": 1,
                "defaultSampleRate": float(RATE), "hostApi": 0}

    def get_default_input_device_info(self):
        return self._device(0, "Fake mic")

    def get_default_wasapi_loopback(self):
        return self._device(1, "Fake speakers [Loopback]")

    def get_default_output_device_info(self):
        return self._device(2, "Fake speakers")

    def open(self, *, stream_callback, input=False, output=False, **_kwargs):
        stream = FakeStream(self, stream_callback if input else None)
        self.streams.append(stream)
        return stream

    def terminate(self):
        self.terminated = True


class CleanStopTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.notes = self.root / "notes"
        config = self.root / "config.yaml"
        config.write_text(f"paths:\n  notes_dir: {self.notes.as_posix()}\n", encoding="utf-8")
        real_load = config_module.load_config
        self._patch(cli, "load_config", lambda: real_load(config))

        self.audio = FakePyAudio(self.notes)
        self._patch(recorder_module.pyaudio, "PyAudio", lambda: self.audio)

        # Python's own handler, whatever the test runner installed.
        previous = signal.signal(signal.SIGINT, signal.default_int_handler)
        self.addCleanup(signal.signal, signal.SIGINT, previous)

    def _patch(self, target, name, value):
        original = getattr(target, name)
        setattr(target, name, value)
        self.addCleanup(setattr, target, name, original)

    def run_command(self, func, **kwargs):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                code = func(argparse.Namespace(**kwargs))
            except KeyboardInterrupt:  # would otherwise end the whole test run
                raise AssertionError("Ctrl+C escaped the command") from None
        return code, out.getvalue(), err.getvalue()

    def record(self, duration=None):
        return self.run_command(cli.cmd_record, title="Call", duration=duration, template=None)

    def ctrl_c_while_recording(self):
        """Press Ctrl+C once the meter loop is running."""
        real_sleep = cli.time.sleep
        pressed = []

        def sleep(seconds):
            if not pressed:
                pressed.append(True)
                ctrl_c()
            real_sleep(0)

        self._patch(cli.time, "sleep", sleep)

    def assert_session_saved(self):
        sessions = list(self.notes.iterdir())
        self.assertEqual(len(sessions), 1)
        meta = json.loads((sessions[0] / "meta.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["status"], "recorded")
        self.assertEqual(meta["title"], "Call")
        self.assertEqual(meta["duration_seconds"], 0.5)
        self.assertEqual(self.audio.wav_seconds(),
                         {"audio_mic.wav": 0.5, "audio_system.wav": 0.5})
        return meta


class TestRecordStop(CleanStopTestCase):
    def test_one_ctrl_c_saves_the_session(self):
        self.ctrl_c_while_recording()
        code, out, err = self.record()
        self.assertEqual(code, 0)
        self.assertIn("don't press Ctrl+C again", out)
        self.assertEqual(err, "")
        self.assert_session_saved()

    def test_second_ctrl_c_while_closing_streams_still_saves(self):
        self.ctrl_c_while_recording()
        self.audio.on_close = ctrl_c  # every close: mic, system and keepalive
        code, _out, err = self.record()
        self.assertEqual(code, 0)
        self.assertIn("Still saving", err)
        self.assert_session_saved()
        self.assertTrue(all(s.closed for s in self.audio.streams))
        self.assertTrue(self.audio.terminated)

    def test_ctrl_c_while_writing_details_still_saves(self):
        real_write = cli.write_meta

        def write(*args, **kwargs):
            ctrl_c()
            real_write(*args, **kwargs)

        self._patch(cli, "write_meta", write)
        code, _out, _err = self.record(duration=0.01)
        self.assertEqual(code, 0)
        self.assert_session_saved()

    def test_ctrl_c_after_duration_runs_out_still_saves(self):
        self.audio.on_close = ctrl_c
        code, _out, _err = self.record(duration=0.01)
        self.assertEqual(code, 0)
        self.assert_session_saved()

    def test_ctrl_c_before_the_meter_loop_starts_still_saves(self):
        real_start = recorder_module.DualRecorder.start

        def start(recorder):
            real_start(recorder)
            ctrl_c()

        self._patch(recorder_module.DualRecorder, "start", start)
        code, _out, _err = self.record()
        self.assertEqual(code, 0)
        self.assert_session_saved()

    def test_python_handles_ctrl_c_normally_afterwards(self):
        self.record(duration=0.01)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)
        with self.assertRaises(KeyboardInterrupt):
            ctrl_c()

    def test_handler_is_restored_when_the_device_will_not_open(self):
        def fail(**_kwargs):
            raise OSError("device busy")

        self.audio.open = fail
        code, _out, err = self.record(duration=0.01)
        self.assertEqual(code, 2)
        self.assertIn("device busy", err)
        self.assertIs(signal.getsignal(signal.SIGINT), signal.default_int_handler)
        self.assertTrue(self.audio.terminated)

    def test_works_off_the_main_thread(self):
        # signal.signal() raises ValueError there; recording must not.
        results = []
        thread = threading.Thread(target=lambda: results.append(self.record(duration=0.01)))
        thread.start()
        thread.join(timeout=10)
        self.assertEqual(results[0][0], 0)
        self.assert_session_saved()


class TestRecordingTwiceInAMinute(CleanStopTestCase):
    def test_the_first_recording_survives(self):
        import scribe.session as session_module

        class FrozenClock(session_module.datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 1, 5, 9, 30, tzinfo=tz)

        self._patch(session_module, "datetime", FrozenClock)
        self.record(duration=0.01)
        first = self.notes / "2026-01-05_0930_call"
        before = (first / "audio_mic.wav").read_bytes()
        code, out, _err = self.record(duration=0.01)
        self.assertEqual(code, 0)
        self.assertIn("scribe process 2026-01-05_0930_call-2", out)
        self.assertEqual((first / "audio_mic.wav").read_bytes(), before)
        self.assertEqual(len(list(self.notes.iterdir())), 2)


class TestRecorderStopOrder(CleanStopTestCase):
    def test_wavs_are_complete_before_any_stream_is_torn_down(self):
        self.record(duration=0.01)
        self.assertEqual(len(self.audio.wavs_readable_at_teardown), 3)
        for seconds in self.audio.wavs_readable_at_teardown:
            self.assertEqual(seconds, {"audio_mic.wav": 0.5, "audio_system.wav": 0.5})

    def test_a_device_that_fails_to_close_does_not_lose_the_session(self):
        def unplugged():
            raise OSError("device unplugged")

        self.audio.on_stop_stream = unplugged
        code, _out, err = self.record(duration=0.01)
        self.assertEqual(code, 0)
        self.assertIn("device unplugged", err)
        self.assert_session_saved()
        self.assertTrue(all(s.closed for s in self.audio.streams))
        self.assertTrue(self.audio.terminated)


class TestFailedStart(CleanStopTestCase):
    """The mic opens and the system track refuses to."""

    def setUp(self):
        super().setUp()
        real_open = self.audio.open

        def open_all_but_loopback(*, input_device_index=None, **kwargs):
            if input_device_index == 1:
                raise OSError("Unanticipated host error")
            return real_open(**kwargs)

        self.audio.open = open_all_but_loopback

    def assert_nothing_left(self):
        self.assertEqual(len(self.audio.streams), 2)  # the keepalive and the mic
        self.assertTrue(all(s.closed for s in self.audio.streams), "a device was left open")
        self.assertTrue(self.audio.terminated)
        self.assertEqual(list(self.notes.iterdir()), [])

    def test_record_releases_the_mic_and_says_which_device_failed(self):
        code, out, err = self.record(duration=0.01)
        self.assertEqual(code, 2)
        self.assertIn('could not open the system device "Fake speakers [Loopback]"', err)
        self.assertIn("nothing is being recorded", err)
        self.assertNotIn("Recording...", out)
        self.assert_nothing_left()

    def test_live_releases_the_mic(self):
        import scribe.live.stream as stream_module

        class FakeLive:
            def __init__(self, *_args, **_kwargs):
                pass

            def attach(self, _recorder):
                pass

        self._patch(stream_module, "LiveTranscriber", FakeLive)
        code, _out, err = self.run_command(
            cli.cmd_live, title="Call", duration=0.01, template=None,
            context=None, no_suggest=True,
        )
        self.assertEqual(code, 2)
        self.assertIn("could not open the system device", err)
        self.assert_nothing_left()

    def test_web_ui_releases_the_mic_and_can_start_again(self):
        import scribe.server.recording as recording_module

        manager = recording_module.RecordingManager()
        with self.assertRaisesRegex(recording_module.RecordingError, "could not open the system"):
            manager.start(cli.load_config(), "Call", None)
        self.assertFalse(manager.is_recording)
        self.assert_nothing_left()

        del self.audio.open  # the device is free again
        manager.start(cli.load_config(), "Call", None)
        manager.stop()
        self.assert_session_saved()


class TestLiveStop(CleanStopTestCase):
    def test_details_are_on_disk_before_the_live_transcript_finishes(self):
        import scribe.live.stream as stream_module

        seen = []
        test = self

        class FakeLive:
            def __init__(self, *_args, **_kwargs):
                pass

            def attach(self, _recorder):
                pass

            def stop(self):
                seen.append(test.assert_session_saved())
                ctrl_c()
                return {"mic": {"windows": 1}}

        self._patch(stream_module, "LiveTranscriber", FakeLive)
        self.ctrl_c_while_recording()
        code, out, err = self.run_command(
            cli.cmd_live, title="Call", duration=None, template=None,
            context=None, no_suggest=True,
        )
        self.assertEqual(code, 0)
        self.assertIn("don't press Ctrl+C again", out)
        self.assertIn("Still saving", err)
        self.assertEqual(seen[0]["mode"], "live")
        self.assertNotIn("live_stats", seen[0])
        self.assertEqual(self.assert_session_saved()["live_stats"], {"mic": {"windows": 1}})


class TestServeStop(CleanStopTestCase):
    def test_stopping_the_web_ui_saves_a_running_recording(self):
        import scribe.server as server_module
        import scribe.server.recording as recording_module

        manager = recording_module.RecordingManager()
        self._patch(recording_module, "recorder_state", manager)
        self.audio.on_close = ctrl_c

        def serve(**_kwargs):
            manager.start(cli.load_config(), "Call", None)
            raise KeyboardInterrupt  # uvicorn re-raises Ctrl+C once it has shut down

        self._patch(server_module, "serve", serve)
        code, _out, err = self.run_command(cli.cmd_serve, host=None, port=None)
        self.assertEqual(code, 0)
        self.assertIn("Still saving", err)
        self.assertFalse(manager.is_recording)
        self.assert_session_saved()


if __name__ == "__main__":
    unittest.main()

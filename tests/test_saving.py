"""Tests for recordings that can't be written to disk (scribe/audio/saving.py).

The real DualRecorder runs against the fake PyAudio from test_clean_stop, with a
WAV file that starts failing partway through, the way a full disk does.
Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import errno
import json
import struct
import sys
import time
import unittest
import wave
from collections import namedtuple
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import scribe.audio.recorder as recorder_module  # noqa: E402
import scribe.audio.saving as saving  # noqa: E402
import scribe.server.recording as recording_module  # noqa: E402
import test_clean_stop as clean_stop  # noqa: E402
from scribe import cli  # noqa: E402

DISK_FULL = OSError(errno.ENOSPC, "No space left on device")
WRITES_THAT_FIT = 2  # of the 5 buffers of 0.1 s each fake device delivers


class SavingTestCase(clean_stop.CleanStopTestCase):
    def fail_writes(self, *labels, error=DISK_FULL):
        real_open = wave.open

        def open_wav(path, mode):
            wav = real_open(path, mode)
            if mode == "wb" and any(f"audio_{label}" in path for label in labels):
                real_write, written = wav.writeframes, []

                def writeframes(data):
                    if len(written) >= WRITES_THAT_FIT:
                        raise error
                    written.append(True)
                    real_write(data)

                wav.writeframes = writeframes
            return wav

        self._patch(recorder_module.wave, "open", open_wav)

    def session_meta(self):
        (session,) = self.notes.iterdir()
        return json.loads((session / "meta.json").read_text(encoding="utf-8"))


class TestRecordCommand(SavingTestCase):
    def test_a_full_disk_stops_the_recording_and_keeps_what_was_saved(self):
        self.fail_writes("mic", "system")
        code, _out, err = self.record()  # no duration, no Ctrl+C: it has to stop itself
        self.assertEqual(code, 1)
        self.assertIn("The mic track stopped saving at 00:00: the disk is full.", err)
        self.assertEqual(err.count("stopped saving"), 2, "each track is announced once")
        self.assertIn("nothing more can be saved", err)
        self.assertEqual(self.audio.wav_seconds(),
                         {"audio_mic.wav": 0.2, "audio_system.wav": 0.2})
        meta = self.session_meta()
        self.assertEqual(meta["duration_seconds"], 0.2)
        self.assertEqual(meta["tracks"]["mic"]["save_error"], "the disk is full")

    def test_one_failed_track_does_not_stop_the_other(self):
        self.fail_writes("system")
        code, out, err = self.record(duration=0.3)
        self.assertEqual(code, 1)
        self.assertIn("NOT SAVING", out)
        self.assertNotIn("The mic track stopped", err)
        self.assertEqual(self.audio.wav_seconds(),
                         {"audio_mic.wav": 0.5, "audio_system.wav": 0.2})

    def test_a_failure_while_closing_the_file_is_reported(self):
        real_open = wave.open

        def open_wav(path, mode):
            wav = real_open(path, mode)
            if mode != "wb":
                return wav
            real_close = wav.close

            def close():
                real_close()
                wav.close = lambda: None
                raise DISK_FULL

            wav.close = close
            return wav

        self._patch(recorder_module.wave, "open", open_wav)
        code, _out, err = self.record(duration=0.01)
        self.assertEqual(code, 1)
        self.assertIn("the disk is full", err)
        self.assertTrue(self.audio.terminated)
        self.assertEqual(self.session_meta()["status"], "recorded")

    def test_details_that_cannot_be_written_do_not_hide_the_audio(self):
        def write_meta(*_args, **_kwargs):
            raise DISK_FULL

        self._patch(cli, "write_meta", write_meta)
        code, out, err = self.record(duration=0.01)
        self.assertEqual(code, 1)
        self.assertIn("couldn't save the session's title", err)
        self.assertIn("scribe process", out)

    def test_a_notes_folder_that_cannot_be_created_is_explained(self):
        self.notes.write_text("a file where the folder should be")
        code, _out, err = self.record(duration=0.01)
        self.assertEqual(code, 2)
        self.assertIn("nothing is being recorded", err)
        self.assertIn("paths.notes_dir", err)
        self.assertEqual(self.audio.streams, [])


class TestRecorder(SavingTestCase):
    def test_queue_is_emptied_and_the_clock_stops_after_a_failure(self):
        self.fail_writes("mic", "system")
        recorder = recorder_module.DualRecorder(self.root / "s")
        recorder.start()
        for track in recorder.tracks:
            track.buffers.put(None)
            track.writer.join(timeout=5)
            self.assertTrue(track.buffers.empty())
            self.assertEqual(track.level(), 0.0)
        self.assertFalse(recorder.saving)
        self.assertEqual(recorder.elapsed(), recorder.elapsed())
        recorder.stop()


class TestWebUI(SavingTestCase):
    def test_status_and_stop_report_the_failure(self):
        self.fail_writes("mic", "system")
        manager = recording_module.RecordingManager()
        manager.start(cli.load_config(), "Call", None)
        for _ in range(100):  # the writer threads need a moment
            if not manager.status()["saving"]:
                break
            time.sleep(0.02)
        status = manager.status()
        self.assertFalse(status["saving"])
        self.assertEqual(len(status["save_errors"]), 2)
        self.assertEqual([t["saving"] for t in status["tracks"]], [False, False])
        self.assertIn("the disk is full", manager.stop()["warnings"][0])

    def test_a_notes_folder_that_cannot_be_created_is_explained(self):
        self.notes.write_text("a file where the folder should be")
        manager = recording_module.RecordingManager()
        with self.assertRaisesRegex(recording_module.RecordingError, "can't create a folder"):
            manager.start(cli.load_config(), "Call", None)


class TestMessages(unittest.TestCase):
    def test_reasons(self):
        self.assertEqual(saving.describe_save_error(DISK_FULL), "the disk is full")
        windows = OSError("There is not enough space on the disk")
        windows.winerror = 112
        self.assertEqual(saving.describe_save_error(windows), "the disk is full")
        self.assertIn("4 GB", saving.describe_save_error(struct.error("'L' format")))
        self.assertEqual(saving.describe_save_error(OSError("drive removed")), "drive removed")

    def test_low_space(self):
        Usage = namedtuple("Usage", "total used free")
        original = saving.shutil.disk_usage
        self.addCleanup(setattr, saving.shutil, "disk_usage", original)
        rate = 2 * 48000 * 2 * 2  # two stereo tracks at 48 kHz

        saving.shutil.disk_usage = lambda _p: Usage(0, 0, rate * 3600)
        self.assertEqual(
            saving.low_space_warning(Path("."), rate),
            "Low disk space: 1.4 GB free, room for about 60 minutes of recording.",
        )
        saving.shutil.disk_usage = lambda _p: Usage(0, 0, rate * 3600 * 2)
        self.assertIsNone(saving.low_space_warning(Path("."), rate))

        def unavailable(_path):
            raise OSError

        saving.shutil.disk_usage = unavailable
        self.assertIsNone(saving.low_space_warning(Path("."), rate))


if __name__ == "__main__":
    unittest.main()

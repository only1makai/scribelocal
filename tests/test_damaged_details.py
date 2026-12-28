"""Tests for session details that are damaged, and for never damaging them (scribe/files.py).

Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scribe import files  # noqa: E402
from scribe.files import write_text_safely  # noqa: E402
from scribe.session import list_sessions, read_meta, write_meta  # noqa: E402


class TestDamagedDetails(unittest.TestCase):
    DAMAGED = {"empty": b"", "cut short": b'{"title": "Bud', "not text": b"\xff\xfe\x00", "a list": b"[]"}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.notes = Path(tmp.name)

    def _session(self, name, contents):
        session = self.notes / name
        session.mkdir()
        (session / "audio_mic.wav").write_bytes(b"RIFF")
        (session / "meta.json").write_bytes(contents)
        return session

    def test_a_damaged_session_is_listed_and_does_not_hide_the_others(self):
        self._session("2026-01-01_0900_good", b'{"title": "Good"}')
        for name, contents in self.DAMAGED.items():
            self._session(f"2026-01-02_0900_{name}", contents)
        sessions = {s["name"]: s for s in list_sessions(self.notes)}
        self.assertEqual(len(sessions), 1 + len(self.DAMAGED))
        self.assertEqual(sessions["2026-01-01_0900_good"]["title"], "Good")
        damaged = sessions["2026-01-02_0900_cut short"]
        self.assertEqual(damaged["title"], damaged["name"])
        self.assertTrue(damaged["recorded"])

    def test_writing_over_damaged_details_keeps_a_copy(self):
        session = self._session("s", self.DAMAGED["cut short"])
        write_meta(session, status="transcribed")
        self.assertEqual(read_meta(session)["status"], "transcribed")
        self.assertEqual((session / "meta.damaged.json").read_bytes(), self.DAMAGED["cut short"])

    def test_writing_over_an_empty_file_keeps_nothing(self):
        session = self._session("s", b"")
        write_meta(session, status="transcribed")
        self.assertFalse((session / "meta.damaged.json").exists())


class TestWriteTextSafely(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "transcript.md"
        self.path.write_text("old", encoding="utf-8")

    def _replace_with(self, replacement):
        self.addCleanup(setattr, files.os, "replace", files.os.replace)
        files.os.replace = replacement

    def test_replaces_the_contents(self):
        write_text_safely(self.path, "né – new")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "né – new")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_a_failure_keeps_the_old_contents(self):
        def full(*_args):
            raise OSError("No space left on device")

        self._replace_with(full)
        with self.assertRaises(OSError):
            write_text_safely(self.path, "new")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "old")
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_waits_for_a_file_another_program_has_open(self):
        real, attempts = files.os.replace, []

        def busy_twice(source, target):
            attempts.append(target)
            if len(attempts) < 3:
                raise PermissionError("in use")
            real(source, target)

        self._replace_with(busy_twice)
        write_text_safely(self.path, "new")
        self.assertEqual(self.path.read_text(encoding="utf-8"), "new")


if __name__ == "__main__":
    unittest.main()

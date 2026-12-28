"""Tests for finding a session from what the user typed (session.resolve_session).

Run with:  python -m unittest discover tests
"""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scribe.session import resolve_session  # noqa: E402


class TestResolveSession(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.notes = self.root / "notes"
        self.week3 = self._make("2026-01-01_0900_cse-101-week-3")
        self.week4 = self._make("2026-01-08_0900_cse-101-week-4")
        self.demo = self._make("2026-01-09_0900_demo")

    def _make(self, name):
        session = self.notes / name
        session.mkdir(parents=True)
        return session

    def find(self, token):
        return resolve_session(self.notes, token)

    def test_original_title_with_slashes_spaces_and_capitals(self):
        self.assertEqual(self.find("CSE 101 / Week 3"), self.week3)
        self.assertEqual(self.find("CSE 101/Week 4"), self.week4)

    def test_exact_name_prefix_and_part(self):
        self.assertEqual(self.find(self.week3.name), self.week3)
        self.assertEqual(self.find("2026-01-08"), self.week4)
        self.assertEqual(self.find("week-4"), self.week4)

    def test_several_matches_are_listed_not_guessed(self):
        with self.assertRaisesRegex(FileNotFoundError, "matches 2 sessions"):
            self.find("CSE 101 /")

    def test_no_match(self):
        for token in ("biology", "???"):
            with self.assertRaisesRegex(FileNotFoundError, "no session matching"):
                self.find(token)

    def test_an_unrelated_folder_here_does_not_win_over_a_session(self):
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        (self.root / "demo").mkdir()
        self.assertEqual(self.find("demo"), self.demo)

    def test_a_path_to_a_session_kept_elsewhere(self):
        elsewhere = self.root / "elsewhere"
        elsewhere.mkdir()
        self.assertEqual(self.find(str(elsewhere)), elsewhere)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.root)
        (elsewhere / "audio_mic.wav").write_bytes(b"RIFF")
        self.assertEqual(self.find("elsewhere"), Path("elsewhere"))


if __name__ == "__main__":
    unittest.main()

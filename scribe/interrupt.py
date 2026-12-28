"""Ctrl+C handling for recordings: the first press asks to stop, later ones wait.

Python's default is to raise KeyboardInterrupt wherever the main thread happens
to be. While a recording is being saved that can be the middle of closing an
audio stream, and everything after that point is skipped: meta.json never gets
written, so the session loses its title, start time and duration.
"""

from __future__ import annotations

import signal
import sys
import threading


class StopOnCtrlC:
    """Turn Ctrl+C into a flag for the length of a `with` block.

    The caller polls `requested`, then sets `saving` once it starts finalizing.
    Nothing is raised in either state, so no step of the save can be skipped.
    Ctrl+Break is left alone on purpose: it still ends the process on Windows if
    an audio driver ever hangs.
    """

    def __init__(self) -> None:
        self.requested = False
        self.saving = False
        self._installed = False
        self._previous = None

    def __enter__(self) -> "StopOnCtrlC":
        # Python only allows signal handlers to be set from the main thread, and
        # only the main thread ever receives KeyboardInterrupt.
        if threading.current_thread() is threading.main_thread():
            self._previous = signal.signal(signal.SIGINT, self._handle)
            self._installed = True
        return self

    def __exit__(self, *_exc) -> None:
        if self._installed:
            # None means the old handler wasn't set from Python and can't be
            # put back; the OS default is the closest equivalent.
            previous = signal.SIG_DFL if self._previous is None else self._previous
            signal.signal(signal.SIGINT, previous)

    def _handle(self, _signum, _frame) -> None:
        self.requested = True
        if self.saving:
            try:
                print("\nStill saving, please wait...", file=sys.stderr, flush=True)
            except RuntimeError:
                pass  # interrupted a print() already in progress on this stream

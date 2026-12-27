"""Notices when a track that should be recording sound is recording nothing.

A wrong device, a muted mic or a dead loopback still produces a WAV of the right
length, so the only sign during a recording is a level meter that doesn't move.
This turns that into something that asks for attention.

Pure bookkeeping: no audio, threads or printing, and every method takes the
current time, so tests can run an hour-long lecture in a loop.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass


@dataclass
class SilenceSettings:
    warn_seconds: float = 30.0  # silence before the first warning; 0 = never warn
    threshold_dbfs: float = -60.0  # peaks below this count as silence
    repeat_seconds: float = 300.0  # minimum gap between warnings for one track

    @classmethod
    def from_config(cls, cfg) -> "SilenceSettings":
        d = cls()

        def number(key: str, default: float, if_null: float) -> float:
            value = cfg.get(key, default)
            return float(if_null if value is None else value)

        return cls(
            # A blank warn_seconds reads as "no warning", not as the default.
            warn_seconds=number("audio.silence_warn_seconds", d.warn_seconds, 0.0),
            threshold_dbfs=number(
                "audio.silence_threshold_dbfs", d.threshold_dbfs, d.threshold_dbfs
            ),
            repeat_seconds=number(
                "audio.silence_repeat_seconds", d.repeat_seconds, d.repeat_seconds
            ),
        )


class SilenceMonitor:
    """Tracks how long one track has gone without sound.

    Works from the time of the last audible buffer rather than by counting
    silent ones: a stream that stops delivering buffers altogether is just as
    dead as one delivering zeros, and only the clock sees both.
    """

    def __init__(self, settings: SilenceSettings | None = None):
        self.settings = settings or SilenceSettings()
        self._threshold = math.pow(10.0, self.settings.threshold_dbfs / 20.0)
        self._started: float | None = None
        self._last_sound: float | None = None
        self._last_warning: float | None = None
        self._announced = False  # the current silence has been warned about

    def start(self, now: float | None = None) -> None:
        self._started = time.monotonic() if now is None else now

    def hear(self, peak: float, now: float | None = None) -> None:
        """Feed one buffer's peak (0..1). Runs on the audio callback thread, so
        it only compares and assigns."""
        if peak >= self._threshold:
            self._last_sound = time.monotonic() if now is None else now

    @property
    def heard_anything(self) -> bool:
        return self._last_sound is not None

    def silent_for(self, now: float | None = None) -> float:
        since = self._last_sound if self._last_sound is not None else self._started
        if since is None:
            return 0.0
        return max(0.0, (time.monotonic() if now is None else now) - since)

    def is_silent(self, now: float | None = None) -> bool:
        """True once the silence has lasted long enough to be worth a warning."""
        warn_after = self.settings.warn_seconds
        return warn_after > 0 and self.silent_for(now) >= warn_after

    def poll(self, now: float | None = None) -> str | None:
        """What to announce right now: "silent", "back" or None.

        Warnings stay repeat_seconds apart even when sound comes and goes in
        between, so an ordinary call with long pauses doesn't fill the screen.
        """
        now = time.monotonic() if now is None else now
        if not self.is_silent(now):
            if self._announced:
                self._announced = False
                return "back"
            return None
        if (
            self._last_warning is not None
            and now - self._last_warning < self.settings.repeat_seconds
        ):
            return None
        self._last_warning = now
        self._announced = True
        return "silent"


_HINTS = {
    "mic": "If someone is talking, check that the mic isn't muted and is the right device.",
    "system": "If something is playing, it is probably going to a different device.",
}


def silence_warning(label: str, device_name: str) -> str:
    return f'No sound on the {label} track ("{device_name}"). {_HINTS.get(label, "")}'.rstrip()


def silent_recording_warnings(tracks) -> list[str]:
    """One line per track that never picked up any sound. Call before stop()."""
    return [
        f'The {t.label} track ("{t.device.name}") picked up no sound at all in this recording.'
        for t in tracks
        if t.silence.settings.warn_seconds > 0 and not t.silence.heard_anything
    ]

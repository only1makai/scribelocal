"""What to say when a recording can't be written to disk.

A failed write doesn't stop the audio device, so without this the timer and
level meters keep moving over a recording that ended minutes ago.
"""

from __future__ import annotations

import errno
import shutil
import struct
from pathlib import Path

SAMPLE_WIDTH = 2  # bytes per sample; every track is recorded as 16-bit
LOW_SPACE_HOURS = 2.0  # warn when there is room for less than this

_DISK_FULL_WINERRORS = {39, 112}  # ERROR_HANDLE_DISK_FULL, ERROR_DISK_FULL


def describe_save_error(exc: Exception) -> str:
    if isinstance(exc, struct.error):
        # The wave module fails to pack a length that no longer fits its header.
        return "the file reached 4 GB, the most a WAV file can hold"
    if isinstance(exc, OSError) and (
        exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) in _DISK_FULL_WINERRORS
    ):
        return "the disk is full"
    return str(exc) or type(exc).__name__


def save_failure_warnings(tracks) -> list[str]:
    """One line per track that stopped being saved partway through."""
    out = []
    for track in tracks:
        if track.save_error is None:
            continue
        mins, secs = divmod(int(track.saved_seconds()), 60)
        out.append(
            f"The {track.label} track stopped saving at {mins:02d}:{secs:02d}: "
            f"{track.save_error}. Sound before that is kept."
        )
    return out


def low_space_warning(folder: Path, bytes_per_second: float) -> str | None:
    """Warn when the drive can't hold a long call. None if there is room, or no way to tell."""
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return None
    seconds = free / bytes_per_second
    if seconds >= LOW_SPACE_HOURS * 3600:
        return None
    return (
        f"Low disk space: {free / 1e9:.1f} GB free, room for about "
        f"{int(seconds // 60)} minutes of recording."
    )

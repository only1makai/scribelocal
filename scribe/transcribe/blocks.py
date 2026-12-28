"""Read a recording in blocks, so memory doesn't grow with its length.

Given a file name, faster-whisper decodes the whole recording and computes its
spectrogram in one go. That costs gigabytes for a long call, on top of the
model. Handing it about ten minutes at a time keeps the cost of a two-hour
recording the same as that of a ten-minute one.

Blocks are cut at the quietest moment near their end, so a cut lands in a pause
and not in the middle of a word.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import numpy as np

SAMPLE_RATE = 16000  # what whisper works in
BLOCK_SECONDS = 600.0
CUT_SEARCH_SECONDS = 30.0  # how far back from a block's end to look for a pause
_PAUSE_SECONDS = 0.5


def quietest_cut(samples: np.ndarray, search_from: int, pause: int) -> int:
    """Index of the middle of the quietest `pause`-long stretch after `search_from`."""
    tail = samples[search_from:].astype(np.float64)
    if tail.size <= pause:
        return samples.size
    energy = np.concatenate([[0.0], np.cumsum(tail**2)])
    return search_from + int(np.argmin(energy[pause:] - energy[:-pause])) + pause // 2


def _open(path: Path):
    import av  # provided by faster-whisper

    try:
        # Phone recordings can carry tags that aren't valid text.
        return av.open(str(path), metadata_errors="ignore")
    except TypeError:  # PyAV 19 removed the option
        return av.open(str(path))


def audio_seconds(path: Path) -> float:
    """Length of the recording as its file header states it, or 0.0 if it doesn't."""
    with _open(path) as container:
        return (container.duration or 0) / 1_000_000


def _decode(path: Path) -> Iterator[np.ndarray]:
    """Yield the file as 16 kHz mono int16, the same samples faster-whisper decodes."""
    import av

    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
    with _open(path) as container:
        frames = container.decode(audio=0)
        while True:
            try:
                frame = next(frames)
            except StopIteration:
                break
            except av.error.InvalidDataError:
                continue  # skip a damaged packet and keep the rest of the call
            frame.pts = None  # imported files can have gaps the resampler rejects
            for out in resampler.resample(frame):
                yield out.to_ndarray().reshape(-1)
    for out in resampler.resample(None):  # flush
        yield out.to_ndarray().reshape(-1)


def read_blocks(
    path: Path,
    block_seconds: float = BLOCK_SECONDS,
    search_seconds: float = CUT_SEARCH_SECONDS,
) -> Iterator[tuple[float, np.ndarray]]:
    """Yield (start in seconds, float32 samples) for each block of the recording.

    Every sample appears in exactly one block, and a recording shorter than one
    block comes back whole.
    """
    block = int(block_seconds * SAMPLE_RATE)
    search_from = block - int(search_seconds * SAMPLE_RATE)
    pause = int(_PAUSE_SECONDS * SAMPLE_RATE)
    pending: list[np.ndarray] = []
    pending_size = 0
    start = 0

    for chunk in _decode(path):
        pending.append(chunk)
        pending_size += chunk.size
        while pending_size > block:
            samples = np.concatenate(pending)
            cut = quietest_cut(samples[:block], search_from, pause)
            yield start / SAMPLE_RATE, samples[:cut].astype(np.float32) / 32768.0
            start += cut
            pending = [samples[cut:].copy()]  # a copy, so the block itself is freed
            pending_size -= cut
    if pending_size:
        yield start / SAMPLE_RATE, np.concatenate(pending).astype(np.float32) / 32768.0

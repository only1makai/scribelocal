"""Turn a device's audio into the 16 kHz mono that recordings are saved as.

Whisper works on 16 kHz mono whatever it is given, so saving more than that
only fills the disk. This runs in the recorder's writer threads, one per track,
while recording. It needs only numpy: recording has to work without the
`transcribe` extra, which is where PyAV comes from.
"""

from __future__ import annotations

from math import ceil, gcd

import numpy as np

SAVED_RATE = 16000  # Hz

# The filter keeps speech up to 7 kHz untouched and has removed everything that
# would fold back into the recording as noise by 8 kHz, half the saved rate.
_CUTOFF = 7500 / 8000
_HALF_WIDTH = 40  # samples either side, at the lower of the two rates
_KAISER_BETA = 8.0  # about 80 dB of rejection, near the floor of 16-bit audio


class MonoResampler:
    """Converts 16-bit PCM, one buffer at a time, to 16 kHz mono.

    Output sample n is the sound at exactly n / 16000 seconds of input: the
    filter is centred on that instant, so it adds no delay, and positions are
    whole-number arithmetic on the count of samples so far, so nothing drifts
    over a long call. That is what keeps two tracks lined up when their devices
    run at different rates.
    """

    def __init__(self, rate: int, channels: int):
        self._channels = channels
        divisor = gcd(rate, SAVED_RATE)
        self._up = SAVED_RATE // divisor
        self._down = rate // divisor
        self._passthrough = rate == SAVED_RATE
        if self._passthrough:
            return

        lower = min(rate, SAVED_RATE)
        self._half = ceil(_HALF_WIDTH * rate / lower)
        # One row of weights for each position an output sample can fall at
        # between two input samples.
        offsets = np.arange(-self._half + 1, self._half + 1)
        distance = offsets - np.arange(self._up)[:, None] / self._up
        cutoff = _CUTOFF * lower / rate
        window = np.i0(
            _KAISER_BETA * np.sqrt(np.clip(1 - (distance / self._half) ** 2, 0, None))
        )
        weights = np.sinc(cutoff * distance) * window
        self._weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)

        # Silence stands in for the sound before the first sample.
        self._pending = np.zeros(self._half - 1, dtype=np.float32)
        self._pending_start = -(self._half - 1)  # input position of _pending[0]
        self._received = 0
        self._produced = 0

    def feed(self, pcm: bytes) -> bytes:
        """Convert one buffer. The last few milliseconds wait for the next one."""
        samples = np.frombuffer(pcm, dtype=np.int16)
        if self._passthrough and self._channels == 1:
            return pcm
        mono = samples.reshape(-1, self._channels).mean(axis=1, dtype=np.float32)
        if self._passthrough:
            return _to_pcm(mono)
        self._received += mono.size
        self._pending = np.concatenate([self._pending, mono])
        # An output sample needs _half input samples after its own position.
        return self._produce(self._outputs_before(self._received - self._half))

    def finish(self) -> bytes:
        """The end of the recording, still waiting for sound that won't come."""
        if self._passthrough:
            return b""
        self._pending = np.concatenate(
            [self._pending, np.zeros(self._half, dtype=np.float32)]
        )
        return self._produce(self._outputs_before(self._received))

    def _outputs_before(self, position: int) -> int:
        """How many output samples fall before this input position."""
        return max(0, -(-position * self._up // self._down))

    def _produce(self, until: int) -> bytes:
        if until <= self._produced:
            return b""
        scaled = np.arange(self._produced, until, dtype=np.int64) * self._down
        first = scaled // self._up - self._half + 1 - self._pending_start
        windows = np.lib.stride_tricks.sliding_window_view(self._pending, 2 * self._half)
        out = np.einsum("ij,ij->i", windows[first], self._weights[scaled % self._up])

        self._produced = until
        keep_from = until * self._down // self._up - self._half + 1
        used = min(max(0, keep_from - self._pending_start), self._pending.size)
        self._pending = self._pending[used:].copy()
        self._pending_start += used
        return _to_pcm(out)


def _to_pcm(samples: np.ndarray) -> bytes:
    return np.clip(np.rint(samples), -32768, 32767).astype(np.int16).tobytes()

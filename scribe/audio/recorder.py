"""Dual-track recorder: microphone + WASAPI loopback, chunked WAV writing.

Each track runs its own PyAudio callback stream. Callbacks push raw buffers
onto a queue; a writer thread drains the queue, converts it to 16 kHz mono and
appends it to a wave file, so audio is never held in memory beyond a few buffers
(safe for 1-2 hr sessions).
"""

from __future__ import annotations

import queue
import sys
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pyaudiowpatch as pyaudio

from .devices import DeviceInfo, get_default_loopback, get_default_mic
from .resample import SAVED_RATE, MonoResampler
from .saving import SAMPLE_WIDTH, describe_save_error, low_space_warning
from .silence import SilenceMonitor, SilenceSettings

SAMPLE_FORMAT = pyaudio.paInt16


@dataclass
class Track:
    label: str  # "mic" or "system"
    device: DeviceInfo
    path: Path
    stream: pyaudio.Stream | None = None
    wav: wave.Wave_write | None = None
    buffers: "queue.Queue[bytes | None]" = field(default_factory=queue.Queue)
    writer: threading.Thread | None = None
    frames_written: int = 0  # at SAVED_RATE, not the device's rate
    peak: float = 0.0  # 0..1, decays; read by UI/CLI for level meters
    silence: SilenceMonitor = field(default_factory=SilenceMonitor)
    save_error: str | None = None  # why writing stopped; None while it works
    save_failed_at: float | None = None

    @property
    def channels(self) -> int:
        return min(2, self.device.channels)

    def level(self) -> float:
        return self.peak if self.save_error is None else 0.0

    def saved_seconds(self) -> float:
        return self.frames_written / SAVED_RATE

    def save_failed(self, exc: Exception) -> None:
        if self.save_error is None:
            self.save_failed_at = time.time()
            self.save_error = describe_save_error(exc)


class DualRecorder:
    """Records mic and system audio to <session_dir>/audio_mic.wav and
    audio_system.wav. If no loopback device is found, records mic only and
    sets .warning."""

    def __init__(
        self,
        session_dir: Path,
        mic_device: int | str | None = None,
        loopback_device: int | str | None = None,
        chunk_frames: int = 4096,
        silence: SilenceSettings | None = None,
    ):
        self.session_dir = session_dir
        self.chunk_frames = chunk_frames
        self.warning: str | None = None
        self.started_at: float | None = None
        self._p = pyaudio.PyAudio()
        self._keepalive: pyaudio.Stream | None = None
        self.tracks: list[Track] = []

        try:
            mic = get_default_mic(self._p, mic_device)
            loopback = get_default_loopback(self._p, loopback_device)
        except Exception:
            # Nothing has been opened yet, but PortAudio has been initialised;
            # a recorder that never constructs is never stop()ped, so release
            # it here rather than leak it for the life of the process.
            self._p.terminate()
            raise

        self.tracks.append(Track(
            "mic", mic, session_dir / "audio_mic.wav", silence=SilenceMonitor(silence)
        ))
        if loopback is None:
            self.warning = (
                "No WASAPI loopback device found - recording microphone only. "
                "The other side of calls will NOT be captured."
            )
        else:
            self.tracks.append(Track(
                "system", loopback, session_dir / "audio_system.wav",
                silence=SilenceMonitor(silence),
            ))

        low_space = low_space_warning(
            session_dir, len(self.tracks) * SAVED_RATE * SAMPLE_WIDTH
        )
        if low_space:
            self.warning = f"{self.warning} {low_space}" if self.warning else low_space

    @property
    def saving(self) -> bool:
        """False once no track is reaching the disk any more."""
        return any(t.save_error is None for t in self.tracks)

    def start(self) -> None:
        """Open every device and start recording, or raise with nothing left running."""
        self.session_dir.mkdir(parents=True, exist_ok=True)
        try:
            if any(t.label == "system" for t in self.tracks):
                self._start_keepalive()
            for track in self.tracks:
                self._open_track(track)
        except BaseException:
            self._abandon()
            raise
        # Audio has been queueing since each stream opened. Writing starts only
        # now, so a start that fails has put no sound on disk.
        for track in self.tracks:
            track.writer.start()
        self.started_at = time.time()

    def _abandon(self) -> None:
        """Undo a start() that failed partway.

        One device refusing to open doesn't stop the others: without this the
        microphone would keep recording after the user was told it hadn't started.
        """
        self._release_devices()
        for track in self.tracks:
            if track.wav is not None:
                self._release(track.wav.close)
                track.path.unlink(missing_ok=True)  # a header and no audio

    def _start_keepalive(self) -> None:
        """Play continuous silence to the default output.

        WASAPI loopback only delivers packets while the endpoint is rendering;
        without this, the system track would start late and skip silent gaps,
        drifting out of sync with the mic track.
        """

        def silence(in_data, frame_count, time_info, status):
            return (b"\x00" * frame_count * SAMPLE_WIDTH * 2, pyaudio.paContinue)

        try:
            out = self._p.get_default_output_device_info()
            self._keepalive = self._p.open(
                format=SAMPLE_FORMAT,
                channels=2,
                rate=int(out["defaultSampleRate"]),
                output=True,
                output_device_index=out["index"],
                frames_per_buffer=self.chunk_frames,
                stream_callback=silence,
            )
        except OSError:
            self.warning = (
                (self.warning + " " if self.warning else "")
                + "Could not start silence keepalive - system track may drop silent gaps."
            )

    def _open_track(self, track: Track) -> None:
        channels = track.channels
        wav = wave.open(str(track.path), "wb")
        wav.setnchannels(1)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(SAVED_RATE)
        track.wav = wav
        resampler = MonoResampler(track.device.sample_rate, channels)

        def writer() -> None:
            while True:
                buf = track.buffers.get()
                # After a failure, keep emptying the queue, or it would grow in RAM.
                if track.save_error is None:
                    try:
                        saved = resampler.finish() if buf is None else resampler.feed(buf)
                        wav.writeframes(saved)  # appends to disk; nothing accumulates in RAM
                        track.frames_written += len(saved) // SAMPLE_WIDTH
                    except Exception as exc:
                        track.save_failed(exc)
                if buf is None:
                    break

        track.writer = threading.Thread(target=writer, name=f"writer-{track.label}", daemon=True)

        def callback(in_data, frame_count, time_info, status):
            track.buffers.put(in_data)
            if in_data:
                samples = np.frombuffer(in_data, dtype=np.int16)
                peak = float(np.abs(samples).max()) / 32768 if samples.size else 0.0
            else:
                peak = 0.0
            track.silence.hear(peak)
            track.peak = max(peak, track.peak * 0.8)  # decay for a readable meter
            return (None, pyaudio.paContinue)

        track.silence.start()
        try:
            track.stream = self._p.open(
                format=SAMPLE_FORMAT,
                channels=channels,
                rate=track.device.sample_rate,
                input=True,
                input_device_index=track.device.index,
                frames_per_buffer=self.chunk_frames,
                stream_callback=callback,
            )
        except OSError as exc:
            raise OSError(
                f'could not open the {track.label} device "{track.device.name}" ({exc}). '
                f"Another program may be using it, or Windows privacy settings may be "
                f"blocking microphone access for desktop apps."
            ) from exc

    def elapsed(self) -> float:
        """Seconds since the start, stopping where saving stopped."""
        if not self.started_at:
            return 0.0
        end = time.time() if self.saving else max(t.save_failed_at for t in self.tracks)
        return end - self.started_at

    def stop(self) -> dict:
        """Flush writers, close files, then stop streams. Returns per-track stats.

        The WAVs are finished before any stream is touched: closing a stream
        calls into the audio driver, which is the step that can fail or hang,
        and by then the recording is already safe on disk.
        """
        for track in self.tracks:
            track.buffers.put(None)  # sentinel: drain queue, then exit
        for track in self.tracks:
            if track.writer is not None:
                track.writer.join(timeout=10)
            if track.wav is not None:
                try:
                    track.wav.close()
                except Exception as exc:  # the last buffered bytes didn't fit
                    track.save_failed(exc)
        self._release_devices()
        return {
            track.label: {
                "path": str(track.path),
                "device": track.device.name,
                "sample_rate": SAVED_RATE,
                "device_sample_rate": track.device.sample_rate,
                "seconds": round(track.saved_seconds(), 2),
                **({"save_error": track.save_error} if track.save_error else {}),
            }
            for track in self.tracks
        }

    def _release_devices(self) -> None:
        for stream in [t.stream for t in self.tracks] + [self._keepalive]:
            if stream is not None:
                self._release(stream.stop_stream)
                self._release(stream.close)
        self._release(self._p.terminate)

    @staticmethod
    def _release(step) -> None:
        """Run one teardown step without letting its failure skip the rest.

        A device unplugged mid-call raises here. The audio is already saved, so
        that must not cost the caller the stats it writes to meta.json.
        """
        try:
            step()
        except Exception as exc:
            print(f"\nWARNING: recording did not close cleanly: {exc}", file=sys.stderr)

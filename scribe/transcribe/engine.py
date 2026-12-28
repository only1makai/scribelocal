"""faster-whisper wrapper: one WAV in, a list of Segments out.

The model is loaded once per process and reused across tracks - loading `medium`
twice would double both the wait and the memory for no benefit.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from ..config import WHISPER_MODELS
from .blocks import audio_seconds, read_blocks
from .segments import Segment

_MODEL_CACHE: dict[tuple[str, str, str], object] = {}

# How each layer words an allocation failure: ctranslate2's math library, numpy,
# C++ on Linux, C++ on Windows, and CUDA. Matched as text because most of them
# reach Python as a plain RuntimeError.
_MEMORY_ERROR_TEXT = (
    "failed to allocate memory",
    "unable to allocate",
    "bad_alloc",
    "bad allocation",
    "out of memory",
)

ProgressFn = Callable[[str, float, float], None]  # (track label, seconds done, duration)


class TranscriptionError(RuntimeError):
    """Raised when the transcription backend is missing or fails."""


class NotEnoughMemoryError(TranscriptionError):
    """Raised when the computer has too little free memory to transcribe."""


def _is_memory_error(exc: BaseException) -> bool:
    text = str(exc).lower()
    return isinstance(exc, MemoryError) or any(t in text for t in _MEMORY_ERROR_TEXT)


def _not_enough_memory(doing: str, exc: BaseException) -> NotEnoughMemoryError:
    return NotEnoughMemoryError(
        f"not enough free memory to {doing} ({exc}). "
        f"Close other programs and try again, or use a smaller whisper model."
    )


def smaller_model(model_size: str) -> str | None:
    """The next model down, or None for the smallest or one we don't know."""
    if model_size not in WHISPER_MODELS[1:]:
        return None
    return WHISPER_MODELS[WHISPER_MODELS.index(model_size) - 1]


def load_model(model_size: str, device: str = "auto", compute_type: str = "auto"):
    """Load (and cache) a faster-whisper model."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - depends on install extras
        raise TranscriptionError(
            "faster-whisper is not installed. Install it with:\n"
            '  pip install -e ".[transcribe]"'
        ) from exc

    # faster-whisper spells these differently from our config vocabulary.
    ct2_compute = "default" if compute_type == "auto" else compute_type
    key = (model_size, device, ct2_compute)
    if key not in _MODEL_CACHE:
        try:
            _MODEL_CACHE[key] = WhisperModel(model_size, device=device, compute_type=ct2_compute)
        except Exception as exc:  # model download / CUDA / compute-type failures
            if _is_memory_error(exc):
                raise _not_enough_memory(f"load whisper model '{model_size}'", exc) from exc
            raise TranscriptionError(
                f"could not load whisper model '{model_size}' "
                f"(device={device}, compute_type={ct2_compute}): {exc}"
            ) from exc
    return _MODEL_CACHE[key]


def transcribe_track(
    wav_path: Path,
    label: str,
    speaker: str,
    *,
    model_size: str = "medium",
    device: str = "auto",
    compute_type: str = "auto",
    language: str | None = None,
    vad_filter: bool = True,
    on_progress: ProgressFn | None = None,
    notify: Callable[[str], None] | None = None,
) -> list[Segment]:
    """Transcribe one track. `label` is "mic"/"system", `speaker` the display name.

    The recording is transcribed in blocks (see blocks.py), so memory use depends
    on the model and not on how long the call was.
    """
    if not wav_path.exists():
        raise TranscriptionError(f"missing audio file: {wav_path}")

    model = load_model(model_size, device, compute_type)
    segments: list[Segment] = []
    try:
        duration = audio_seconds(wav_path)
        for offset, audio in read_blocks(wav_path):
            if offset and notify is not None:
                notify(f"  [{label}] {offset / 60:.0f} of {duration / 60:.0f} min done")
            raw_segments, info = model.transcribe(
                audio,
                language=language,
                vad_filter=vad_filter,
                beam_size=5,
                word_timestamps=False,
            )
            # raw_segments is a generator - work is done lazily as we iterate, so
            # the loop has to be inside the try for its failures to be reported.
            for raw in raw_segments:
                text = (raw.text or "").strip()
                if not text:
                    continue
                segments.append(
                    Segment(
                        track=label,
                        speaker=speaker,
                        start=offset + float(raw.start),
                        end=offset + float(raw.end),
                        text=text,
                        avg_logprob=getattr(raw, "avg_logprob", None),
                        no_speech_prob=getattr(raw, "no_speech_prob", None),
                    )
                )
                if on_progress is not None:
                    on_progress(label, offset + float(raw.end), duration)
            # Autodetect once, from the first block that has speech in it, so one
            # recording can't switch language partway through.
            if language is None and getattr(info, "duration_after_vad", 0):
                language = info.language
    except Exception as exc:
        if _is_memory_error(exc):
            raise _not_enough_memory(f"transcribe {wav_path.name}", exc) from exc
        raise TranscriptionError(f"transcription failed for {wav_path.name}: {exc}") from exc
    return segments

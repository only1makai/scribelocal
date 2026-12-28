"""Session folders under notes_dir: YYYY-MM-DD_HHMM_<title>/ with meta.json."""

from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path

from . import __version__
from .files import write_text_safely


def slugify(title: str) -> str:
    slug = re.sub(r"[^\w\-]+", "-", title.strip()).strip("-").lower()
    return slug or "untitled"


def create_session_dir(notes_dir: Path, title: str, when: datetime | None = None) -> Path:
    """Create a new session folder named `YYYY-MM-DD_HHMM_<slug>`.

    `when` overrides the timestamp - imported recordings are stamped with when
    they were actually recorded, not when they happened to be noticed.

    An existing folder is never reused: the recorder opens its WAVs for writing,
    so sharing one would erase the recording already in it. The name only goes
    down to the minute, and most recordings share a default title, so stopping
    and starting again quickly is enough to collide. Later ones get -2, -3, ...
    """
    stamp = (when or datetime.now()).strftime("%Y-%m-%d_%H%M")
    base = f"{stamp}_{slugify(title)}"
    notes_dir.mkdir(parents=True, exist_ok=True)
    session_dir = notes_dir / base
    counter = 2
    while True:
        try:
            session_dir.mkdir()
            return session_dir
        except FileExistsError:
            session_dir = notes_dir / f"{base}-{counter}"
            counter += 1


def _load_meta(meta_path: Path) -> dict | None:
    """The file's contents, {} if there is no file, or None if it is damaged."""
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError:  # not JSON, or not text at all
        return None
    return meta if isinstance(meta, dict) else None


def read_meta(session_dir: Path) -> dict:
    """A session's details, or {} if they are missing, damaged or unreadable.

    They only add a title and times. Losing them must never put the recording,
    or the list of every other session, out of reach.
    """
    try:
        return _load_meta(session_dir / "meta.json") or {}
    except OSError:
        return {}


def write_meta(session_dir: Path, **fields) -> None:
    meta_path = session_dir / "meta.json"
    meta = _load_meta(meta_path)
    if meta is None:
        # Start again, but keep what was there in case it can be repaired by hand.
        if meta_path.stat().st_size:
            meta_path.replace(session_dir / "meta.damaged.json")
        meta = {}
    meta.setdefault("scribelocal_version", __version__)
    meta.update(fields)
    write_text_safely(meta_path, json.dumps(meta, indent=2))


def resolve_session(notes_dir: Path, token: str) -> Path:
    """Find a session folder from its name, a path, its title, or a unique part of either."""
    direct = notes_dir / token
    if direct.is_dir():
        return direct

    # A bare word is only a path if it holds a session. Otherwise running
    # `scribe process demo` from a folder that has a demo/ in it would pick that.
    candidate = Path(token).expanduser()
    if candidate.is_dir() and (
        len(candidate.parts) > 1
        or any(candidate.glob("audio_*"))
        or (candidate / "transcript.md").exists()
    ):
        return candidate

    if not notes_dir.exists():
        raise FileNotFoundError(f"notes directory does not exist: {notes_dir}")

    entries = [e for e in sorted(notes_dir.iterdir()) if e.is_dir() and e.name != "inbox"]
    # What was typed first, then the same text the way a title becomes a folder
    # name, so `scribe process "CSE 101 / Week 3"` finds ..._cse-101-week-3.
    wanted = [token.lower()]
    if re.search(r"\w", token):
        wanted.append(slugify(token))
    matches: list[Path] = []
    for text in wanted:
        matches = [e for e in entries if e.name.lower().startswith(text)]
        if not matches:
            matches = [e for e in entries if text in e.name.lower()]
        if matches:
            break

    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"no session matching '{token}' in {notes_dir}")
    names = "\n  ".join(e.name for e in matches)
    raise FileNotFoundError(f"'{token}' matches {len(matches)} sessions:\n  {names}")


def list_sessions(notes_dir: Path) -> list[dict]:
    sessions = []
    if not notes_dir.exists():
        return sessions
    for entry in sorted(notes_dir.iterdir(), reverse=True):
        if not entry.is_dir() or entry.name == "inbox":
            continue
        meta = read_meta(entry)
        sessions.append(
            {
                "dir": str(entry),
                "name": entry.name,
                "title": meta.get("title", entry.name),
                # "record" | "live". Sessions written before live mode existed
                # have no `mode` key at all - absent means record, not unknown.
                "mode": meta.get("mode", "record"),
                # Any audio counts: laptop captures write audio_mic/audio_system,
                # inbox imports write audio_phone with the original extension.
                "recorded": any(entry.glob("audio_*")),
                "transcribed": (entry / "transcript.md").exists(),
                "summarized": (entry / "summary.md").exists(),
                "meta": meta,
            }
        )
    return sessions

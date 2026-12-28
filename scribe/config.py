"""Config loading: defaults, then config.yaml, then config.local.yaml, plus .env secrets.

config.local.yaml is optional and gitignored. It holds what only makes sense on
one computer, such as a microphone name, so the tracked config.yaml can keep
defaults that work anywhere.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from .files import write_text_safely

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Smallest to largest, by download size and memory needed.
WHISPER_MODELS = ("tiny", "base", "small", "medium", "large-v3")

DEFAULTS: dict[str, Any] = {
    "paths": {
        "notes_dir": "~/Documents/MeetingNotes",
        "inbox_dir": "~/Documents/MeetingNotes/inbox",
    },
    "audio": {
        "retention_days": 7,
        "mic_device": None,
        "loopback_device": None,
        "chunk_frames": 4096,
        "silence_warn_seconds": 30.0,
        "silence_threshold_dbfs": -60.0,
        "silence_repeat_seconds": 300.0,
    },
    "whisper": {
        "model": "medium",
        "device": "auto",
        "compute_type": "auto",
        "language": None,
    },
    "merge": {
        "dedup": True,
        "time_tolerance": 2.0,
        "min_overlap": 0.3,
        "similarity": 0.82,
        "silence_floor_dbfs": -50.0,
        "max_no_speech": 0.6,
    },
    "inbox": {
        "enabled": True,
        "poll_seconds": 2.0,
        "stable_seconds": 3.0,
        "summarize": True,
        "template": None,
        "extensions": [
            ".m4a", ".mp3", ".wav", ".aac", ".flac",
            ".ogg", ".opus", ".mp4", ".m4b", ".amr", ".wma",
        ],
    },
    "diarization": {"enabled": False},
    "live": {
        "window_seconds": 8.0,
        "overlap_seconds": 1.0,
        # "base", not "small": both tracks share one model and faster-whisper
        # serializes concurrent calls, so the live cost is ~2x a single track.
        # Measured on 12 cores: base 0.55x real time, small 1.12x (behind).
        "model": "base",
        "max_backlog_seconds": 120.0,
        # --- live suggestions (the copilot) ---------------------------------
        "suggestions_enabled": True,
        # Haiku-class: suggestions are the latency-critical path. The
        # high-quality summary at Stop still uses summarize.model.
        "suggestion_model": "claude-haiku-4-5",
        "suggest_interval_seconds": 8.0,
        "suggestion_window_seconds": 45.0,
        "suggestion_transcript_chars": 4000,
        "suggestion_min_new_chars": 40,
        "suggestion_max_tokens": 200,
        "context_char_budget": 6000,
        "max_suggestion_chars": 500,
        # Triggers still to come: pause detection (step 3), hotkey (step 4).
        "pause_trigger_seconds": 1.5,
        "hotkey": "ctrl+shift+space",
    },
    "summarize": {
        "model": "claude-sonnet-4-6",
        "template": "general",
        "max_chunk_chars": 150_000,
        "max_output_tokens": 8_000,
        "thinking": "adaptive",
        "effort": None,
    },
    "server": {"host": "127.0.0.1", "port": 8321},
}


class ConfigError(ValueError):
    """A settings file that can't be used. The message is meant to be shown as-is."""


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        elif value is None and isinstance(out.get(key), dict):
            pass  # a section with every line removed or commented out: keep the defaults
        else:
            out[key] = value
    return out


class Config:
    def __init__(self, data: dict[str, Any]):
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, dotted: str, default: Any = None) -> Any:
        """Config lookup by dotted path, e.g. cfg.get('audio.retention_days')."""
        node: Any = self._data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def notes_dir(self) -> Path:
        return Path(self.get("paths.notes_dir")).expanduser()

    @property
    def inbox_dir(self) -> Path:
        return Path(self.get("paths.inbox_dir")).expanduser()


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        where = f" on line {mark.line + 1}" if mark else ""
        line = text.splitlines()[mark.line] if mark and mark.line < len(text.splitlines()) else ""
        shown = f"\n  {line.strip()}" if line.strip() else ""
        reason = getattr(exc, "problem", None) or "it is not valid YAML"
        hint = f"\n{_QUOTES_HINT}" if '"' in line and "\\" in line else ""
        raise ConfigError(f"{path} has a mistake{where}: {reason}.{shown}{hint}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(
            f"{path} should hold sections such as `audio:` with settings indented under them."
        )
    return data


_QUOTES_HINT = (
    "In double quotes a backslash starts a special character. "
    "Use single quotes for Windows paths: 'D:\\notes'"
)


def _check_paths(data: dict[str, Any], source: Path) -> None:
    """Catch "D:\\notes" in double quotes, which YAML quietly reads as D: + newline + otes."""
    paths = data.get("paths")
    for key, value in (paths.items() if isinstance(paths, dict) else ()):
        if isinstance(value, str) and any(ord(ch) < 32 for ch in value):
            raise ConfigError(f"paths.{key} in {source} is not a usable folder.\n{_QUOTES_HINT}")


def load_config(path: Path | None = None) -> Config:
    """Load settings. An explicit `path` is read alone, without config.local.yaml."""
    load_dotenv(PROJECT_ROOT / ".env")
    data = DEFAULTS
    names = [path] if path else [PROJECT_ROOT / "config.yaml", PROJECT_ROOT / "config.local.yaml"]
    for source in names:
        settings = _read_yaml(source)
        _check_paths(settings, source)
        data = _deep_merge(data, settings)
    return Config(data)


def _format_scalar(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    text = str(value)
    # Quote anything YAML would otherwise reinterpret as a non-string.
    if text == "" or re.search(r"[:#\[\]{},&*?|>'\"%@`]", text) or text.lower() in {
        "true", "false", "null", "yes", "no", "on", "off",
    }:
        return '"' + text.replace('"', '\\"') + '"'
    return text


def set_config_values(updates: dict[str, Any], path: Path | None = None) -> None:
    """Persist dotted-path settings (e.g. "whisper.model") to config.yaml.

    Edits the matching line in place so the file's comments and layout survive -
    config.yaml is meant to stay hand-editable, and a full YAML re-dump would
    strip every explanatory comment in it. Keys the file doesn't already contain
    fall back to a merged re-dump.

    A key that config.local.yaml already sets is updated there instead: written
    to config.yaml it would be overridden, and the change would look saved but
    never take effect.
    """
    if not updates:
        return
    if path is None:
        local_path = PROJECT_ROOT / "config.local.yaml"
        local = Config(_read_yaml(local_path))
        missing = object()
        overridden = {k: v for k, v in updates.items() if local.get(k, missing) is not missing}
        if overridden:
            set_config_values(overridden, local_path)
            updates = {k: v for k, v in updates.items() if k not in overridden}
            if not updates:
                return
    config_path = path or PROJECT_ROOT / "config.yaml"

    if config_path.exists():
        lines = config_path.read_text(encoding="utf-8").splitlines()
        remaining = dict(updates)
        for dotted, value in list(updates.items()):
            section, _, key = dotted.rpartition(".")
            index = _find_key_line(lines, section, key)
            if index is None:
                continue
            line = lines[index]
            indent = line[: len(line) - len(line.lstrip())]
            comment = ""
            match = re.search(r"\s+#.*$", line)
            if match:
                comment = match.group(0)
            lines[index] = f"{indent}{key}: {_format_scalar(value)}{comment}"
            remaining.pop(dotted)
        if not remaining:
            write_text_safely(config_path, "\n".join(lines) + "\n")
            return

    # Fallback: no file yet, or a key that isn't written down anywhere.
    existing: dict[str, Any] = {}
    if config_path.exists():
        existing = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    for dotted, value in updates.items():
        node = existing
        parts = dotted.split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
            if not isinstance(node, dict):
                raise ValueError(f"cannot set '{dotted}': '{part}' is not a section")
        node[parts[-1]] = value
    write_text_safely(
        config_path, yaml.safe_dump(existing, sort_keys=False, allow_unicode=True)
    )


def _find_key_line(lines: list[str], section: str, key: str) -> int | None:
    """Index of `key:` inside `section:` (dotted sections supported), or None."""
    depth = 0
    start = 0
    for part in [p for p in section.split(".") if p]:
        found = None
        for i in range(start, len(lines)):
            stripped = lines[i].strip()
            if not stripped or stripped.startswith("#"):
                continue
            indent = len(lines[i]) - len(lines[i].lstrip())
            if indent < depth * 2 and i > start:
                break  # left the enclosing section
            if indent == depth * 2 and stripped.split(":")[0].strip() == part:
                found = i
                break
        if found is None:
            return None
        start, depth = found + 1, depth + 1

    for i in range(start, len(lines)):
        stripped = lines[i].strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(lines[i]) - len(lines[i].lstrip())
        if indent < depth * 2:
            return None  # ran past the end of the section
        if indent == depth * 2 and stripped.split(":")[0].strip() == key:
            return i
    return None

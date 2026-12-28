"""Writing small text files so that a failure can't destroy the previous version."""

from __future__ import annotations

import os
import time
from pathlib import Path


def write_text_safely(path: Path, text: str) -> None:
    """Replace `path` with `text`, or raise and leave the old contents as they were.

    Path.write_text() empties the file before it writes. On a full disk, or if the
    program is closed at that moment, what remains is an empty file.
    """
    temporary = path.with_name(f"{path.name}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        for attempt in range(5):
            try:
                os.replace(temporary, path)
                return
            except PermissionError:
                # Windows refuses while another program has the file open, which
                # OneDrive and virus scanners do for a moment after each change.
                if attempt == 4:
                    raise
                time.sleep(0.1)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise

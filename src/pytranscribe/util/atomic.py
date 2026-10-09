"""Crash-safe file writes and tolerant reads.

Transcripts and status files are written to a temporary file and then renamed over the
target, so a reader never sees half a file and a crash never leaves a broken transcript.

On Windows a rename fails while another process has the target open (for example
``pytranscribe status`` reading a status file at that moment), so renames are retried
briefly. Readers likewise retry when they catch a file mid-replacement.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

_RETRIES = 50
_DELAY_SECONDS = 0.05


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text (no BOM, ``\\n`` line endings) to ``path`` atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    for _ in range(_RETRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(_DELAY_SECONDS)
    os.replace(tmp, path)  # Last attempt: let the error propagate.


def atomic_write_json(path: Path, data: Any) -> None:
    """Write ``data`` as pretty-printed UTF-8 JSON, atomically."""
    atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path) -> Any:
    """Read a JSON file, retrying briefly if it is being replaced at that moment.

    Raises:
        FileNotFoundError: The file does not exist.
        json.JSONDecodeError: The file is not valid JSON even after retrying.
    """
    last_error: Exception | None = None
    for _ in range(_RETRIES):
        try:
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        except FileNotFoundError:
            raise
        except (PermissionError, json.JSONDecodeError) as error:
            last_error = error
            time.sleep(_DELAY_SECONDS)
    assert last_error is not None
    raise last_error

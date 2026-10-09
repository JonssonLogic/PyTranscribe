"""Resumable work files for one recording (SPEC.md section 4.3).

Each recording + options combination gets a folder below ``<app home>/work``, holding:

* ``audio.flac``: the extracted audio (lossless, 16 kHz mono; see :mod:`pytranscribe.media`),
* ``speech.json``, ``language.json``, ``plan.json``: results of the cheap early steps,
* ``checkpoint.jsonl``: one line per finished work unit,
* ``speakers.json``: speaker turns, when speaker labels were requested.

The folder name is derived from the source and request fingerprints, so running the same
command again finds the same folder and continues where the last run stopped. The folder
is deleted when the transcript has been written; abandoned folders are pruned after
:data:`pytranscribe.config.WORK_RETENTION_DAYS`.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

from pytranscribe import config
from pytranscribe.util.atomic import atomic_write_json, read_json


class WorkDir:
    """The work folder of one recording + request."""

    def __init__(self, root: Path, source_fp: str, request_fp: str) -> None:
        key = f"{_short(source_fp)}-{_short(request_fp)}"
        self.path = root / key
        self.path.mkdir(parents=True, exist_ok=True)
        os.utime(self.path)  # mark as recently used, for pruning

    @property
    def audio_path(self) -> Path:
        return self.path / "audio.flac"

    def load_json(self, name: str) -> Any | None:
        """Load ``<name>.json`` if it exists and is readable, else None."""
        path = self.path / f"{name}.json"
        try:
            return read_json(path)
        except (OSError, ValueError):
            return None

    def save_json(self, name: str, data: Any) -> None:
        atomic_write_json(self.path / f"{name}.json", data)

    def checkpoint(self) -> Checkpoint:
        return Checkpoint(self.path / "checkpoint.jsonl")

    def remove(self) -> None:
        """Delete the folder (after the transcript has been written)."""
        shutil.rmtree(self.path, ignore_errors=True)


class Checkpoint:
    """Append-only JSON-lines file with one record per finished work unit.

    A crash can leave the last line incomplete; such lines are ignored on load, so the
    affected unit is simply transcribed again.
    """

    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> dict[int, dict[str, Any]]:
        """Finished units by index."""
        records: dict[int, dict[str, Any]] = {}
        if not self.path.exists():
            return records
        with open(self.path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict) and isinstance(record.get("unit"), int):
                    records[record["unit"]] = record
        return records

    def append(self, record: dict[str, Any]) -> None:
        """Add one finished unit and flush it to disk immediately."""
        with open(self.path, "a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def prune_work_dirs(root: Path, max_age_days: float = config.WORK_RETENTION_DAYS) -> int:
    """Delete work folders not used for ``max_age_days``. Returns how many were removed."""
    if not root.is_dir():
        return 0
    cutoff = time.time() - max_age_days * 86400
    removed = 0
    for child in root.iterdir():
        try:
            if child.is_dir() and child.stat().st_mtime < cutoff:
                shutil.rmtree(child, ignore_errors=True)
                removed += 1
        except OSError:
            continue
    return removed


def _short(fingerprint: str) -> str:
    return fingerprint.split(":", 1)[-1][:16]

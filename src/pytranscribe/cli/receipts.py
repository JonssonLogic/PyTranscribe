"""Receipts: the single JSON document every command prints on stdout (SPEC.md 4.2).

Every receipt has ``ok``, ``command``, ``version`` and ``error`` (null or
``{code, message, hint}``); commands add their own fields. Job receipts (``transcribe``,
``status``) carry ``job``, ``state``, ``progress``, ``results`` and ``next``: the exact
command to run next while a job is still running.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any

from pytranscribe import __version__
from pytranscribe.errors import ExitCode, PyTranscribeError
from pytranscribe.jobs import ACTIVE_STATES, CANCELLED, DONE, INTERRUPTED

#: Suggested wait per call, below the 10-minute limit of agent shell commands.
SUGGESTED_WAIT_SECONDS = 540


@dataclass
class Outcome:
    """What a command produced: the receipt and the process exit code."""

    receipt: dict[str, Any]
    exit_code: ExitCode


def base(command: str, *, ok: bool = True) -> dict[str, Any]:
    """Fields every receipt starts with."""
    return {"ok": ok, "command": command, "version": __version__, "error": None}


def error_outcome(command: str, error: PyTranscribeError) -> Outcome:
    """Receipt for a command that failed as a whole."""
    receipt = base(command, ok=False)
    receipt["error"] = error.to_dict()
    return Outcome(receipt, error.exit_code)


def job_outcome(command: str, status: dict[str, Any]) -> Outcome:
    """Receipt and exit code for a job status (``transcribe`` and ``status``)."""
    state = status.get("state")
    results = status.get("results") or []
    failures = sum(1 for result in results if result.get("status") == "failed")
    error = dict(status["error"]) if status.get("error") else None
    exit_from_error = ExitCode((error or {}).pop("exit_code", ExitCode.FILE_FAILURES))

    next_step = None
    if state in ACTIVE_STATES:
        exit_code, ok = ExitCode.RUNNING, True
        next_step = f"pytranscribe status {status.get('job')} --wait {SUGGESTED_WAIT_SECONDS}"
    elif state == DONE:
        exit_code, ok = (ExitCode.FILE_FAILURES, False) if failures else (ExitCode.OK, True)
    elif state == CANCELLED:
        exit_code, ok = ExitCode.CANCELLED, False
    elif state == INTERRUPTED:
        exit_code, ok = ExitCode.FILE_FAILURES, False
    else:  # failed
        exit_code, ok = exit_from_error, False

    receipt = base(command, ok=ok)
    receipt.update(
        {
            "job": status.get("job"),
            "state": state,
            "progress": status.get("progress"),
            "summary": _summary(results),
            "results": results,
            "next": next_step,
            "log": status.get("log"),
            "error": error,
        }
    )
    return Outcome(receipt, exit_code)


def _summary(results: list[dict[str, Any]]) -> dict[str, int]:
    counts = {"done": 0, "skipped": 0, "failed": 0}
    for result in results:
        status = result.get("status")
        if status in counts:
            counts[status] += 1
    return counts


def emit(receipt: dict[str, Any]) -> None:
    """Print the receipt as UTF-8 JSON on stdout."""
    sys.stdout.write(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n")
    sys.stdout.flush()

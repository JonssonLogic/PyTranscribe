"""Error types and process exit codes.

Every failure the tool reports carries a stable, machine-readable ``code`` that agents can
branch on, and a one-line ``hint`` telling the reader how to fix it. The exception class
decides the process exit code, following the table in SPEC.md section 4.2.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any


class ExitCode(IntEnum):
    """Process exit codes. Documented for agents in the skill; keep them stable."""

    OK = 0  #: Finished successfully (every recording done or skipped).
    FILE_FAILURES = 1  #: Finished, but one or more recordings failed.
    USAGE = 2  #: Invalid command line.
    ENVIRONMENT = 3  #: ffmpeg, GPU libraries, missing model, speaker-label setup, ...
    RUNNING = 10  #: Job still running or queued; call ``status --wait`` again.
    CANCELLED = 130  #: Interrupted with Ctrl+C.


class PyTranscribeError(Exception):
    """Base class for all errors reported to the user.

    Args:
        code: Stable snake_case identifier, e.g. ``"no_audio"``.
        message: What went wrong, in one sentence.
        hint: How to fix it, ideally the exact command to run.
    """

    exit_code: ExitCode = ExitCode.FILE_FAILURES

    def __init__(self, code: str, message: str, hint: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint

    def to_dict(self) -> dict[str, Any]:
        """Return the error as it appears in JSON receipts and status files."""
        return {"code": self.code, "message": self.message, "hint": self.hint}


class UsageError(PyTranscribeError):
    """The command line is invalid (unknown option, bad value, missing glossary file...)."""

    exit_code = ExitCode.USAGE


class EnvironmentProblem(PyTranscribeError):
    """Something on this machine is missing or broken; no recording can be processed."""

    exit_code = ExitCode.ENVIRONMENT


class InputProblem(PyTranscribeError):
    """A problem with one recording. Other recordings in the same job still run."""

    exit_code = ExitCode.FILE_FAILURES


class Cancelled(PyTranscribeError):
    """The user interrupted the run (Ctrl+C)."""

    exit_code = ExitCode.CANCELLED


def internal_error(exc: BaseException) -> PyTranscribeError:
    """Wrap an unexpected exception so it can still be reported as a JSON receipt."""
    return PyTranscribeError(
        "internal_error",
        f"Unexpected error: {type(exc).__name__}: {exc}",
        hint="This is a bug. The job log (see `pytranscribe status JOB`) has the traceback.",
    )

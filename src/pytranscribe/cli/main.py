"""Command-line entry point: ``pytranscribe <command> ...``.

The contract (SPEC.md section 4.2):

* stdout carries exactly one JSON document per command, the *receipt*
  (``--help`` and ``--version`` are the only exceptions),
* stderr carries human-readable progress and warnings,
* the exit code follows :class:`pytranscribe.errors.ExitCode`.

Commands live in :mod:`pytranscribe.cli.commands`; this module only assembles the parser,
dispatches, and turns every error into a receipt.
"""

from __future__ import annotations

import logging
import os
import sys
from typing import Any

from pytranscribe import __version__, offline
from pytranscribe.cli.commands import all_commands
from pytranscribe.cli.parser import ArgumentParser, HelpFormatter
from pytranscribe.cli.receipts import emit, error_outcome
from pytranscribe.errors import Cancelled, PyTranscribeError, UsageError, internal_error

DESCRIPTION = """\
PyTranscribe: transcribe Swedish and English recordings into Markdown, locally.

Swedish is transcribed with KB-Whisper (National Library of Sweden), English with Whisper
large-v3-turbo; the language is detected automatically. Each recording gets a Markdown
transcript next to it. Every command prints one JSON document (a "receipt") on stdout;
progress and warnings go to stderr."""

EPILOG = """\
getting started:
  pytranscribe doctor                  check ffmpeg, GPU, models and the agent skill
  pytranscribe models download         fetch the models once (about 6 GB)
  pytranscribe transcribe lecture.mp4  -> lecture.transcript.md next to the recording

for agents:
  pytranscribe install-skill           install the Agent Skill (Claude Code, Codex, Gemini CLI)
  long recordings: `pytranscribe transcribe FILE --wait 540`, then repeat
  `pytranscribe status JOB --wait 540` until "state" is "done".

exit codes:
  0 done/skipped · 1 some recordings failed · 2 invalid usage ·
  3 environment problem (run `pytranscribe doctor`) · 10 still running · 130 cancelled

Run `pytranscribe COMMAND --help` for the options of a command."""

_NOISY_LOGGERS = (
    "faster_whisper",
    "huggingface_hub",
    "pyannote",
    "lightning",
    "pytorch_lightning",
    "speechbrain",
)


def build_parser() -> ArgumentParser:
    """Assemble the parser from the command modules."""
    parser = ArgumentParser(
        prog="pytranscribe", description=DESCRIPTION, epilog=EPILOG, formatter_class=HelpFormatter
    )
    parser.add_argument("--version", action="version", version=f"pytranscribe {__version__}")
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND", title="commands")
    for command in all_commands():
        extra: dict[str, Any] = {} if command.hidden else {"help": command.help}
        sub = subparsers.add_parser(
            command.name,
            description=command.description,
            epilog=command.epilog,
            formatter_class=HelpFormatter,
            **extra,
        )
        command.add_arguments(sub)
        sub.set_defaults(_command=command)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one command and return the process exit code."""
    _configure_stdio()
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    parser = build_parser()
    name = "pytranscribe"
    try:
        args = parser.parse_args(argv)
        command = getattr(args, "_command", None)
        if command is None:
            raise UsageError(
                "missing_command",
                "No command given.",
                hint="Run `pytranscribe --help` to see the commands.",
            )
        name = command.name
        offline.apply(allow_downloads=command.downloads)  # before any library is imported
        _configure_logging(quiet=bool(getattr(args, "quiet", False)))
        outcome = command.run(args)
    except PyTranscribeError as error:
        outcome = error_outcome(name, error)
    except KeyboardInterrupt:
        outcome = error_outcome(
            name,
            Cancelled(
                "cancelled",
                "Interrupted by the user.",
                hint="Run the same command again to resume.",
            ),
        )
    except Exception as exc:  # A bug: report it as a receipt, keep the traceback on stderr.
        logging.getLogger("pytranscribe").exception("Unexpected error")
        outcome = error_outcome(name, internal_error(exc))
    emit(outcome.receipt)
    return int(outcome.exit_code)


def _configure_stdio() -> None:
    """UTF-8 on stdout/stderr whatever the Windows console code page is."""
    for stream, errors in ((sys.stdout, "strict"), (sys.stderr, "replace")):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors=errors)


class _StderrFormatter(logging.Formatter):
    """Plain messages for information, ``warning: ...`` / ``error: ...`` prefixes otherwise."""

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        if record.levelno >= logging.WARNING:
            return f"{record.levelname.lower()}: {message}"
        return message


def _configure_logging(*, quiet: bool) -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(_StderrFormatter("%(message)s"))
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(logging.WARNING)
    logging.getLogger("pytranscribe").setLevel(logging.WARNING if quiet else logging.INFO)
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.ERROR)

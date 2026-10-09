"""argparse adapted to the JSON contract: usage errors raise instead of exiting."""

from __future__ import annotations

import argparse
from typing import NoReturn

from pytranscribe.errors import UsageError


class ArgumentParser(argparse.ArgumentParser):
    """An ArgumentParser whose errors become :class:`UsageError`.

    The CLI then reports them as a JSON receipt with exit code 2, like every other error,
    instead of argparse's plain-text message.
    """

    def error(self, message: str) -> NoReturn:
        raise UsageError("invalid_usage", message, hint=f"Run `{self.prog} --help` for usage.")


class HelpFormatter(argparse.RawDescriptionHelpFormatter):
    """Keeps the hand-written line breaks of descriptions and examples."""

    def __init__(self, prog: str) -> None:
        super().__init__(prog, max_help_position=36, width=100)


def positive_int(text: str) -> int:
    """argparse type: an integer >= 1."""
    try:
        value = int(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a whole number, got {text!r}") from error
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def non_negative_float(text: str) -> float:
    """argparse type: a number >= 0 (seconds)."""
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"expected a number of seconds, got {text!r}") from error
    if value < 0:
        raise argparse.ArgumentTypeError(f"must not be negative, got {value}")
    return value

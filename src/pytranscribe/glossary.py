"""Glossary of domain terms that steers the model towards the right spelling.

Terms come from three places, in this order of priority:

1. ``pytranscribe-glossary.txt`` in the recording's folder (one glossary per course),
2. ``--glossary FILE``,
3. ``--terms "term1, term2"``.

They are passed to faster-whisper as ``hotwords``, which go into the prompt of *every*
30-second window. (``initial_prompt`` would only affect the first window, because
``condition_on_previous_text`` is off.) The prompt has room for about 220 tokens, so
terms that do not fit are dropped from the end, with a warning.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pytranscribe import config
from pytranscribe.errors import UsageError


@dataclass(frozen=True)
class Glossary:
    """Merged glossary terms (deduplicated, in priority order) and their sources."""

    terms: tuple[str, ...] = ()
    sources: tuple[str, ...] = ()


def parse_glossary_text(text: str) -> list[str]:
    """Parse glossary file content: one term per line; blank lines and ``#`` comments skipped."""
    terms = []
    for line in text.splitlines():
        term = line.strip()
        if term and not term.startswith("#"):
            terms.append(term)
    return terms


def parse_terms_option(value: str) -> list[str]:
    """Parse ``--terms``: terms separated by commas, semicolons or newlines."""
    return [term.strip() for term in re.split(r"[,;\n]", value) if term.strip()]


def load_glossary(recording_dir: Path, glossary_file: str | None, terms: str | None) -> Glossary:
    """Collect glossary terms for a recording from all sources.

    Raises:
        UsageError: ``glossary_file`` does not exist or cannot be read.
    """
    collected: list[str] = []
    sources: list[str] = []

    automatic = recording_dir / config.GLOSSARY_FILENAME
    if automatic.is_file():
        collected += parse_glossary_text(_read(automatic))
        sources.append(automatic.name)
    if glossary_file:
        path = Path(glossary_file).expanduser()
        if not path.is_file():
            raise UsageError(
                "glossary_not_found",
                f"Glossary file not found: {glossary_file}",
                hint="Check the path given to --glossary.",
            )
        collected += parse_glossary_text(_read(path))
        sources.append(path.name)
    if terms:
        collected += parse_terms_option(terms)
        sources.append("--terms")

    unique = list(dict.fromkeys(collected))  # dedupe, keep first occurrence
    return Glossary(terms=tuple(unique), sources=tuple(sources))


def fit_hotwords(
    terms: Sequence[str],
    count_tokens: Callable[[str], int],
    max_tokens: int = config.GLOSSARY_MAX_TOKENS,
) -> tuple[str | None, list[str], list[str]]:
    """Join terms into a hotwords string that fits the model's prompt budget.

    Args:
        terms: Terms in priority order.
        count_tokens: Counts tokens with the model's tokenizer.
        max_tokens: Token budget for the joined string.

    Returns:
        ``(hotwords, used, dropped)``: the string for the model (None if no terms), the
        terms included, and the terms that did not fit.
    """
    used: list[str] = []
    for term in terms:
        if count_tokens(", ".join([*used, term])) > max_tokens:
            break
        used.append(term)
    dropped = list(terms[len(used) :])
    return (", ".join(used) if used else None), used, dropped


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")  # tolerate a BOM from Notepad
    except (OSError, UnicodeDecodeError) as error:
        raise UsageError(
            "glossary_unreadable",
            f"Cannot read glossary file {path}: {error}",
            hint="Save the glossary as UTF-8 text, one term per line.",
        ) from error

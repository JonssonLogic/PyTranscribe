"""Hallucination safeguards and quality flags (SPEC.md section 3.5).

Whisper-family models sometimes write text during silence or noise, or get stuck repeating
a phrase. Decoding settings prevent most of this (see :mod:`pytranscribe.config`). This
module handles what slips through:

* Known subtitle credits that Whisper invents in silence ("Undertexter från
  Amara.org-gemenskapen", "Textning.nu", ...) are **removed**, and logged in the JSON.
* Doubtful segments are **flagged**; their text stays in the transcript, marked with ⚠:

  - ``low_confidence``: the model was unsure of the words.
  - ``repetition``: the text repeats itself, a typical failure mode.
  - ``possible_hallucination``: text where the model heard no speech, or a typical
    video sign-off ("Tack för att ni tittade", "Thanks for watching").

To add a rule, add a pattern below or a check in :func:`flag_segments`, and a unit test.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from pytranscribe.config import QUALITY, QualityThresholds
from pytranscribe.transcript import QualityReport, Segment

LOW_CONFIDENCE = "low_confidence"
REPETITION = "repetition"
POSSIBLE_HALLUCINATION = "possible_hallucination"

#: How each flag reads in the Markdown, e.g. ``⚠ (low confidence)``.
FLAG_LABELS = {
    LOW_CONFIDENCE: "low confidence",
    REPETITION: "repetition",
    POSSIBLE_HALLUCINATION: "possible hallucination",
}

# Patterns are matched against the *whole* normalised segment text (lower case, single
# spaces, surrounding punctuation and music signs removed), never a part of it, so real
# sentences that merely contain these words are left alone.

#: Subtitle credits that are never real speech in a recording: removed.
_REMOVE = [
    r"(undertexter|undertextning|text(ning)?)\s+(från|av)\s+amara\.org[- ]gemenskapen",
    r"subtitles\s+by\s+the\s+amara\.org\s+community",
    r"(svensk)?textning\.nu",
    r"textning:?\s+[\w .-]{0,40}\s+(www\.)?[\w-]+\.(com|se|nu|org)",
    r"(transcription|transcribed|subtitles|captions)\s+by\s+[\w .-]{1,40}",
    r"www\.[\w-]+\.(com|se|nu|org|net)",
]

#: Sign-offs that are usually invented but could be said: flagged, not removed.
_SUSPECT = [
    r"tack\s+för\s+att\s+(du|ni)\s+(har\s+)?(tittat|tittade|lyssnat|lyssnade)",
    r"tack\s+för\s+att\s+(du|ni)\s+(har\s+)?(tittat|lyssnat)\s+på\s+[\w ]{1,40}",
    r"thanks?\s+(you\s+)?for\s+watching",
    r"thank\s+you\s+for\s+watching",
    r"(please\s+)?(like\s+and\s+)?subscribe(\s+to\s+[\w ]{1,40})?",
    r"(glöm\s+inte\s+att\s+)?prenumerera(\s+på\s+[\w ]{1,40})?",
]

_REMOVE_RE = [re.compile(pattern) for pattern in _REMOVE]
_SUSPECT_RE = [re.compile(pattern) for pattern in _SUSPECT]
_EDGE_CHARS = " \t\r\n.,!?;:…'\"“”‘’()[]♪♫-–—*"


def normalize(text: str) -> str:
    """Lower-case, collapse whitespace and strip surrounding punctuation and music signs."""
    return re.sub(r"\s+", " ", text).strip(_EDGE_CHARS).lower()


def is_boilerplate(text: str) -> bool:
    """True if the whole text is a known invented subtitle credit."""
    normalized = normalize(text)
    return bool(normalized) and any(p.fullmatch(normalized) for p in _REMOVE_RE)


def is_suspect_signoff(text: str) -> bool:
    """True if the whole text is a typical invented sign-off."""
    normalized = normalize(text)
    return bool(normalized) and any(p.fullmatch(normalized) for p in _SUSPECT_RE)


def has_repeated_phrase(text: str, min_repeats: int, max_words: int = 4) -> bool:
    """True if a phrase of 1..``max_words`` words repeats ``min_repeats`` times in a row."""
    words = normalize(text).split()
    for size in range(1, max_words + 1):
        for start in range(len(words) - size * min_repeats + 1):
            phrase = words[start : start + size]
            repeats = 1
            position = start + size
            while words[position : position + size] == phrase:
                repeats += 1
                position += size
                if repeats >= min_repeats:
                    return True
    return False


@dataclass
class _Removed:
    segment: Segment

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.segment.start, 3),
            "end": round(self.segment.end, 3),
            "text": self.segment.text,
        }


def remove_boilerplate(segments: Sequence[Segment]) -> tuple[list[Segment], list[dict[str, Any]]]:
    """Drop segments that are entirely an invented subtitle credit.

    Returns:
        ``(kept, removed)`` where ``removed`` describes each dropped segment for the JSON.
    """
    kept: list[Segment] = []
    removed: list[dict[str, Any]] = []
    for segment in segments:
        if is_boilerplate(segment.text):
            removed.append(_Removed(segment).to_dict())
        else:
            kept.append(segment)
    return kept, removed


def flag_segments(segments: Sequence[Segment], thresholds: QualityThresholds = QUALITY) -> None:
    """Add quality flags to ``segments`` in place (existing flags are kept)."""
    for segment in segments:
        flags = set(segment.flags)
        if segment.avg_logprob < thresholds.low_confidence_logprob:
            flags.add(LOW_CONFIDENCE)
        if segment.compression_ratio > thresholds.repetition_compression_ratio or (
            has_repeated_phrase(segment.text, thresholds.repeated_phrase)
        ):
            flags.add(REPETITION)
        if segment.no_speech_prob > thresholds.hallucination_no_speech_prob or (
            is_suspect_signoff(segment.text)
        ):
            flags.add(POSSIBLE_HALLUCINATION)
        segment.flags = sorted(flags)
    _flag_repeated_segments(segments, thresholds.repeated_segments)


def _flag_repeated_segments(segments: Sequence[Segment], min_run: int) -> None:
    """Flag runs of ``min_run`` or more consecutive segments with the same text."""
    run_start = 0
    for index in range(1, len(segments) + 1):
        same = index < len(segments) and normalize(segments[index].text) == normalize(
            segments[run_start].text
        )
        if same:
            continue
        if index - run_start >= min_run and normalize(segments[run_start].text):
            for segment in segments[run_start:index]:
                if REPETITION not in segment.flags:
                    segment.flags = sorted([*segment.flags, REPETITION])
        run_start = index


def build_report(segments: Sequence[Segment], removed: list[dict[str, Any]]) -> QualityReport:
    """Summarise flags (counts plus one entry per flagged segment) for the JSON."""
    counts = {flag: 0 for flag in FLAG_LABELS}
    entries: list[dict[str, Any]] = []
    for segment in segments:
        for flag in segment.flags:
            counts[flag] = counts.get(flag, 0) + 1
        if segment.flags:
            excerpt = segment.text if len(segment.text) <= 120 else segment.text[:117] + "..."
            entries.append(
                {
                    "segment_id": segment.id,
                    "start": round(segment.start, 3),
                    "end": round(segment.end, 3),
                    "reasons": list(segment.flags),
                    "excerpt": excerpt,
                }
            )
    counts["removed_boilerplate"] = len(removed)
    return QualityReport(counts=counts, flags=entries, removed=list(removed))

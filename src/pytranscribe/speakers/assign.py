"""Matching transcribed words to speaker turns (pure logic, no models).

The diarization model yields *turns* (who speaks when); the transcription yields words with
timing. Each word gets the speaker whose turn overlaps it most, segments are split where the
speaker changes, and the model's arbitrary labels (``SPEAKER_00``...) become ``Speaker 1``,
``Speaker 2``... in order of first appearance.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Any

from pytranscribe.transcript import Segment, Word

#: A word with no overlapping turn takes the nearest turn within this many seconds.
_NEAREST_TURN_SECONDS = 1.0


@dataclass(frozen=True)
class Turn:
    """One speaker turn from the diarization model."""

    start: float
    end: float
    speaker: str

    def to_dict(self) -> dict[str, Any]:
        return {"start": round(self.start, 3), "end": round(self.end, 3), "speaker": self.speaker}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Turn:
        return cls(float(data["start"]), float(data["end"]), str(data["speaker"]))


class TurnIndex:
    """Finds the turn that best matches a time span."""

    def __init__(self, turns: Sequence[Turn]) -> None:
        self._turns = sorted(turns, key=lambda turn: turn.start)
        self._starts = [turn.start for turn in self._turns]
        self._longest = max((turn.end - turn.start for turn in self._turns), default=0.0)

    def speaker_for(self, start: float, end: float) -> str | None:
        """Speaker with the largest overlap with ``[start, end]``, else the nearest one."""
        window = _NEAREST_TURN_SECONDS
        high = bisect.bisect_right(self._starts, end + window)
        best: tuple[float, float, str] | None = None  # (overlap, -distance, speaker)
        index = high - 1
        while index >= 0 and self._turns[index].start >= start - self._longest - window:
            turn = self._turns[index]
            overlap = min(end, turn.end) - max(start, turn.start)
            distance = max(0.0, turn.start - end, start - turn.end)
            if overlap > 0 or distance <= window:
                candidate = (max(0.0, overlap), -distance, turn.speaker)
                if best is None or candidate[:2] > best[:2]:
                    best = candidate
            index -= 1
        return best[2] if best else None


def assign_speakers(
    segments: Sequence[Segment], turns: Sequence[Turn]
) -> tuple[list[Segment], list[str]]:
    """Label segments with speakers, splitting them where the speaker changes.

    Args:
        segments: Transcribed segments in time order (with words, if available).
        turns: Speaker turns from the diarization model.

    Returns:
        ``(segments, labels)``: new segments with ``speaker`` set, and the labels in order
        of first appearance.
    """
    index = TurnIndex(turns)
    labels: dict[str, str] = {}

    def label(raw: str | None) -> str | None:
        if raw is None:
            return None
        if raw not in labels:
            labels[raw] = f"Speaker {len(labels) + 1}"
        return labels[raw]

    result: list[Segment] = []
    for segment in segments:
        if not segment.words:
            result.append(
                replace(segment, speaker=label(index.speaker_for(segment.start, segment.end)))
            )
            continue
        raw_speakers = _fill_gaps([index.speaker_for(w.start, w.end) for w in segment.words])
        for run_speaker, words in _runs(segment.words, raw_speakers):
            speaker = label(run_speaker)
            labelled = [replace(word, speaker=speaker) for word in words]
            result.append(
                replace(
                    segment,
                    start=words[0].start,
                    end=words[-1].end,
                    text=" ".join(word.text for word in words),
                    words=labelled,
                    speaker=speaker,
                )
            )
    return result, list(labels.values())


def _fill_gaps(speakers: list[str | None]) -> list[str | None]:
    """Give unmatched words the speaker of the previous word (or the next one)."""
    filled = list(speakers)
    for i in range(1, len(filled)):
        if filled[i] is None:
            filled[i] = filled[i - 1]
    for i in range(len(filled) - 2, -1, -1):
        if filled[i] is None:
            filled[i] = filled[i + 1]
    return filled


def _runs(
    words: Sequence[Word], speakers: Sequence[str | None]
) -> list[tuple[str | None, list[Word]]]:
    """Group consecutive words with the same speaker."""
    runs: list[tuple[str | None, list[Word]]] = []
    for word, speaker in zip(words, speakers, strict=True):
        if runs and runs[-1][0] == speaker:
            runs[-1][1].append(word)
        else:
            runs.append((speaker, [word]))
    return runs

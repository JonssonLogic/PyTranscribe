"""Planning work units: cutting a recording into checkpointable pieces.

A recording is transcribed in units of about ten minutes. Cuts are placed in the middle of
pauses between speech regions, so no word is split. Because decoding does not condition on
earlier text (see :data:`pytranscribe.config.DECODING`), units are independent and the cuts
cost no accuracy. Each finished unit is checkpointed, so an interrupted job resumes with at
most one unit of lost work.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from pytranscribe import config
from pytranscribe.vad import SpeechRegion


@dataclass(frozen=True)
class WorkUnit:
    """A part of the recording, in seconds. Units are contiguous and cover the whole file."""

    index: int
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, Any]:
        return {"index": self.index, "start": round(self.start, 3), "end": round(self.end, 3)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WorkUnit:
        return cls(int(data["index"]), float(data["start"]), float(data["end"]))


def plan_work_units(
    speech: Sequence[SpeechRegion],
    duration: float,
    target: float = config.WORK_UNIT_TARGET_SECONDS,
    max_len: float = config.WORK_UNIT_MAX_SECONDS,
) -> list[WorkUnit]:
    """Cut ``[0, duration]`` into units of about ``target`` seconds.

    Args:
        speech: Sorted speech regions.
        duration: Length of the recording in seconds.
        target: Preferred unit length. A cut is made at the first pause after this.
        max_len: Longest allowed unit. Longer stretches without a pause are cut inside
            speech, at ``target`` intervals.

    Returns:
        Contiguous units covering the recording, or an empty list if there is no speech.
    """
    if duration <= 0 or not speech:
        return []

    # Candidate cut points: the middle of each pause between two speech regions.
    candidates = [
        (previous.end + following.start) / 2
        for previous, following in pairwise(speech)
        if following.start > previous.end
    ]

    cuts: list[float] = []
    unit_start = 0.0
    pending: float | None = None  # latest unused pause inside the current unit

    def close_unit_before(limit: float) -> None:
        """Make sure the unit ending at ``limit`` is at most ``max_len`` long."""
        nonlocal unit_start, pending
        if limit - unit_start <= max_len:
            return
        if pending is not None:
            # Prefer an earlier pause over cutting inside speech.
            cuts.append(pending)
            unit_start, pending = pending, None
        while limit - unit_start > max_len:
            unit_start += target  # no pause at all: cut inside speech
            cuts.append(unit_start)

    for candidate in candidates:
        close_unit_before(candidate)
        if candidate - unit_start >= target:
            cuts.append(candidate)
            unit_start, pending = candidate, None
        else:
            pending = candidate
    close_unit_before(duration)

    # Fold a very short last unit into the previous one when that stays within max_len.
    if cuts and duration - cuts[-1] < target / 4:
        previous_start = cuts[-2] if len(cuts) > 1 else 0.0
        if duration - previous_start <= max_len:
            cuts.pop()

    bounds = [0.0, *cuts, duration]
    return [WorkUnit(i, bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]

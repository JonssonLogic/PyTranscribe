"""Voice activity detection: where in a recording people speak.

Uses the Silero VAD model bundled with faster-whisper (ONNX, runs on the CPU). Speech
regions drive three things: which windows are used for language detection, where a
recording is cut into work units, and the "speech seconds" statistic.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from pytranscribe import config

#: Audio is analysed in blocks of this length to keep memory use flat for long recordings.
_BLOCK_SECONDS = 600.0
#: Regions closer than this (e.g. split at a block boundary) are merged.
_MERGE_GAP_SECONDS = 0.1


@dataclass(frozen=True)
class SpeechRegion:
    """A stretch of speech, in seconds from the start of the recording."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start

    def to_dict(self) -> dict[str, float]:
        return {"start": round(self.start, 3), "end": round(self.end, 3)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SpeechRegion:
        return cls(float(data["start"]), float(data["end"]))


def detect_speech(
    audio: np.ndarray, on_progress: Callable[[float], None] | None = None
) -> list[SpeechRegion]:
    """Find speech in 16 kHz mono audio.

    Args:
        audio: Samples as float32 in [-1, 1].
        on_progress: Called with the number of seconds analysed so far.

    Returns:
        Sorted, non-overlapping speech regions.
    """
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    options = VadOptions()  # faster-whisper defaults: 2 s minimum silence, 400 ms padding
    block = int(_BLOCK_SECONDS * config.SAMPLE_RATE)
    regions: list[SpeechRegion] = []
    for offset in range(0, len(audio), block):
        chunk = np.asarray(audio[offset : offset + block], dtype=np.float32)
        for stamp in get_speech_timestamps(chunk, options):
            start = (offset + stamp["start"]) / config.SAMPLE_RATE
            end = (offset + stamp["end"]) / config.SAMPLE_RATE
            regions.append(SpeechRegion(start, end))
        if on_progress is not None:
            on_progress(min(len(audio), offset + block) / config.SAMPLE_RATE)
    return merge_regions(regions)


def merge_regions(
    regions: list[SpeechRegion], gap: float = _MERGE_GAP_SECONDS
) -> list[SpeechRegion]:
    """Sort regions and merge those that overlap or are closer than ``gap`` seconds."""
    merged: list[SpeechRegion] = []
    for region in sorted(regions, key=lambda r: r.start):
        if merged and region.start - merged[-1].end <= gap:
            last = merged[-1]
            merged[-1] = SpeechRegion(last.start, max(last.end, region.end))
        else:
            merged.append(region)
    return merged


def speech_seconds(regions: list[SpeechRegion]) -> float:
    """Total duration of the regions."""
    return sum(region.duration for region in regions)

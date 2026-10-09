"""Time formatting used in transcripts, receipts and progress lines."""

from __future__ import annotations

from datetime import datetime


def hms(seconds: float) -> str:
    """Format seconds as ``HH:MM:SS`` (rounded down), e.g. ``5530.7`` -> ``01:32:10``."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def human_duration(seconds: float) -> str:
    """Format a duration for people: ``1 h 32 min``, ``4 min``, ``35 s``."""
    seconds = max(0.0, seconds)
    if seconds < 60:
        return f"{round(seconds)} s"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def now_iso() -> str:
    """Current local time as ISO 8601 with UTC offset, e.g. ``2026-10-09T17:20:00+02:00``."""
    return datetime.now().astimezone().isoformat(timespec="seconds")

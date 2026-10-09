"""Progress reporting: human-readable lines on stderr, snapshots for the job status file.

The pipeline reports *what* happens (a new stage, seconds of audio done); this module
decides *how often* to show it and computes the overall percentage and ETA. Overall
progress is weighted by recording duration, so a 2-hour lecture counts more than a
5-minute clip in the same job.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any, TextIO

from pytranscribe import config
from pytranscribe.util.timefmt import hms, human_duration

#: Receives a progress snapshot (see :meth:`ProgressReporter.snapshot`).
StatusSink = Callable[[dict[str, Any]], object]

#: Minimum seconds between two progress lines on stderr while transcribing.
_LINE_INTERVAL_SECONDS = 15.0


class ProgressReporter:
    """Tracks progress through a job and reports it.

    Args:
        durations: Duration in seconds of each recording in the job (0 if unknown).
        stream: Where to print progress lines (usually stderr), or None.
        sink: Called with snapshots for the status file, or None.
        quiet: Suppress progress lines (snapshots are still produced).
        estimate_factor: Expected processing seconds per audio second, used for the ETA
            until real speed has been measured.
        clock: Time source (replaceable in tests).
    """

    def __init__(
        self,
        durations: list[float] | None = None,
        *,
        stream: TextIO | None = None,
        sink: StatusSink | None = None,
        quiet: bool = False,
        estimate_factor: float = 0.15,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._durations = list(durations or [])
        self._stream = None if quiet else stream
        self._sink = sink
        self._estimate_factor = estimate_factor
        self._clock = clock
        self._index = -1
        self._name: str | None = None
        self._stage = "starting"
        self._done_in_file = 0.0
        self._transcribe_started: float | None = None
        self._transcribed_audio = 0.0
        self._transcribe_time = 0.0
        self._last_line = 0.0
        self._last_sink = 0.0

    # --- Events from the job runner and the pipeline ---------------------------------------

    def begin_file(self, index: int, name: str, duration_s: float | None = None) -> None:
        """A new recording starts."""
        self._index = index
        self._name = name
        self._done_in_file = 0.0
        if duration_s is not None:
            while len(self._durations) <= index:
                self._durations.append(0.0)
            self._durations[index] = duration_s
        self.stage("starting")

    def set_duration(self, duration_s: float) -> None:
        """The exact duration of the current recording became known (after decoding)."""
        if self._index >= 0:
            while len(self._durations) <= self._index:
                self._durations.append(0.0)
            self._durations[self._index] = duration_s

    def stage(self, stage: str) -> None:
        """The pipeline moved to a new step, e.g. ``"detecting language"``."""
        self._end_transcribe_timer()
        self._stage = stage
        if stage == "transcribing":
            self._transcribe_started = self._clock()
        self._emit(force=True)

    def advance(self, seconds_done: float) -> None:
        """``seconds_done`` of the current recording have been transcribed."""
        if seconds_done > self._done_in_file:
            if self._stage == "transcribing":
                self._transcribed_audio += seconds_done - self._done_in_file
            self._done_in_file = seconds_done
        self._emit(force=False)

    def skip(self, seconds_done: float) -> None:
        """``seconds_done`` were transcribed in an earlier run (resumed from a checkpoint).

        Counts towards the percentage but not towards the measured speed, which would
        otherwise make the ETA far too optimistic after resuming.
        """
        self._done_in_file = max(self._done_in_file, seconds_done)
        self._emit(force=False)

    def end_file(self, status: str) -> None:
        """The current recording finished with ``status`` (done/skipped/failed)."""
        self._end_transcribe_timer()
        if 0 <= self._index < len(self._durations):
            self._done_in_file = self._durations[self._index]
        self._stage = status
        self._emit(force=True)

    # --- Output ------------------------------------------------------------------------------

    def snapshot(self) -> dict[str, Any]:
        """Current progress as stored in the job status file."""
        total = sum(self._durations)
        finished = sum(self._durations[: max(0, self._index)])
        done = finished + min(self._done_in_file, self._current_duration())
        percent = 100.0 * done / total if total > 0 else 0.0
        return {
            "stage": self._stage,
            "file_index": self._index,
            "files_total": len(self._durations),
            "current_file": self._name,
            "audio_done_s": round(done, 1),
            "audio_total_s": round(total, 1),
            "percent": round(min(100.0, percent), 1),
            "eta_s": self._eta(total - done),
        }

    def _emit(self, *, force: bool) -> None:
        now = self._clock()
        if self._sink is not None and (
            force or now - self._last_sink >= config.STATUS_WRITE_INTERVAL_SECONDS
        ):
            self._last_sink = now
            self._sink(self.snapshot())
        if self._stream is not None and (force or now - self._last_line >= _LINE_INTERVAL_SECONDS):
            self._last_line = now
            self._stream.write(self._line() + "\n")
            self._stream.flush()

    def _line(self) -> str:
        snap = self.snapshot()
        parts = [f"[{snap['percent']:5.1f}%]", self._name or ""]
        if self._stage == "transcribing":
            parts.append(f"{hms(self._done_in_file)} / {hms(self._current_duration())}")
        else:
            parts.append(self._stage)
        if snap["eta_s"] is not None and self._stage not in ("done", "skipped", "failed"):
            parts.append(f"ETA {human_duration(snap['eta_s'])}")
        return " · ".join(part for part in parts if part)

    def _current_duration(self) -> float:
        if 0 <= self._index < len(self._durations):
            return self._durations[self._index]
        return 0.0

    def _eta(self, remaining_audio: float) -> float | None:
        if remaining_audio <= 0:
            return 0.0
        elapsed = self._transcribe_time
        if self._transcribe_started is not None:
            elapsed += self._clock() - self._transcribe_started
        if self._transcribed_audio >= 30 and elapsed > 0:
            factor = elapsed / self._transcribed_audio
        else:
            factor = self._estimate_factor
        return round(remaining_audio * factor, 0)

    def _end_transcribe_timer(self) -> None:
        if self._transcribe_started is not None:
            self._transcribe_time += self._clock() - self._transcribe_started
            self._transcribe_started = None

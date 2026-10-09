"""The GPU queue: one job at a time, first come, first served.

There is a single GPU, so only one job may transcribe at a time. A job waits until no older
job is still queued and it can take an operating-system lock on ``runner.lock``. The OS
releases that lock when the holding process exits, even after a crash, so a dead job never
blocks the queue.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from pathlib import Path

from pytranscribe import config
from pytranscribe.errors import UsageError
from pytranscribe.jobs.store import QUEUED, JobStore
from pytranscribe.paths import runner_lock_path
from pytranscribe.util.filelock import ExclusiveLock


class GpuQueue:
    """Hands out the GPU to jobs in creation order."""

    def __init__(
        self,
        store: JobStore,
        lock_path: Path | None = None,
        *,
        poll_seconds: float = config.WAIT_POLL_SECONDS,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.store = store
        self.lock_path = lock_path or runner_lock_path()
        self._poll = poll_seconds
        self._sleep = sleep

    def wait_for_turn(self, job_id: str, on_wait: Callable[[int], object]) -> ExclusiveLock:
        """Block until ``job_id`` may use the GPU, then return the held lock.

        Args:
            job_id: The waiting job.
            on_wait: Called on every poll with the number of jobs ahead (at least 1).
        """
        lock = ExclusiveLock(self.lock_path)
        while True:
            ahead = self.jobs_ahead(job_id)
            if ahead == 0 and lock.try_acquire():
                return lock
            on_wait(max(ahead, 1))
            self._sleep(self._poll)

    def jobs_ahead(self, job_id: str) -> int:
        """Number of older jobs that are still queued (and alive)."""
        count = 0
        for other in self.store.job_ids():
            if other >= job_id:
                break
            try:
                if self.store.refresh(other).get("state") == QUEUED:
                    count += 1
            except UsageError:
                continue
        return count

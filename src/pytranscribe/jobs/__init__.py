"""Jobs: running transcriptions in the foreground or background, one at a time on the GPU.

* :mod:`.store`: job folders, status files, liveness checks.
* :mod:`.queue`: the GPU lock and first-come-first-served order.
* :mod:`.runner`: running a job, starting background workers, waiting for jobs.
"""

from pytranscribe.jobs.queue import GpuQueue
from pytranscribe.jobs.runner import run_job, start_background, wait_for_job
from pytranscribe.jobs.store import (
    ACTIVE_STATES,
    CANCELLED,
    DONE,
    FAILED,
    INTERRUPTED,
    QUEUED,
    RUNNING,
    TERMINAL_STATES,
    JobSpec,
    JobStore,
)

__all__ = [
    "ACTIVE_STATES",
    "CANCELLED",
    "DONE",
    "FAILED",
    "INTERRUPTED",
    "QUEUED",
    "RUNNING",
    "TERMINAL_STATES",
    "GpuQueue",
    "JobSpec",
    "JobStore",
    "run_job",
    "start_background",
    "wait_for_job",
]

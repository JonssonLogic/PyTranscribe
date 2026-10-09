"""Running a job: wait for the GPU, process each recording, record the outcome.

The same :func:`run_job` serves both modes:

* **foreground**: called directly by ``pytranscribe transcribe`` (progress on stderr);
* **background**: called by a detached worker process started by :func:`start_background`
  (``pytranscribe transcribe --wait N``); its output goes to the job log.

While the job runs, a heartbeat thread refreshes the status file every few seconds, even
during long steps without progress events (model loading, speaker labelling), so other
processes can tell a busy job from a dead one.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from pytranscribe import config, estimate, media
from pytranscribe.errors import EnvironmentProblem, internal_error
from pytranscribe.jobs.queue import GpuQueue
from pytranscribe.jobs.store import (
    CANCELLED,
    DONE,
    FAILED,
    QUEUED,
    RUNNING,
    TERMINAL_STATES,
    JobStore,
)
from pytranscribe.paths import output_paths
from pytranscribe.pipeline import Pipeline, PipelineServices
from pytranscribe.progress import ProgressReporter
from pytranscribe.util.process import spawn_detached
from pytranscribe.util.timefmt import now_iso

log = logging.getLogger(__name__)

_HEARTBEAT_SECONDS = 10.0


class StatusWriter:
    """Owns a job's status file within the process running the job (thread-safe)."""

    def __init__(self, store: JobStore, job_id: str) -> None:
        self._store = store
        self._job_id = job_id
        self._status = store.read_status(job_id)
        self._lock = threading.Lock()

    def update(self, **changes: Any) -> dict[str, Any]:
        """Merge ``changes`` into the status, write it, and return a copy."""
        with self._lock:
            self._status.update(changes)
            self._status["updated"] = now_iso()
            self._store.write_status(self._job_id, self._status)
            return dict(self._status)


class _Heartbeat:
    """Background thread that keeps the status file's heartbeat fresh."""

    def __init__(self, writer: StatusWriter) -> None:
        self._writer = writer
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="heartbeat", daemon=True)

    def __enter__(self) -> _Heartbeat:
        self._thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        while not self._stop.wait(_HEARTBEAT_SECONDS):
            try:
                self._writer.update(heartbeat=time.time())
            except OSError:
                log.debug("Heartbeat write failed", exc_info=True)


def default_services() -> PipelineServices:
    """The production pipeline services. Tests replace this function to inject fakes."""
    return PipelineServices()


def run_job(
    job_id: str,
    *,
    store: JobStore | None = None,
    services_factory: Callable[[], PipelineServices] | None = None,
    queue: GpuQueue | None = None,
    stream: TextIO | None = None,
    quiet: bool = False,
) -> dict[str, Any]:
    """Run a job to completion and return its final status.

    Never raises for problems with recordings or the environment; those end up in the
    status (``failed`` results or a ``failed`` job). Ctrl+C ends the job as ``cancelled``.
    """
    services_factory = services_factory or default_services
    store = store or JobStore()
    spec = store.load(job_id)
    writer = StatusWriter(store, job_id)
    writer.update(state=QUEUED, pid=os.getpid(), heartbeat=time.time())

    results: list[dict[str, Any]] = [_missing_result(path) for path in spec.missing]
    state, error = DONE, None
    lock = None
    services: PipelineServices | None = None
    with _Heartbeat(writer):
        try:
            queue = queue or GpuQueue(store)
            lock = queue.wait_for_turn(
                job_id,
                on_wait=lambda ahead: writer.update(
                    heartbeat=time.time(),
                    progress={"stage": "queued", "jobs_ahead": ahead, "percent": 0.0},
                ),
            )
            writer.update(state=RUNNING, started=now_iso(), results=results)
            durations = [_duration(item.path) for item in spec.inputs]
            reporter = ProgressReporter(
                durations,
                stream=stream,
                quiet=quiet,
                sink=lambda snapshot: writer.update(progress=snapshot, heartbeat=time.time()),
                estimate_factor=estimate.realtime_factor("kb-large", "cuda"),
            )
            services = services_factory()
            pipeline = Pipeline(services, reporter)
            seen_outputs: set[str] = set()
            out_dir = Path(spec.request.out_dir) if spec.request.out_dir else None
            for index, item in enumerate(spec.inputs):
                target = str(output_paths(item, out_dir).markdown).lower()
                reporter.begin_file(index, item.path.name, durations[index])
                if target in seen_outputs:
                    result = _collision_result(item.path)
                else:
                    seen_outputs.add(target)
                    result = pipeline.process(item, spec.request).to_dict()
                reporter.end_file(result["status"])
                results.append(result)
                writer.update(results=results)
        except EnvironmentProblem as problem:
            state = FAILED
            error = {**problem.to_dict(), "exit_code": int(problem.exit_code)}
        except KeyboardInterrupt:
            state = CANCELLED
            error = {
                "code": "cancelled",
                "message": "Interrupted by the user.",
                "hint": "Run the same command again to resume.",
                "exit_code": 130,
            }
        except Exception as exc:  # A bug: keep the traceback in the log, report cleanly.
            log.exception("Job %s failed unexpectedly", job_id)
            state = FAILED
            error = {**internal_error(exc).to_dict(), "exit_code": 1}
        finally:
            if services is not None:
                services.engines.close()
            if lock is not None:
                lock.release()
    return writer.update(state=state, finished=now_iso(), results=results, error=error)


def start_background(store: JobStore, job_id: str) -> int:
    """Start a detached worker process for ``job_id`` and return its process id."""
    env = dict(os.environ)
    env.update(PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_PROGRESS_BARS="1")
    pid = spawn_detached(
        [sys.executable, "-m", "pytranscribe", "_worker", job_id],
        log_path=store.log_path(job_id),
        env=env,
    )
    store.record_worker(job_id, pid)
    return pid


def wait_for_job(
    store: JobStore,
    job_id: str,
    timeout_s: float,
    *,
    poll_seconds: float = config.WAIT_POLL_SECONDS,
) -> dict[str, Any]:
    """Wait until the job finishes or ``timeout_s`` passes; return the latest status."""
    deadline = time.monotonic() + max(0.0, timeout_s)
    while True:
        status = store.refresh(job_id)
        remaining = deadline - time.monotonic()
        if status.get("state") in TERMINAL_STATES or remaining <= 0:
            return status
        time.sleep(min(poll_seconds, remaining))


def _duration(path: Path) -> float:
    try:
        return media.probe(path).duration_s
    except Exception:  # Reported properly when the recording is processed.
        return 0.0


def _missing_result(raw_path: str) -> dict[str, Any]:
    return {
        "source": raw_path,
        "status": "failed",
        "markdown": None,
        "json": None,
        "language": None,
        "duration_s": None,
        "flags": 0,
        "model": None,
        "processing_s": None,
        "error": {
            "code": "not_found",
            "message": f"File or folder not found: {raw_path}",
            "hint": "Check the path; put quotes around paths that contain spaces.",
        },
        "warnings": [],
    }


def _collision_result(path: Path) -> dict[str, Any]:
    result = _missing_result(str(path))
    result["error"] = {
        "code": "output_collision",
        "message": f"Another recording in this job writes the same transcript file as {path.name}.",
        "hint": "Recordings with the same name (e.g. lecture.mp4 and lecture.m4a) need separate runs or --out.",
    }
    return result

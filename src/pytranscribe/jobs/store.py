"""Job records: one folder per job with its request, status and log (SPEC.md section 4.3).

Layout of ``<app home>/jobs/<job id>/``:

* ``job.json``: what to do (options, recordings). Written once, when the job is created.
* ``status.json``: state, progress and per-recording results. Rewritten while the job runs,
  only by the process that runs the job.
* ``worker.json``: process id of a background worker, written by the process that started it.
* ``log.txt``: output of a background worker.

Job states::

    queued -> running -> done        (every recording processed; some may have failed)
                      -> failed      (the job could not run, e.g. an environment problem)
                      -> cancelled   (Ctrl+C)
                      -> interrupted (the worker process died; re-run the command to resume)
"""

from __future__ import annotations

import secrets
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from pytranscribe import __version__, config
from pytranscribe.errors import UsageError
from pytranscribe.paths import InputFile, jobs_dir
from pytranscribe.request import TranscribeRequest
from pytranscribe.util.atomic import atomic_write_json, read_json
from pytranscribe.util.process import process_alive
from pytranscribe.util.timefmt import now_iso

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
INTERRUPTED = "interrupted"
ACTIVE_STATES = frozenset({QUEUED, RUNNING})
TERMINAL_STATES = frozenset({DONE, FAILED, CANCELLED, INTERRUPTED})


def new_job_id() -> str:
    """Unique job id that sorts in creation order, e.g. ``20261009-172000-123ab``.

    Seconds, then milliseconds, then two random hex digits against collisions. The queue and
    ``status latest`` rely on the sort order.
    """
    now = datetime.now()
    return f"{now:%Y%m%d-%H%M%S}-{now.microsecond // 1000:03d}{secrets.token_hex(1)}"


@dataclass(frozen=True)
class JobSpec:
    """The immutable part of a job: what to transcribe and how."""

    id: str
    created: str
    mode: str  # "foreground" or "background"
    request: TranscribeRequest
    inputs: list[InputFile]
    missing: list[str]


class JobStore:
    """Creates, reads and updates job folders."""

    def __init__(self, root: Path | None = None) -> None:
        self.root = root if root is not None else jobs_dir()
        self.root.mkdir(parents=True, exist_ok=True)

    # --- Creating and loading -------------------------------------------------------------

    def create(
        self,
        request: TranscribeRequest,
        inputs: list[InputFile],
        missing: list[str] | None = None,
        mode: str = "foreground",
    ) -> JobSpec:
        """Create a job folder with ``job.json`` and an initial ``queued`` status."""
        job_id = new_job_id()
        while self.job_dir(job_id).exists():  # same second and same random suffix
            job_id = new_job_id()
        folder = self.job_dir(job_id)
        folder.mkdir(parents=True)
        spec = JobSpec(job_id, now_iso(), mode, request, list(inputs), list(missing or []))
        atomic_write_json(
            folder / "job.json",
            {
                "id": spec.id,
                "created": spec.created,
                "mode": spec.mode,
                "tool_version": __version__,
                "request": request.to_dict(),
                "inputs": [{"path": str(i.path), "base": str(i.base)} for i in spec.inputs],
                "missing": spec.missing,
            },
        )
        self.write_status(
            job_id,
            {
                "job": job_id,
                "state": QUEUED,
                "mode": mode,
                "created": spec.created,
                "updated": spec.created,
                "started": None,
                "finished": None,
                "pid": None,
                "heartbeat": time.time(),
                "progress": {"stage": "queued", "percent": 0.0},
                "results": [],
                "error": None,
                "log": str(self.log_path(job_id)),
            },
        )
        return spec

    def load(self, job_id: str) -> JobSpec:
        """Read a job's ``job.json``.

        Raises:
            UsageError: No job with this id exists.
        """
        try:
            data = read_json(self.job_dir(job_id) / "job.json")
        except (OSError, ValueError) as error:
            raise UsageError(
                "unknown_job",
                f"No job with id {job_id!r}.",
                hint="Run `pytranscribe status` to list recent jobs.",
            ) from error
        return JobSpec(
            id=data["id"],
            created=data["created"],
            mode=data.get("mode", "foreground"),
            request=TranscribeRequest.from_dict(data["request"]),
            inputs=[InputFile(Path(i["path"]), Path(i["base"])) for i in data["inputs"]],
            missing=list(data.get("missing", [])),
        )

    # --- Status -----------------------------------------------------------------------------

    def job_dir(self, job_id: str) -> Path:
        if not job_id or any(sep in job_id for sep in ("/", "\\", "..")):
            raise UsageError("unknown_job", f"Invalid job id {job_id!r}.")
        return self.root / job_id

    def log_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "log.txt"

    def read_status(self, job_id: str) -> dict[str, Any]:
        """Read ``status.json`` as is (see :meth:`refresh` for a liveness-checked read)."""
        try:
            data = read_json(self.job_dir(job_id) / "status.json")
        except (OSError, ValueError) as error:
            raise UsageError(
                "unknown_job",
                f"No job with id {job_id!r}.",
                hint="Run `pytranscribe status` to list recent jobs.",
            ) from error
        if not isinstance(data, dict):
            raise UsageError("unknown_job", f"Job {job_id!r} has a damaged status file.")
        return data

    def write_status(self, job_id: str, status: dict[str, Any]) -> None:
        atomic_write_json(self.job_dir(job_id) / "status.json", status)

    def record_worker(self, job_id: str, pid: int) -> None:
        """Remember the process id of a background worker (written by its parent)."""
        atomic_write_json(self.job_dir(job_id) / "worker.json", {"pid": pid, "started": now_iso()})

    def worker_pid(self, job_id: str) -> int | None:
        try:
            data = read_json(self.job_dir(job_id) / "worker.json")
        except (OSError, ValueError):
            return None
        pid = data.get("pid") if isinstance(data, dict) else None
        return int(pid) if isinstance(pid, int) else None

    def refresh(self, job_id: str) -> dict[str, Any]:
        """Read the status and mark the job ``interrupted`` if its process is gone."""
        status = self.read_status(job_id)
        if self._is_dead(job_id, status):
            status.update(
                state=INTERRUPTED,
                finished=now_iso(),
                updated=now_iso(),
                error={
                    "code": "worker_stopped",
                    "message": "The process running this job stopped before it finished.",
                    "hint": "Run the same transcribe command again; it resumes where it stopped. "
                    f"The job log is {self.log_path(job_id)}.",
                },
            )
            self.write_status(job_id, status)
        return status

    def _is_dead(self, job_id: str, status: dict[str, Any]) -> bool:
        if status.get("state") not in ACTIVE_STATES:
            return False
        heartbeat_age = time.time() - float(status.get("heartbeat") or 0)
        pid = status.get("pid") or self.worker_pid(job_id)
        if pid is None:
            # The worker has not started yet; give it time before giving up on it.
            return heartbeat_age > config.HEARTBEAT_STALE_SECONDS
        if not process_alive(int(pid)):
            return True
        # Process id exists but has stopped heart-beating: frozen, or the id was reused.
        return heartbeat_age > config.HEARTBEAT_STALE_SECONDS

    # --- Listing and cleanup -----------------------------------------------------------------

    def job_ids(self) -> list[str]:
        """All job ids, oldest first."""
        return sorted(p.name for p in self.root.iterdir() if (p / "job.json").exists())

    def list_recent(self, limit: int = 20) -> list[dict[str, Any]]:
        """Short summaries of the most recent jobs, newest first."""
        summaries: list[dict[str, Any]] = []
        for job_id in reversed(self.job_ids()):
            if len(summaries) >= limit:
                break
            try:
                status = self.refresh(job_id)
            except UsageError:
                continue
            results = status.get("results") or []
            summaries.append(
                {
                    "job": job_id,
                    "state": status.get("state"),
                    "created": status.get("created"),
                    "finished": status.get("finished"),
                    "percent": (status.get("progress") or {}).get("percent"),
                    "files": len(results),
                    "failed": sum(1 for r in results if r.get("status") == "failed"),
                }
            )
        return summaries

    def prune(self, max_age_days: float = config.JOB_RETENTION_DAYS) -> int:
        """Delete finished jobs older than ``max_age_days``. Returns how many were removed."""
        cutoff = time.time() - max_age_days * 86400
        removed = 0
        for job_id in self.job_ids():
            folder = self.job_dir(job_id)
            try:
                if folder.stat().st_mtime >= cutoff:
                    continue
                if self.read_status(job_id).get("state") in ACTIVE_STATES:
                    continue
            except (OSError, UsageError):
                pass
            shutil.rmtree(folder, ignore_errors=True)
            removed += 1
        return removed

"""Job store, liveness detection, the GPU queue, and running jobs."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

import pytest

from pytranscribe import config
from pytranscribe.errors import EnvironmentProblem, UsageError
from pytranscribe.jobs import (
    DONE,
    FAILED,
    INTERRUPTED,
    QUEUED,
    RUNNING,
    GpuQueue,
    JobStore,
    run_job,
    wait_for_job,
)
from pytranscribe.paths import InputFile
from pytranscribe.pipeline import PipelineServices
from pytranscribe.request import TranscribeRequest
from pytranscribe.util.filelock import ExclusiveLock
from pytranscribe.util.process import process_alive, spawn_detached
from tests.conftest import requires_ffmpeg
from tests.fakes import fake_services


@pytest.fixture
def store(tmp_path: Path) -> JobStore:
    return JobStore(tmp_path / "jobs")


def make_job(
    store: JobStore, paths: list[Path] | None = None, missing: list[str] | None = None
) -> str:
    inputs = [InputFile(p, p.parent) for p in paths or []]
    return store.create(TranscribeRequest(), inputs, missing or []).id


class TestStore:
    def test_create_and_load(self, store: JobStore, tmp_path: Path) -> None:
        job_id = make_job(store, [tmp_path / "a.mp3"], ["gone.mp3"])
        spec = store.load(job_id)
        assert spec.inputs[0].path == tmp_path / "a.mp3"
        assert spec.missing == ["gone.mp3"]
        assert store.read_status(job_id)["state"] == QUEUED

    def test_unknown_and_invalid_ids(self, store: JobStore) -> None:
        with pytest.raises(UsageError):
            store.load("20990101-000000-0000")
        with pytest.raises(UsageError):
            store.read_status("../etc")

    def test_dead_worker_is_reported_as_interrupted(self, store: JobStore) -> None:
        job_id = make_job(store)
        status = store.read_status(job_id)
        status.update(state=RUNNING, pid=999_999_999, heartbeat=time.time())
        store.write_status(job_id, status)
        refreshed = store.refresh(job_id)
        assert refreshed["state"] == INTERRUPTED
        assert refreshed["error"]["code"] == "worker_stopped"

    def test_starting_worker_gets_a_grace_period(self, store: JobStore) -> None:
        job_id = make_job(store)  # queued, no pid yet, fresh heartbeat
        assert store.refresh(job_id)["state"] == QUEUED
        status = store.read_status(job_id)
        status["heartbeat"] = time.time() - config.HEARTBEAT_STALE_SECONDS - 5
        store.write_status(job_id, status)
        assert store.refresh(job_id)["state"] == INTERRUPTED

    def test_list_and_prune(self, store: JobStore) -> None:
        first, second = make_job(store), make_job(store)
        assert [job["job"] for job in store.list_recent()] == [second, first]
        for job_id in (first, second):
            status = store.read_status(job_id)
            status["state"] = DONE
            store.write_status(job_id, status)
        old = store.job_dir(first)
        past = time.time() - 30 * 86400
        import os

        os.utime(old, (past, past))
        assert store.prune(max_age_days=14) == 1
        assert store.job_ids() == [second]


class TestQueue:
    def test_older_queued_jobs_go_first(self, store: JobStore) -> None:
        first, second = make_job(store), make_job(store)
        queue = GpuQueue(store, store.root / "runner.lock")
        assert queue.jobs_ahead(first) == 0
        assert queue.jobs_ahead(second) == 1

    def test_waits_while_another_process_holds_the_lock(self, store: JobStore) -> None:
        job_id = make_job(store)
        lock_path = store.root / "runner.lock"
        other = ExclusiveLock(lock_path)
        assert other.try_acquire()
        waits: list[int] = []

        def sleep(_: float) -> None:
            other.release()  # the other job finishes while we wait

        queue = GpuQueue(store, lock_path, sleep=sleep)
        lock = queue.wait_for_turn(job_id, on_wait=waits.append)
        assert lock.held and waits == [1]
        lock.release()


@requires_ffmpeg
class TestRunJob:
    def test_success_with_a_missing_input(
        self, store: JobStore, recording: Path, tmp_path: Path
    ) -> None:
        job_id = make_job(store, [recording], ["gone.mp3"])
        status = run_job(
            job_id, store=store, services_factory=lambda: fake_services(tmp_path / "work")
        )
        assert status["state"] == DONE
        assert [r["status"] for r in status["results"]] == ["failed", "done"]
        assert status["results"][0]["error"]["code"] == "not_found"
        assert status["progress"]["percent"] == 100.0

    def test_same_output_name_is_a_collision(self, store: JobStore, tmp_path: Path) -> None:
        from tests.fakes import write_wav

        folder = tmp_path / "rec"
        folder.mkdir()
        a, b = write_wav(folder / "lecture.wav", 5.0), write_wav(folder / "lecture.flac", 5.0)
        job_id = make_job(store, [a, b])
        status = run_job(
            job_id, store=store, services_factory=lambda: fake_services(tmp_path / "work")
        )
        assert [r["status"] for r in status["results"]] == ["done", "failed"]
        assert status["results"][1]["error"]["code"] == "output_collision"

    def test_environment_problem_fails_the_job(
        self, store: JobStore, recording: Path, tmp_path: Path
    ) -> None:
        def broken() -> PipelineServices:
            services = fake_services(tmp_path / "work")

            def no_ffmpeg(path: Path) -> None:
                raise EnvironmentProblem(
                    "ffprobe_missing", "ffprobe was not found on PATH.", "install it"
                )

            services.probe = no_ffmpeg  # type: ignore[assignment]
            return services

        status = run_job(make_job(store, [recording]), store=store, services_factory=broken)
        assert status["state"] == FAILED
        assert status["error"]["code"] == "ffprobe_missing"
        assert status["error"]["exit_code"] == 3


def test_wait_returns_early_on_timeout(store: JobStore) -> None:
    job_id = make_job(store)
    status = store.read_status(job_id)
    status.update(state=RUNNING, pid=None, heartbeat=time.time())
    store.write_status(job_id, status)
    started = time.monotonic()
    assert wait_for_job(store, job_id, 0.3, poll_seconds=0.1)["state"] == RUNNING
    assert time.monotonic() - started < 2


def test_detached_process_outlives_its_parent_call(tmp_path: Path) -> None:
    log = tmp_path / "log.txt"
    pid = spawn_detached(
        [sys.executable, "-c", "import time; print('hello'); time.sleep(1.5)"], log_path=log
    )
    assert process_alive(pid)
    deadline = time.monotonic() + 10
    while process_alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    assert not process_alive(pid)
    assert "hello" in log.read_text(encoding="utf-8")


def test_process_alive_for_self_and_nonsense() -> None:
    import os

    assert process_alive(os.getpid())
    assert not process_alive(None)
    assert not process_alive(999_999_999)
    finished = subprocess.run([sys.executable, "-c", "pass"], check=True)
    assert finished.returncode == 0

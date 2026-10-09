"""Work folders and checkpoints, progress reporting, estimates, skill installation."""

from __future__ import annotations

import io
import os
import time
from pathlib import Path

import pytest

from pytranscribe import skill
from pytranscribe.estimate import (
    DEFAULT_REALTIME_FACTOR,
    estimate_seconds,
    family,
    realtime_factor,
    record_run,
)
from pytranscribe.progress import ProgressReporter
from pytranscribe.workdir import Checkpoint, WorkDir, prune_work_dirs


class TestWorkDir:
    def test_checkpoint_round_trip_and_truncated_lines(self, tmp_path: Path) -> None:
        checkpoint = Checkpoint(tmp_path / "checkpoint.jsonl")
        assert checkpoint.load() == {}
        checkpoint.append({"unit": 0, "segments": []})
        checkpoint.append({"unit": 1, "segments": [{"id": 0}]})
        with open(checkpoint.path, "a", encoding="utf-8") as handle:
            handle.write('{"unit": 2, "segm')  # a crash in the middle of a write
        assert sorted(checkpoint.load()) == [0, 1]

    def test_same_fingerprints_give_the_same_folder(self, tmp_path: Path) -> None:
        a = WorkDir(tmp_path, "sha256:aaaa", "sha256:bbbb")
        a.save_json("language", {"language": "sv"})
        b = WorkDir(tmp_path, "sha256:aaaa", "sha256:bbbb")
        assert b.load_json("language") == {"language": "sv"}
        assert b.load_json("missing") is None
        b.remove()
        assert not a.path.exists()

    def test_prune_removes_only_old_folders(self, tmp_path: Path) -> None:
        old = WorkDir(tmp_path, "sha256:1", "sha256:2").path
        fresh = WorkDir(tmp_path, "sha256:3", "sha256:4").path
        os.utime(old, (time.time() - 30 * 86400,) * 2)
        assert prune_work_dirs(tmp_path, max_age_days=7) == 1
        assert not old.exists() and fresh.exists()


class TestProgress:
    def test_percent_is_weighted_by_duration_and_eta_uses_measured_speed(self) -> None:
        now = [0.0]
        snapshots: list[dict] = []
        stream = io.StringIO()
        reporter = ProgressReporter(
            [100.0, 300.0],
            stream=stream,
            sink=snapshots.append,
            estimate_factor=0.5,
            clock=lambda: now[0],
        )
        reporter.begin_file(0, "a.mp3")
        reporter.end_file("done")
        reporter.begin_file(1, "b.mp3")
        reporter.stage("transcribing")
        assert reporter.snapshot()["percent"] == 25.0
        assert reporter.snapshot()["eta_s"] == 150.0  # 300 s left x estimate 0.5
        now[0] = 30.0
        reporter.advance(150.0)  # 150 s of audio in 30 s: factor 0.2
        snap = reporter.snapshot()
        assert snap["percent"] == 62.5
        assert snap["eta_s"] == 30.0  # 150 s left x 0.2
        assert "b.mp3" in stream.getvalue()
        assert snapshots[-1]["current_file"] == "b.mp3"

    def test_quiet_prints_nothing(self) -> None:
        stream = io.StringIO()
        reporter = ProgressReporter([10.0], stream=stream, quiet=True)
        reporter.begin_file(0, "a.mp3")
        reporter.stage("transcribing")
        assert stream.getvalue() == ""


class TestEstimate:
    def test_defaults_and_history(self, tmp_path: Path) -> None:
        history = tmp_path / "history.jsonl"
        assert (
            realtime_factor("kb-large", "cuda", history)
            == DEFAULT_REALTIME_FACTOR[("kb-large", "cuda")]
        )
        for processing in (300.0, 600.0, 450.0):
            record_run("kb-large-strict", "cuda", 3000.0, processing, history)
        assert realtime_factor("kb-large", "cuda", history) == pytest.approx(0.15)  # median
        assert estimate_seconds(1000.0, "kb-large", "cuda", history) == pytest.approx(170.0)
        assert family("kb-medium-strict") == "kb-medium"


class TestSkillInstall:
    def test_install_and_reinstall(self, tmp_path: Path) -> None:
        target = tmp_path / "skills"
        result = skill.install([target])
        installed = target / "pytranscribe"
        assert result[0]["status"] == "installed" and result[0]["previous_version"] is None
        assert (
            (installed / "SKILL.md")
            .read_text(encoding="utf-8")
            .startswith("---\nname: pytranscribe\n")
        )
        assert (installed / "reference").is_dir()
        (installed / "stale.md").write_text("old", encoding="utf-8")
        again = skill.install([target])
        assert again[0]["previous_version"] == skill.__version__
        assert not (installed / "stale.md").exists()

    def test_dry_run_copies_nothing(self, tmp_path: Path) -> None:
        result = skill.install([tmp_path / "skills"], dry_run=True)
        assert result[0]["status"] == "would install"
        assert not (tmp_path / "skills").exists()

    def test_edited_skill_makes_installed_copies_stale(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        skill.install([tmp_path / ".claude" / "skills"])
        monkeypatch.setattr(skill, "skill_hash", lambda: "changed-content")
        status = {entry["agent"]: entry for entry in skill.installed_status()}
        assert status["claude"]["installed"] and not status["claude"]["current"]

    def test_installed_status(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(Path, "home", lambda: tmp_path)
        skill.install([tmp_path / ".claude" / "skills"])
        status = {entry["agent"]: entry for entry in skill.installed_status()}
        assert status["claude"]["installed"] and status["claude"]["current"]
        assert not status["codex"]["installed"]


def test_resumed_audio_does_not_count_towards_speed() -> None:
    now = [0.0]
    reporter = ProgressReporter([1000.0], estimate_factor=0.5, clock=lambda: now[0])
    reporter.begin_file(0, "a.mp3")
    reporter.stage("transcribing")
    reporter.skip(600.0)  # from the checkpoint, instantly
    now[0] = 40.0
    reporter.advance(800.0)  # 200 s of new audio in 40 s: factor 0.2
    snapshot = reporter.snapshot()
    assert snapshot["percent"] == 80.0
    assert snapshot["eta_s"] == 40.0  # 200 s left x 0.2, not x (40 / 800)

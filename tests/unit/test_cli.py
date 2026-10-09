"""The command-line contract: one JSON receipt on stdout, documented exit codes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pytranscribe.cli.main import main
from tests.conftest import requires_ffmpeg
from tests.fakes import FakeEngineFactory


def invoke(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict]:
    code = main(list(args))
    out = capsys.readouterr().out
    return code, json.loads(out)  # fails if stdout is not exactly one JSON document


class TestUsage:
    def test_no_command(self, capsys: pytest.CaptureFixture[str]) -> None:
        code, receipt = invoke(capsys)
        assert code == 2
        assert receipt["ok"] is False and receipt["error"]["code"] == "missing_command"

    def test_bad_option_is_a_json_usage_error(self, capsys: pytest.CaptureFixture[str]) -> None:
        code, receipt = invoke(capsys, "transcribe", "x.mp3", "--language", "de")
        assert code == 2
        assert receipt["command"] == "pytranscribe"
        assert receipt["error"]["code"] == "invalid_usage"
        assert "--help" in receipt["error"]["hint"]

    def test_missing_paths(self, capsys: pytest.CaptureFixture[str]) -> None:
        code, receipt = invoke(capsys, "transcribe")
        assert code == 2 and receipt["error"]["code"] == "invalid_usage"

    def test_help_is_plain_text(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit) as exit_info:
            main(["transcribe", "--help"])
        assert exit_info.value.code == 0
        assert "--wait SECONDS" in capsys.readouterr().out

    def test_missing_glossary(self, capsys: pytest.CaptureFixture[str], recording: Path) -> None:
        code, receipt = invoke(capsys, "transcribe", str(recording), "--glossary", "nope.txt")
        assert code == 2 and receipt["error"]["code"] == "glossary_not_found"

    def test_empty_folder(self, capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
        code, receipt = invoke(capsys, "transcribe", str(tmp_path))
        assert code == 2 and receipt["error"]["code"] == "no_inputs"


@requires_ffmpeg
class TestTranscribe:
    def test_transcribe_then_skip(
        self, capsys: pytest.CaptureFixture[str], recording: Path, use_fakes: FakeEngineFactory
    ) -> None:
        code, receipt = invoke(capsys, "transcribe", str(recording), "--quiet")
        assert code == 0, receipt
        assert receipt["ok"] and receipt["state"] == "done" and receipt["next"] is None
        assert receipt["summary"] == {"done": 1, "skipped": 0, "failed": 0}
        result = receipt["results"][0]
        assert result["language"] == "sv" and Path(result["markdown"]).is_file()
        job_id = receipt["job"]

        code, again = invoke(capsys, "transcribe", str(recording), "--quiet")
        assert code == 0 and again["results"][0]["status"] == "skipped"

        code, status = invoke(capsys, "status", job_id)
        assert code == 0 and status["state"] == "done" and status["job"] == job_id
        code, latest = invoke(capsys, "status", "latest")
        assert latest["job"] == again["job"]
        code, listing = invoke(capsys, "status")
        assert code == 0 and [job["job"] for job in listing["jobs"]] == [again["job"], job_id]

    def test_missing_file_gives_exit_code_1(
        self, capsys: pytest.CaptureFixture[str], recording: Path, use_fakes: FakeEngineFactory
    ) -> None:
        code, receipt = invoke(capsys, "transcribe", str(recording), "missing.mp3", "--quiet")
        assert code == 1
        assert receipt["ok"] is False
        assert receipt["summary"] == {"done": 1, "skipped": 0, "failed": 1}

    def test_progress_goes_to_stderr(
        self, capsys: pytest.CaptureFixture[str], recording: Path, use_fakes: FakeEngineFactory
    ) -> None:
        main(["transcribe", str(recording)])
        captured = capsys.readouterr()
        json.loads(captured.out)
        assert "Föreläsning 1.wav" in captured.err

    def test_probe(self, capsys: pytest.CaptureFixture[str], recording: Path) -> None:
        code, receipt = invoke(capsys, "probe", str(recording))
        assert code == 0
        entry = receipt["files"][0]
        assert entry["duration_s"] == pytest.approx(65.0, abs=0.1)
        assert entry["transcript"]["markdown"] is None
        assert set(entry["estimate"]) == {"sv", "en"}


def test_unknown_job(capsys: pytest.CaptureFixture[str]) -> None:
    code, receipt = invoke(capsys, "status", "20990101-000000-0000")
    assert code == 2 and receipt["error"]["code"] == "unknown_job"


def test_models_list(capsys: pytest.CaptureFixture[str]) -> None:
    code, receipt = invoke(capsys, "models", "list")
    assert code == 0
    assert {m["name"] for m in receipt["models"]} >= {"kb-large", "kb-medium", "turbo", "speakers"}


def test_install_skill(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, receipt = invoke(capsys, "install-skill", "--target", str(tmp_path / "skills"))
    assert code == 0
    assert (tmp_path / "skills" / "pytranscribe" / "SKILL.md").is_file()
    assert receipt["installed"][0]["status"] == "installed"

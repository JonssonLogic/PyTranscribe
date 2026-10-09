"""The offline guarantee: no downloads and no telemetry while transcribing."""

from __future__ import annotations

import json
import os

import pytest

from pytranscribe import offline
from pytranscribe.cli.main import main
from pytranscribe.errors import EnvironmentProblem
from pytranscribe.model_catalog import ModelChoice, ModelSpec

OFFLINE_VARIABLES = ["HF_HUB_OFFLINE", *offline.TELEMETRY_OFF]


@pytest.fixture
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in OFFLINE_VARIABLES:
        monkeypatch.delenv(name, raising=False)


@pytest.mark.usefixtures("clean_environment")
def test_apply_disables_network_and_telemetry() -> None:
    offline.apply()
    assert os.environ["HF_HUB_OFFLINE"] == "1"
    assert os.environ["PYANNOTE_METRICS_ENABLED"] == "false"
    assert offline.network_disabled() and offline.telemetry_disabled()


@pytest.mark.usefixtures("clean_environment")
def test_downloads_keep_the_network_but_never_telemetry() -> None:
    offline.apply(allow_downloads=True)
    assert "HF_HUB_OFFLINE" not in os.environ
    assert offline.telemetry_disabled()


@pytest.mark.usefixtures("clean_environment")
def test_every_ordinary_command_runs_offline(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["status"]) == 0
    json.loads(capsys.readouterr().out)
    assert offline.network_disabled() and offline.telemetry_disabled()


@pytest.mark.usefixtures("clean_environment")
def test_only_the_models_command_may_download(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["models", "list"]) == 0
    json.loads(capsys.readouterr().out)
    assert not offline.network_disabled()
    assert offline.telemetry_disabled()


def test_the_engine_never_downloads(monkeypatch: pytest.MonkeyPatch) -> None:
    from pytranscribe.engine.faster_whisper_engine import FasterWhisperEngine

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    spec = ModelSpec(
        "nope", "pytranscribe-tests/no-such-model", None, "whisper", ("sv",), 0.1, 0.1, ""
    )
    with pytest.raises(EnvironmentProblem) as error:
        FasterWhisperEngine(ModelChoice(spec, "cpu", "int8", 1, 1, "test"))
    assert error.value.code == "model_missing"
    assert "pytranscribe models download nope" in (error.value.hint or "")

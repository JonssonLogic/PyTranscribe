"""Installing and removing models, including the opt-in, locally converted strict model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from typing import Any, ClassVar

import pytest

from pytranscribe import model_store
from pytranscribe.cli.main import main
from pytranscribe.errors import EnvironmentProblem
from pytranscribe.model_catalog import CATALOG, ModelChoice
from tests.fakes import write_wav

STRICT = CATALOG["kb-large-strict"]


def fake_converted(folder: Path) -> None:
    """What a finished conversion leaves behind."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.bin").write_bytes(b"x" * 4096)
    (folder / "config.json").write_text("{}", encoding="utf-8")


class FakeConverter:
    """Stands in for ctranslate2's TransformersConverter (no download, no conversion)."""

    calls: ClassVar[dict[str, Any]] = {}
    fail: ClassVar[bool] = False

    def __init__(self, model: str, **kwargs: Any) -> None:
        FakeConverter.calls["init"] = (model, kwargs)

    def convert(self, output_dir: str, quantization: str | None = None, force: bool = False) -> str:
        FakeConverter.calls["convert"] = (output_dir, quantization)
        Path(output_dir).mkdir(parents=True)
        if FakeConverter.fail:
            raise RuntimeError("network down")
        fake_converted(Path(output_dir))
        return output_dir


@pytest.fixture
def converter(monkeypatch: pytest.MonkeyPatch) -> type[FakeConverter]:
    import ctranslate2.converters

    FakeConverter.calls = {}
    FakeConverter.fail = False
    monkeypatch.setattr(ctranslate2.converters, "TransformersConverter", FakeConverter)
    removed: list[tuple[str, str | None]] = []
    monkeypatch.setattr(
        model_store, "remove_cached_revision", lambda repo, rev: removed.append((repo, rev)) or 0
    )
    FakeConverter.calls["removed"] = removed
    return FakeConverter


class TestConvertedModels:
    def test_status_follows_the_local_folder(self) -> None:
        assert not model_store.model_status(STRICT).downloaded
        fake_converted(model_store.local_model_dir(STRICT))
        status = model_store.model_status(STRICT)
        assert status.downloaded and status.path == str(model_store.local_model_dir(STRICT))
        assert status.to_dict()["opt_in"] is True

    def test_missing_strict_model_explains_the_opt_in(self) -> None:
        with pytest.raises(EnvironmentProblem) as error:
            model_store.require_installed(STRICT)
        assert error.value.code == "model_missing"
        hint = error.value.hint or ""
        assert "[speakers,strict]" in hint and "models download kb-large-strict" in hint

    def test_conversion_needs_the_strict_extra(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real = importlib.util.find_spec
        monkeypatch.setattr(
            model_store.importlib.util,
            "find_spec",
            lambda name, *args: None if name == "transformers" else real(name, *args),
        )
        with pytest.raises(EnvironmentProblem) as error:
            model_store.download(STRICT)
        assert error.value.code == "strict_not_installed"

    def test_conversion_result_lands_in_place_and_originals_are_dropped(
        self, converter: type[FakeConverter]
    ) -> None:
        status = model_store.download(STRICT)
        assert status.downloaded
        model, kwargs = converter.calls["init"]
        assert model == "KBLab/kb-whisper-large"
        assert kwargs["revision"] == "strict" and kwargs["load_as_float16"] is True
        assert converter.calls["convert"][1] == "float16"
        target = model_store.local_model_dir(STRICT)
        assert (target / "model.bin").is_file()
        assert not target.with_name(target.name + ".partial").exists()
        assert converter.calls["removed"] == [("KBLab/kb-whisper-large", "strict")]

    def test_already_converted_is_a_no_op(self, converter: type[FakeConverter]) -> None:
        fake_converted(model_store.local_model_dir(STRICT))
        assert model_store.download(STRICT).downloaded
        assert "init" not in converter.calls

    def test_failed_conversion_leaves_nothing_behind(self, converter: type[FakeConverter]) -> None:
        converter.fail = True
        with pytest.raises(EnvironmentProblem) as error:
            model_store.download(STRICT)
        assert error.value.code == "download_failed"
        target = model_store.local_model_dir(STRICT)
        assert not target.exists() and not target.with_name(target.name + ".partial").exists()

    def test_remove_deletes_the_folder_and_cached_originals(
        self, converter: type[FakeConverter]
    ) -> None:
        fake_converted(model_store.local_model_dir(STRICT))
        model_store.remove(STRICT)
        assert not model_store.local_model_dir(STRICT).exists()
        assert converter.calls["removed"] == [("KBLab/kb-whisper-large", "strict")]

    def test_engine_reports_a_missing_strict_model(self) -> None:
        from pytranscribe.engine.faster_whisper_engine import FasterWhisperEngine

        with pytest.raises(EnvironmentProblem) as error:
            FasterWhisperEngine(ModelChoice(STRICT, "cpu", "int8", 5, 1, "test"))
        assert error.value.code == "model_missing"
        assert "opt-in" in (error.value.hint or "")


class FakeStrategy:
    expected_freed_size = 123
    executed = False

    def execute(self) -> None:
        FakeStrategy.executed = True


class FakeRevision:
    def __init__(self, commit_hash: str, refs: set[str]) -> None:
        self.commit_hash = commit_hash
        self.refs = frozenset(refs)


class FakeRepo:
    def __init__(self, repo_id: str, revisions: list[FakeRevision]) -> None:
        self.repo_id = repo_id
        self.revisions = revisions


class FakeCache:
    deleted: tuple[str, ...] = ()

    def __init__(self) -> None:
        self.repos = [
            FakeRepo(
                "KBLab/kb-whisper-large",
                [FakeRevision("aaa", {"main"}), FakeRevision("bbb", {"strict"})],
            )
        ]

    def delete_revisions(self, *hashes: str) -> FakeStrategy:
        FakeCache.deleted = hashes
        return FakeStrategy()


class TestRemoveCachedRevision:
    @pytest.fixture(autouse=True)
    def fake_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        FakeCache.deleted = ()
        FakeStrategy.executed = False
        monkeypatch.setattr("huggingface_hub.scan_cache_dir", lambda: FakeCache())

    def test_removes_only_the_named_revision(self) -> None:
        assert model_store.remove_cached_revision("KBLab/kb-whisper-large", "strict") == 123
        assert FakeCache.deleted == ("bbb",) and FakeStrategy.executed

    def test_default_branch(self) -> None:
        model_store.remove_cached_revision("KBLab/kb-whisper-large", None)
        assert FakeCache.deleted == ("aaa",)

    def test_nothing_cached(self) -> None:
        assert model_store.remove_cached_revision("someone/else", None) == 0
        assert not FakeStrategy.executed


class TestCommands:
    def test_models_remove_needs_names(self, capsys: pytest.CaptureFixture[str]) -> None:
        assert main(["models", "remove"]) == 2
        assert json.loads(capsys.readouterr().out)["error"]["code"] == "missing_names"

    def test_models_remove(
        self, capsys: pytest.CaptureFixture[str], converter: type[FakeConverter]
    ) -> None:
        fake_converted(model_store.local_model_dir(STRICT))
        assert main(["models", "remove", "kb-large-strict"]) == 0
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["models"][0]["name"] == "kb-large-strict"
        assert receipt["models"][0]["downloaded"] is False
        assert "freed_gb" in receipt

    def test_strict_style_fails_before_creating_a_job(
        self, capsys: pytest.CaptureFixture[str], tmp_path: Path
    ) -> None:
        recording = write_wav(tmp_path / "a.wav", 2.0)
        assert main(["transcribe", str(recording), "--style", "strict"]) == 3
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["error"]["code"] == "model_missing" and "job" not in receipt

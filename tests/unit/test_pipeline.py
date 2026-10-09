"""The per-recording pipeline end to end, with fake models (real ffmpeg)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pytranscribe import config
from pytranscribe.config import GLOSSARY_FILENAME
from pytranscribe.model_catalog import DeviceInfo
from pytranscribe.paths import InputFile, output_paths
from pytranscribe.pipeline import Pipeline
from pytranscribe.request import TranscribeRequest
from tests.conftest import requires_ffmpeg
from tests.fakes import FakeEngineFactory, fake_services, write_wav

pytestmark = requires_ffmpeg


def run(
    recording: Path, tmp_path: Path, request: TranscribeRequest | None = None, **services_kwargs
):
    factory = services_kwargs.pop("factory", None) or FakeEngineFactory()
    services = fake_services(tmp_path / "work", factory, **services_kwargs)
    result = Pipeline(services).process(
        InputFile(recording, recording.parent), request or TranscribeRequest()
    )
    return result, factory


def read_outputs(recording: Path) -> tuple[str, dict]:
    outputs = output_paths(InputFile(recording, recording.parent))
    return outputs.markdown.read_text(encoding="utf-8"), json.loads(
        outputs.json.read_text(encoding="utf-8")
    )


def test_swedish_recording_end_to_end(recording: Path, tmp_path: Path) -> None:
    result, factory = run(recording, tmp_path)
    assert result.status == "done", result.error
    assert result.language == "sv"
    assert result.model == "kb-large"
    # Language detection ran on Whisper turbo, then KB-Whisper large took over.
    assert factory.loaded == [("turbo", "cuda"), ("kb-large", "cuda")]
    markdown, document = read_outputs(recording)
    assert "language: sv\n" in markdown
    assert "\n# Föreläsning 1\n" in markdown
    assert "[00:00:00] Mening 0. Mening 5." in markdown
    assert document["settings"]["language"]["source"] == "detected"
    assert document["stats"]["units"] == 1
    assert not any((tmp_path / "work").iterdir())  # work folder removed after success


def test_language_option_skips_detection(recording: Path, tmp_path: Path) -> None:
    result, factory = run(recording, tmp_path, TranscribeRequest(language="en"))
    assert result.language == "en" and result.model == "turbo"
    assert factory.loaded == [("turbo", "cuda")]
    assert not any(call[0] == "detect" for call in factory.calls)
    markdown, _ = read_outputs(recording)
    assert "language_source: user\n" in markdown
    assert "style: null\n" in markdown  # style only applies to Swedish


def test_second_run_is_skipped_and_force_redoes(recording: Path, tmp_path: Path) -> None:
    run(recording, tmp_path)
    again, factory = run(recording, tmp_path)
    assert again.status == "skipped" and again.language == "sv"
    assert factory.loaded == []
    forced, factory = run(recording, tmp_path, TranscribeRequest(force=True))
    assert forced.status == "done" and factory.loaded


def test_changed_options_make_the_transcript_out_of_date(recording: Path, tmp_path: Path) -> None:
    run(recording, tmp_path)
    result, _ = run(recording, tmp_path, TranscribeRequest(terms="ANOVA"))
    assert result.status == "done"


def test_edited_transcript_is_protected(recording: Path, tmp_path: Path) -> None:
    run(recording, tmp_path)
    outputs = output_paths(InputFile(recording, recording.parent))
    outputs.markdown.write_text(
        outputs.markdown.read_text(encoding="utf-8") + "my note\n", encoding="utf-8"
    )
    result, _ = run(recording, tmp_path, TranscribeRequest(terms="new term"))
    assert result.status == "failed"
    assert result.error and result.error["code"] == "transcript_edited"
    assert "my note" in outputs.markdown.read_text(encoding="utf-8")
    forced, _ = run(recording, tmp_path, TranscribeRequest(terms="new term", force=True))
    assert forced.status == "done"


def test_out_of_memory_falls_back_to_medium(recording: Path, tmp_path: Path) -> None:
    factory = FakeEngineFactory(out_of_memory=("kb-large",))
    result, _ = run(recording, tmp_path, factory=factory)
    assert result.status == "done" and result.model == "kb-medium"
    _, document = read_outputs(recording)
    assert (
        document["stats"]["fallbacks"]
        and "kb-large/cuda -> kb-medium/cuda" in document["stats"]["fallbacks"][0]
    )


def test_low_free_memory_picks_medium_and_no_gpu_picks_cpu(recording: Path, tmp_path: Path) -> None:
    result, _ = run(recording, tmp_path, free_vram_gb=2.0)
    assert result.model == "kb-medium"
    _, factory = run(recording, tmp_path, TranscribeRequest(force=True), gpu=False)
    assert factory.loaded[-1] == ("kb-medium", "cpu")


def test_free_memory_is_measured_with_no_model_loaded(recording: Path, tmp_path: Path) -> None:
    factory = FakeEngineFactory()
    services = fake_services(tmp_path / "work", factory)

    def device_info() -> DeviceInfo:
        # A loaded model occupies GPU memory, like the language-detection model does.
        loaded = services.engines.current is not None
        return DeviceInfo(cuda_available=True, free_vram_gb=1.5 if loaded else 3.5)

    services.device_info = device_info
    result = Pipeline(services).process(InputFile(recording, recording.parent), TranscribeRequest())
    assert result.model == "kb-large"
    assert factory.loaded == [("turbo", "cuda"), ("kb-large", "cuda")]


def test_interrupted_job_resumes_where_it_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "WORK_UNIT_TARGET_SECONDS", 60.0)
    monkeypatch.setattr(config, "WORK_UNIT_MAX_SECONDS", 90.0)
    folder = tmp_path / "rec"
    folder.mkdir()
    recording = write_wav(folder / "long.wav", 200.0)  # speech every 30 s -> units of ~60 s
    with pytest.raises(KeyboardInterrupt):
        run(recording, tmp_path, factory=FakeEngineFactory(fail_at_offset=100.0))
    result, factory = run(recording, tmp_path)
    assert result.status == "done"
    transcribed = [call for call in factory.calls if call[0] == "transcribe"]
    assert transcribed and all(offset >= 100.0 for _, offset, _ in transcribed)
    assert not any(
        call[0] == "detect" for call in factory.calls
    )  # language came from the work folder
    _, document = read_outputs(recording)
    assert [s["text"] for s in document["segments"]][:2] == ["Mening 0.", "Mening 5."]


def test_glossary_reaches_the_model(recording: Path, tmp_path: Path) -> None:
    (recording.parent / GLOSSARY_FILENAME).write_text(
        "ANOVA\n# comment\nKolmogorov\n", encoding="utf-8"
    )
    result, factory = run(recording, tmp_path, TranscribeRequest(terms="Bayes"))
    assert result.status == "done"
    assert {options.hotwords for options in factory.decode_options} == {"ANOVA, Kolmogorov, Bayes"}
    markdown, document = read_outputs(recording)
    assert "glossary: pytranscribe-glossary.txt, --terms\n" in markdown
    assert document["settings"]["glossary"]["terms"] == ["ANOVA", "Kolmogorov", "Bayes"]


def test_speaker_labels(recording: Path, tmp_path: Path) -> None:
    result, factory = run(recording, tmp_path, TranscribeRequest(speakers=True))
    assert result.status == "done"
    assert all(options.word_timestamps for options in factory.decode_options)
    markdown, document = read_outputs(recording)
    assert "speakers: [Speaker 1, Speaker 2]\n" in markdown
    assert "] **Speaker 1:** Mening 0." in markdown
    assert "] **Speaker 2:** Mening 10." in markdown
    assert "words" in document["segments"][0]


def test_flags_and_boilerplate(recording: Path, tmp_path: Path) -> None:
    texts = {0: "Undertexter från Amara.org-gemenskapen", 5: "Tack för att ni tittade!"}
    factory = FakeEngineFactory(texts=lambda start: texts.get(int(start), f"Mening {int(start)}."))
    result, _ = run(recording, tmp_path, factory=factory)
    assert result.flags == 1
    markdown, document = read_outputs(recording)
    assert "Amara" not in markdown
    assert "⚠ (possible hallucination) Tack för att ni tittade!" in markdown
    assert document["quality"]["removed"][0]["text"].startswith("Undertexter")
    assert "flagged_passages: 1\n" in markdown


def test_recording_without_speech(recording: Path, tmp_path: Path) -> None:
    result, factory = run(recording, tmp_path, find_speech=lambda audio: [])
    assert result.status == "done" and result.language is None
    assert factory.loaded == []
    markdown, document = read_outputs(recording)
    assert markdown.rstrip().endswith("# Föreläsning 1")
    assert "language_source: none\n" in markdown
    assert document["warnings"] == ["No speech was found in the recording."]


def test_unreadable_recording_fails_cleanly(tmp_path: Path) -> None:
    folder = tmp_path / "bad"
    folder.mkdir()
    bogus = folder / "broken.mp3"
    bogus.write_text("not audio", encoding="utf-8")
    result, _ = run(bogus, tmp_path)
    assert result.status == "failed"
    assert result.error and result.error["code"] == "unreadable_media"

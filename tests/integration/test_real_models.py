"""End-to-end tests with real models and real recordings.

Slow: they need the downloaded models (`pytranscribe models download`) and take a few minutes
on a GPU. Run them with ``uv run pytest -m slow``.

The recordings are public-domain LibriVox readings, downloaded once into
``tests/data/cache/`` (not committed). A test is skipped if its recording cannot be fetched.
"""

from __future__ import annotations

import json
import shutil
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pytest

from pytranscribe.cli.main import main
from pytranscribe.model_catalog import CATALOG
from pytranscribe.model_store import model_status

pytestmark = pytest.mark.slow

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"


@dataclass(frozen=True)
class Sample:
    file: str
    url: str
    language: str
    expected_words: tuple[str, ...]


SAMPLES = {
    # "Ömsesidigt förtroende" from "Baron Olson och andra historier" (LibriVox, public domain), 6 min.
    "sv": Sample(
        "sv_baron_olson_03.mp3",
        "https://archive.org/download/baronolson_1309_librivox/baronolson_03_stroemberg_64kb.mp3",
        "sv",
        ("förtroende", "bondfångarna", "jackson"),
    ),
    # "The Gift of the Magi" by O. Henry (LibriVox, public domain), 13 min.
    "en": Sample(
        "en_gift_of_the_magi.mp3",
        "https://archive.org/download/giftofmagi/gift_of_the_magi_henry_blb_64kb.mp3",
        "en",
        ("della", "dollar", "eighty-seven"),
    ),
}


def fetch(sample: Sample) -> Path:
    path = CACHE / sample.file
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        try:
            urllib.request.urlretrieve(sample.url, path)  # fixed https URL
        except OSError as error:
            pytest.skip(f"cannot download {sample.url}: {error}")
    return path


def require_models(*keys: str) -> None:
    missing = [key for key in keys if not model_status(CATALOG[key]).downloaded]
    if missing:
        pytest.skip(
            f"models not downloaded: {', '.join(missing)} (run `pytranscribe models download`)"
        )


def copy_to(tmp_path: Path, sample: Sample) -> Path:
    folder = tmp_path / "recordings"
    folder.mkdir(exist_ok=True)
    return Path(shutil.copy(fetch(sample), folder / sample.file))


def run_cli(capsys: pytest.CaptureFixture[str], *args: str) -> tuple[int, dict]:
    code = main(list(args))
    return code, json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("name", ["sv", "en"])
def test_transcribes_and_detects_the_language(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    require_models("turbo", "kb-medium")
    sample = SAMPLES[name]
    recording = copy_to(tmp_path, sample)
    code, receipt = run_cli(capsys, "transcribe", str(recording), "--quiet")
    assert code == 0, receipt
    result = receipt["results"][0]
    assert result["status"] == "done"
    assert result["language"] == sample.language
    markdown = Path(result["markdown"]).read_text(encoding="utf-8")
    lowered = markdown.lower()
    for word in sample.expected_words:
        assert word in lowered, f"{word!r} missing from the transcript"
    assert f"language: {sample.language}\n" in markdown
    assert markdown.count("\n[00:") > 5  # several timestamped paragraphs


def test_background_job_with_wait_and_status(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    require_models("turbo")
    recording = copy_to(tmp_path, SAMPLES["en"])
    code, receipt = run_cli(capsys, "transcribe", str(recording), "--language", "en", "--wait", "0")
    assert code == 10 and receipt["state"] in ("queued", "running")
    assert receipt["next"].startswith("pytranscribe status ")
    code, final = run_cli(capsys, "status", receipt["job"], "--wait", "900")
    assert code == 0, final
    assert final["state"] == "done" and final["results"][0]["status"] == "done"
    # Repeating the command is free: the recording is skipped.
    code, again = run_cli(capsys, "transcribe", str(recording), "--language", "en", "--quiet")
    assert code == 0 and again["results"][0]["status"] == "skipped"

"""Source/request fingerprints and the up-to-date and edited checks."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from pytranscribe.fingerprint import (
    inspect_existing,
    request_fingerprint,
    source_fingerprint,
    text_sha256,
)
from pytranscribe.paths import OutputPaths
from pytranscribe.request import TranscribeRequest
from pytranscribe.util.atomic import atomic_write_json


def test_source_fingerprint_follows_content_not_timestamps(tmp_path: Path) -> None:
    original = tmp_path / "a.mp3"
    original.write_bytes(os.urandom(3 * 1024 * 1024))
    copy = tmp_path / "b.mp3"
    shutil.copyfile(original, copy)
    os.utime(copy, (1_000_000, 1_000_000))
    assert source_fingerprint(original) == source_fingerprint(copy)

    data = bytearray(copy.read_bytes())
    data[-10] ^= 0xFF  # change the tail
    copy.write_bytes(bytes(data))
    assert source_fingerprint(original) != source_fingerprint(copy)


def test_request_fingerprint_tracks_content_options() -> None:
    base = request_fingerprint(TranscribeRequest(), [])
    assert request_fingerprint(TranscribeRequest(device="cpu", force=True), []) == base
    assert request_fingerprint(TranscribeRequest(language="sv"), []) != base
    assert request_fingerprint(TranscribeRequest(speakers=True), []) != base
    assert request_fingerprint(TranscribeRequest(), ["ANOVA"]) != base


def write_pair(outputs: OutputPaths, markdown: str, source_fp: str, request_fp: str) -> None:
    outputs.markdown.write_text(markdown, encoding="utf-8", newline="\n")
    atomic_write_json(
        outputs.json,
        {
            "source": {"fingerprint": source_fp},
            "settings": {"request_fingerprint": request_fp, "request": {"language": "sv"}},
            "outputs": {"markdown_sha256": text_sha256(markdown)},
        },
    )


def outputs_in(folder: Path) -> OutputPaths:
    return OutputPaths(folder / "x.transcript.md", folder / "x.transcript.json")


def test_nothing_exists(tmp_path: Path) -> None:
    state = inspect_existing(outputs_in(tmp_path), "s", "r")
    assert (state.exists, state.up_to_date, state.edited) == (False, False, False)


def test_up_to_date(tmp_path: Path) -> None:
    outputs = outputs_in(tmp_path)
    write_pair(outputs, "hello\n", "s", "r")
    state = inspect_existing(outputs, "s", "r")
    assert state.up_to_date and not state.edited and state.source_unchanged
    assert state.settings == {"language": "sv"}


def test_changed_source_or_request_is_not_up_to_date(tmp_path: Path) -> None:
    outputs = outputs_in(tmp_path)
    write_pair(outputs, "hello\n", "s", "r")
    assert not inspect_existing(outputs, "other", "r").up_to_date
    assert not inspect_existing(outputs, "s", "other").up_to_date


def test_edited_markdown_is_detected(tmp_path: Path) -> None:
    outputs = outputs_in(tmp_path)
    write_pair(outputs, "hello\n", "s", "r")
    outputs.markdown.write_text("hello, corrected\n", encoding="utf-8")
    state = inspect_existing(outputs, "s", "r")
    assert state.edited and not state.up_to_date


def test_markdown_without_json_counts_as_edited(tmp_path: Path) -> None:
    outputs = outputs_in(tmp_path)
    outputs.markdown.write_text("written by hand\n", encoding="utf-8")
    assert inspect_existing(outputs, "s", "r").edited

"""Merging speaker turns into the transcript."""

from __future__ import annotations

import json

import pytest

from pytranscribe.errors import EnvironmentProblem
from pytranscribe.model_store import ModelStatus
from pytranscribe.speakers import Turn, assign_speakers, check_ready
from pytranscribe.transcript import Segment, Word


def words(*items: tuple[float, float, str]) -> list[Word]:
    return [Word(a, b, text, 0.9) for a, b, text in items]


def test_segment_is_split_where_the_speaker_changes() -> None:
    segment = Segment(
        0,
        0.0,
        4.0,
        "ja tack nej du",
        words=words((0, 1, "ja"), (1, 2, "tack"), (2, 3, "nej"), (3, 4, "du")),
    )
    turns = [Turn(0.0, 2.05, "SPEAKER_07"), Turn(2.05, 5.0, "SPEAKER_02")]
    result, labels = assign_speakers([segment], turns)
    assert labels == ["Speaker 1", "Speaker 2"]  # numbered by first appearance
    assert [(s.text, s.speaker, s.start, s.end) for s in result] == [
        ("ja tack", "Speaker 1", 0, 2),
        ("nej du", "Speaker 2", 2, 4),
    ]
    assert all(w.speaker == "Speaker 2" for w in result[1].words or [])


def test_words_without_overlap_take_a_neighbour() -> None:
    segment = Segment(0, 0.0, 9.0, "a b c", words=words((0, 1, "a"), (5, 6, "b"), (8, 9, "c")))
    result, _ = assign_speakers([segment], [Turn(0, 1.2, "A"), Turn(7.8, 9, "B")])
    # "b" is 3.8 s from both turns: too far for "nearest", so it inherits from "a".
    assert [(s.text, s.speaker) for s in result] == [("a b", "Speaker 1"), ("c", "Speaker 2")]


def test_segments_without_words_use_the_whole_segment() -> None:
    segments = [Segment(0, 0.0, 5.0, "hej"), Segment(1, 5.0, 10.0, "hallå")]
    result, labels = assign_speakers(segments, [Turn(0, 4.5, "X"), Turn(4.5, 10, "Y")])
    assert [s.speaker for s in result] == ["Speaker 1", "Speaker 2"]
    assert labels == ["Speaker 1", "Speaker 2"]


def test_no_turns_leaves_speakers_empty() -> None:
    result, labels = assign_speakers([Segment(0, 0, 1, "x")], [])
    assert result[0].speaker is None and labels == []


class TestCheckReady:
    def test_model_must_be_downloaded(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("pytranscribe.model_store.hf_token", lambda: "a token is not enough")
        monkeypatch.setattr(
            "pytranscribe.model_store.model_status",
            lambda spec: ModelStatus(spec, downloaded=False),
        )
        with pytest.raises(EnvironmentProblem) as error:
            check_ready()
        assert error.value.code == "speakers_model_missing"
        hint = error.value.hint or ""
        assert "hf auth login" in hint and "pytranscribe models download speakers" in hint

    def test_downloaded_model_is_enough(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("pytranscribe.model_store.hf_token", lambda: None)
        monkeypatch.setattr(
            "pytranscribe.model_store.model_status", lambda spec: ModelStatus(spec, downloaded=True)
        )
        check_ready()  # no login needed once the model is on disk

    def test_cli_fails_before_creating_a_job(
        self, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path
    ) -> None:
        from pytranscribe.cli.main import main
        from tests.fakes import write_wav

        def not_ready() -> None:
            raise EnvironmentProblem("speakers_model_missing", "not downloaded", "download it")

        monkeypatch.setattr("pytranscribe.speakers.check_ready", not_ready)
        recording = write_wav(tmp_path / "a.wav", 2.0)
        assert main(["transcribe", str(recording), "--speakers"]) == 3
        receipt = json.loads(capsys.readouterr().out)
        assert receipt["error"]["code"] == "speakers_model_missing"
        assert "job" not in receipt

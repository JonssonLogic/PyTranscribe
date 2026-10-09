"""Input discovery, output naming, and request validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from pytranscribe.errors import UsageError
from pytranscribe.paths import InputFile, discover_inputs, is_transcript_output, output_paths
from pytranscribe.request import TranscribeRequest


def touch(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    return path


class TestOutputPaths:
    def test_next_to_the_recording(self, tmp_path: Path) -> None:
        item = InputFile(tmp_path / "Föreläsning 3.mp4", tmp_path)
        outputs = output_paths(item)
        assert outputs.markdown == tmp_path / "Föreläsning 3.transcript.md"
        assert outputs.json == tmp_path / "Föreläsning 3.transcript.json"

    def test_out_dir_mirrors_subfolders(self, tmp_path: Path) -> None:
        item = InputFile(tmp_path / "course" / "week1" / "lecture.m4a", tmp_path / "course")
        outputs = output_paths(item, tmp_path / "out")
        assert outputs.markdown == tmp_path / "out" / "week1" / "lecture.transcript.md"

    def test_transcript_outputs_are_recognised(self) -> None:
        assert is_transcript_output(Path("a.transcript.md"))
        assert is_transcript_output(Path("A.Transcript.JSON"))
        assert not is_transcript_output(Path("a.md"))


class TestDiscoverInputs:
    def test_files_folders_and_missing(self, tmp_path: Path) -> None:
        audio = touch(tmp_path / "a.mp3")
        touch(tmp_path / "notes.txt")
        touch(tmp_path / "a.transcript.md")
        touch(tmp_path / "sub" / "b.mp4")
        inputs, missing = discover_inputs([str(tmp_path), str(tmp_path / "nope.wav")])
        assert [i.path for i in inputs] == [audio.resolve()]
        assert missing == [str(tmp_path / "nope.wav")]

    def test_recursive_folder(self, tmp_path: Path) -> None:
        touch(tmp_path / "a.mp3")
        nested = touch(tmp_path / "sub" / "b.mp4")
        inputs, _ = discover_inputs([str(tmp_path)], recursive=True)
        assert nested.resolve() in [i.path for i in inputs]
        assert all(i.base == tmp_path.resolve() for i in inputs)

    def test_glob_patterns_and_explicit_files(self, tmp_path: Path) -> None:
        touch(tmp_path / "x1.wav")
        touch(tmp_path / "x2.wav")
        odd = touch(
            tmp_path / "recording.data"
        )  # named explicitly: accepted whatever the extension
        inputs, missing = discover_inputs(
            [str(tmp_path / "x*.wav"), str(odd), str(tmp_path / "x1.wav")]
        )
        assert [i.path.name for i in inputs] == [
            "recording.data",
            "x1.wav",
            "x2.wav",
        ]  # deduplicated
        assert missing == []

    def test_unmatched_glob_is_missing(self, tmp_path: Path) -> None:
        assert discover_inputs([str(tmp_path / "*.mp3")]) == ([], [str(tmp_path / "*.mp3")])


class TestRequest:
    def test_defaults_are_valid(self) -> None:
        request = TranscribeRequest()
        assert (request.language, request.style, request.quality, request.device) == (
            "auto",
            "standard",
            "auto",
            "auto",
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"language": "de"},
            {"style": "subtitle"},
            {"quality": "max"},
            {"device": "tpu"},
            {"num_speakers": 0},
        ],
    )
    def test_invalid_values(self, kwargs: dict) -> None:
        with pytest.raises(UsageError) as error:
            TranscribeRequest(**kwargs)
        assert error.value.code == "invalid_option"

    def test_speaker_counts_imply_speakers(self) -> None:
        assert TranscribeRequest(num_speakers=2).speakers is True

    def test_conflicting_speaker_counts(self) -> None:
        with pytest.raises(UsageError):
            TranscribeRequest(num_speakers=2, max_speakers=3)
        with pytest.raises(UsageError):
            TranscribeRequest(min_speakers=4, max_speakers=3)

    def test_output_settings_ignore_execution_options(self) -> None:
        a = TranscribeRequest(device="cpu", out_dir="x", force=True, recursive=True)
        assert a.output_settings() == TranscribeRequest().output_settings()

    def test_round_trip_ignores_unknown_keys(self) -> None:
        request = TranscribeRequest(language="sv", terms="a, b", words=True)
        data = {**request.to_dict(), "added_in_a_later_version": 1}
        assert TranscribeRequest.from_dict(data) == request

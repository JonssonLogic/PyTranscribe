"""ffprobe parsing and ffmpeg decoding."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pytranscribe.errors import InputProblem
from pytranscribe.media import (
    choose_audio_stream,
    extract_audio,
    load_audio,
    parse_ffprobe,
    probe,
)
from tests.conftest import requires_ffmpeg
from tests.fakes import write_wav

FFPROBE_VIDEO = {
    "streams": [
        {"index": 0, "codec_type": "video", "codec_name": "h264", "disposition": {"default": 1}},
        {"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "48000",
         "tags": {"language": "swe"}, "disposition": {"default": 0}},
        {"index": 2, "codec_type": "audio", "codec_name": "aac", "channels": 2, "sample_rate": "48000",
         "disposition": {"default": 1}, "duration": "5530.7"},
    ],
    "format": {"format_name": "mov,mp4", "duration": "5530.5", "size": "123456"},
}  # fmt: skip

FFPROBE_AUDIO_WITH_COVER = {
    "streams": [
        {
            "index": 0,
            "codec_type": "audio",
            "codec_name": "mp3",
            "channels": 1,
            "sample_rate": "44100",
        },
        {
            "index": 1,
            "codec_type": "video",
            "codec_name": "mjpeg",
            "disposition": {"attached_pic": 1},
        },
    ],
    "format": {"format_name": "mp3", "duration": "600.0", "size": "999"},
}


def test_parse_video_with_two_audio_streams() -> None:
    info = parse_ffprobe(FFPROBE_VIDEO, Path("lecture.mp4"))
    assert info.has_video
    assert info.duration_s == 5530.7  # longest of format and stream durations
    assert info.size == 123456
    assert [s.index for s in info.audio_streams] == [1, 2]
    assert info.audio_streams[0].language == "swe"
    assert choose_audio_stream(info).index == 2  # the default stream wins


def test_cover_art_is_not_video() -> None:
    info = parse_ffprobe(FFPROBE_AUDIO_WITH_COVER, Path("talk.mp3"))
    assert not info.has_video
    assert choose_audio_stream(info).index == 0


def test_no_audio_stream() -> None:
    info = parse_ffprobe(
        {"streams": [{"index": 0, "codec_type": "video"}], "format": {}}, Path("x.mp4")
    )
    with pytest.raises(InputProblem) as error:
        choose_audio_stream(info)
    assert error.value.code == "no_audio"


@requires_ffmpeg
def test_extract_and_load_a_real_file(tmp_path: Path) -> None:
    source = write_wav(tmp_path / "tone.wav", 3.0, sample_rate=44_100)
    info = probe(source)
    assert info.duration_s == pytest.approx(3.0, abs=0.05)
    progress: list[float] = []
    destination = tmp_path / "work" / "audio.flac"
    extract_audio(source, choose_audio_stream(info), destination, info.duration_s, progress.append)
    assert destination.read_bytes()[:4] == b"fLaC"  # lossless FLAC
    assert destination.stat().st_size < 48_000 * 4 / 3  # well below raw float32
    assert not destination.with_name("audio.flac.partial").exists()
    audio = load_audio(destination)
    assert audio.dtype == np.float32 and audio.flags.writeable
    assert len(audio) == pytest.approx(48_000, abs=400)  # resampled to 16 kHz
    assert 0.05 < float(abs(audio).max()) < 0.2  # the tone survived, scaled to [-1, 1]


@requires_ffmpeg
def test_video_audio_track_is_extracted(tmp_path: Path) -> None:
    video = tmp_path / "lecture.mp4"
    subprocess.run(
        [
            shutil.which("ffmpeg") or "ffmpeg", "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=duration=2:size=160x120:rate=10",
            "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
            "-c:v", "mpeg4", "-c:a", "aac", "-shortest", str(video),
        ],
        check=True,
    )  # fmt: skip
    info = probe(video)
    assert info.has_video and len(info.audio_streams) == 1
    destination = tmp_path / "audio.flac"
    extract_audio(video, choose_audio_stream(info), destination, info.duration_s)
    audio = load_audio(destination)
    assert len(audio) == pytest.approx(32_000, abs=1_600)  # 2 s of sound at 16 kHz
    assert float(abs(audio).max()) > 0.1


@requires_ffmpeg
def test_load_audio_of_a_damaged_file(tmp_path: Path) -> None:
    damaged = tmp_path / "audio.flac"
    damaged.write_bytes(b"fLaC but not really")
    with pytest.raises(InputProblem) as error:
        load_audio(damaged)
    assert error.value.code == "decode_failed"


@requires_ffmpeg
def test_unreadable_file(tmp_path: Path) -> None:
    bogus = tmp_path / "not-audio.mp3"
    bogus.write_text("this is not audio", encoding="utf-8")
    with pytest.raises(InputProblem) as error:
        probe(bogus)
    assert error.value.code == "unreadable_media"

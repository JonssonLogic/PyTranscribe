"""Reading recordings with ffmpeg: probing streams, extracting and loading audio.

ffprobe tells which streams a file has. ffmpeg then extracts the chosen audio stream (for a
video, the picture is never decoded) into the work folder as **lossless FLAC, 16 kHz mono,
16 bit**: exactly the samples Whisper models take, at about 60 MB per hour of speech, a quarter
of raw float32. Lossy formats (MP3, Opus) are avoided because they can cost accuracy. The file
lets a resumed job skip re-reading a long video, and is deleted with the work folder once the
transcript is written. Both programs are found on PATH (``doctor`` checks them).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from pytranscribe import config
from pytranscribe.errors import EnvironmentProblem, InputProblem

_FFMPEG_HINT = "Install ffmpeg (on Windows: `winget install Gyan.FFmpeg`) and open a new terminal."


@dataclass(frozen=True)
class AudioStream:
    """One audio stream of a media file, as reported by ffprobe."""

    index: int
    codec: str | None
    channels: int | None
    sample_rate: int | None
    language: str | None
    default: bool


@dataclass(frozen=True)
class MediaInfo:
    """What ffprobe reports about a recording."""

    path: Path
    duration_s: float
    size: int
    format_name: str | None
    audio_streams: tuple[AudioStream, ...]
    has_video: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "duration_s": round(self.duration_s, 3),
            "size": self.size,
            "format": self.format_name,
            "has_video": self.has_video,
            "audio_streams": [asdict(stream) for stream in self.audio_streams],
        }


def tool_path(name: str) -> str:
    """Absolute path of ``ffmpeg`` or ``ffprobe``.

    Raises:
        EnvironmentProblem: The program is not on PATH.
    """
    path = shutil.which(name)
    if path is None:
        raise EnvironmentProblem(f"{name}_missing", f"{name} was not found on PATH.", _FFMPEG_HINT)
    return path


def probe(path: Path) -> MediaInfo:
    """Describe a recording's streams and duration.

    Raises:
        InputProblem: ffprobe cannot read the file.
        EnvironmentProblem: ffprobe is not installed.
    """
    command = [
        tool_path("ffprobe"), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(path),
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, timeout=300, check=False)
    if result.returncode != 0:
        detail = _last_line(result.stderr)
        raise InputProblem(
            "unreadable_media",
            f"ffprobe could not read {path.name}: {detail}",
            hint="Check that the file is a complete audio or video file.",
        )
    return parse_ffprobe(json.loads(result.stdout.decode("utf-8", errors="replace")), path)


def parse_ffprobe(data: dict[str, Any], path: Path) -> MediaInfo:
    """Turn ffprobe's JSON output into :class:`MediaInfo` (separate for testability)."""
    streams = data.get("streams") or []
    fmt = data.get("format") or {}
    audio = tuple(
        AudioStream(
            index=int(stream["index"]),
            codec=stream.get("codec_name"),
            channels=_int_or_none(stream.get("channels")),
            sample_rate=_int_or_none(stream.get("sample_rate")),
            language=(stream.get("tags") or {}).get("language"),
            default=bool((stream.get("disposition") or {}).get("default")),
        )
        for stream in streams
        if stream.get("codec_type") == "audio"
    )
    # Cover art in audio files is reported as a video stream flagged "attached_pic".
    has_video = any(
        stream.get("codec_type") == "video"
        and not (stream.get("disposition") or {}).get("attached_pic")
        for stream in streams
    )
    durations = [_float_or_none(fmt.get("duration"))]
    durations += [_float_or_none(stream.get("duration")) for stream in streams]
    duration = max((d for d in durations if d is not None), default=0.0)
    size = _int_or_none(fmt.get("size"))
    if size is None:
        size = path.stat().st_size if path.exists() else 0
    return MediaInfo(path, duration, size, fmt.get("format_name"), audio, has_video)


def choose_audio_stream(info: MediaInfo) -> AudioStream:
    """The stream to transcribe: the default audio stream, else the first one.

    Raises:
        InputProblem: The file has no audio.
    """
    if not info.audio_streams:
        raise InputProblem(
            "no_audio",
            f"{info.path.name} contains no audio stream.",
            hint="Check the file; for a video, make sure the recording included sound.",
        )
    defaults = [stream for stream in info.audio_streams if stream.default]
    return defaults[0] if defaults else info.audio_streams[0]


def extract_audio(
    path: Path,
    stream: AudioStream,
    destination: Path,
    duration_s: float,
    on_progress: Callable[[float], None] | None = None,
) -> None:
    """Extract one audio stream as lossless 16 kHz mono 16-bit FLAC in ``destination``.

    Args:
        path: The recording (audio or video).
        stream: Stream to extract (see :func:`choose_audio_stream`). Only this stream is
            decoded; video streams are skipped.
        destination: Output file; written via a temporary name, so it is either complete
            or absent.
        duration_s: Expected duration, for progress reporting.
        on_progress: Called with the number of seconds extracted so far.

    Raises:
        InputProblem: ffmpeg failed to decode the stream.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    command = [
        tool_path("ffmpeg"), "-nostdin", "-hide_banner", "-v", "error", "-y",
        "-i", str(path), "-map", f"0:{stream.index}",
        "-ac", "1", "-ar", str(config.SAMPLE_RATE), "-sample_fmt", "s16",
        "-c:a", "flac", "-f", "flac",
        "-progress", "pipe:1", "-nostats", str(partial),
    ]  # fmt: skip
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    errors: list[bytes] = []
    # Drain stderr in the background so a chatty ffmpeg can never block on a full pipe.
    drain = threading.Thread(target=lambda: errors.append(process.stderr.read()), daemon=True)  # type: ignore[union-attr]
    drain.start()
    assert process.stdout is not None
    for raw_line in process.stdout:
        key, _, value = raw_line.decode("ascii", errors="ignore").strip().partition("=")
        # ffmpeg reports microseconds under both names (out_time_ms is a historic misnomer).
        if key in ("out_time_us", "out_time_ms") and value.isdigit() and on_progress:
            on_progress(min(duration_s or float("inf"), int(value) / 1_000_000))
    process.wait()
    drain.join(timeout=5)
    if process.returncode != 0:
        partial.unlink(missing_ok=True)
        raise InputProblem(
            "decode_failed",
            f"ffmpeg could not decode the audio of {path.name}: {_last_line(b''.join(errors))}",
            hint="Check that the file plays in a media player; it may be damaged or incomplete.",
        )
    os.replace(partial, destination)


def load_audio(path: Path) -> np.ndarray:
    """Decode extracted audio into float32 samples in [-1, 1] (about 230 MB of RAM per hour).

    Raises:
        InputProblem: The file cannot be decoded (e.g. a damaged work file).
    """
    command = [
        tool_path("ffmpeg"), "-nostdin", "-hide_banner", "-v", "error", "-i", str(path),
        "-ac", "1", "-ar", str(config.SAMPLE_RATE), "-f", "f32le", "-acodec", "pcm_f32le", "-",
    ]  # fmt: skip
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        raise InputProblem(
            "decode_failed",
            f"ffmpeg could not read the extracted audio {path}: {_last_line(result.stderr)}",
            hint="Run the command again; the work files are recreated if needed.",
        )
    # A writable copy: some libraries (PyTorch) warn about read-only buffers.
    return np.frombuffer(result.stdout, dtype=np.float32).copy()


def _last_line(data: bytes) -> str:
    lines = [line for line in data.decode("utf-8", errors="replace").splitlines() if line.strip()]
    return lines[-1].strip() if lines else "unknown error"


def _int_or_none(value: Any) -> int | None:
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float_or_none(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

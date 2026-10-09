"""Test doubles for the heavy parts of the pipeline (models, VAD, diarization).

The fakes are deterministic and fast, so the pipeline, job system and CLI can be tested
end to end without downloading models or using the GPU. Real ffmpeg is still used for
probing and decoding (it is a hard requirement of the tool).
"""

from __future__ import annotations

import math
import wave
from collections.abc import Callable
from pathlib import Path

import numpy as np

from pytranscribe import config
from pytranscribe.engine import DecodeOptions, EngineManager, GpuOutOfMemory
from pytranscribe.model_catalog import DeviceInfo, ModelChoice
from pytranscribe.pipeline import PipelineServices
from pytranscribe.speakers import Turn
from pytranscribe.transcript import Segment, Word
from pytranscribe.vad import SpeechRegion


def write_wav(
    path: Path, seconds: float, *, sample_rate: int = 16_000, tone_hz: float = 220.0
) -> Path:
    """Write a mono 16-bit WAV with a quiet tone (ffmpeg can probe and decode it)."""
    t = np.arange(int(seconds * sample_rate), dtype=np.float64) / sample_rate
    samples = (3000 * np.sin(2 * math.pi * tone_hz * t)).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return path


class FakeEngine:
    """Produces one segment per ``segment_seconds`` of audio, with predictable text.

    The text of a segment is ``"Mening <second>."`` where ``<second>`` is its absolute start
    time, so tests can check timestamps and ordering. Calls are recorded in ``calls``.
    """

    def __init__(
        self,
        choice: ModelChoice,
        *,
        languages: dict[str, float] | None = None,
        segment_seconds: float = 5.0,
        calls: list[tuple[str, float, float]] | None = None,
        fail_at_offset: float | None = None,
        texts: Callable[[float], str] | None = None,
        decode_options: list[DecodeOptions] | None = None,
    ) -> None:
        self.choice = choice
        self.languages = languages if languages is not None else {"sv": 0.9, "no": 0.05, "en": 0.05}
        self.segment_seconds = segment_seconds
        self.calls = calls if calls is not None else []
        self.fail_at_offset = fail_at_offset
        self.texts = texts or (lambda start: f"Mening {int(start)}.")
        self.decode_options = decode_options if decode_options is not None else []
        self.closed = False

    def language_probabilities(self, audio: np.ndarray) -> dict[str, float]:
        self.calls.append(("detect", 0.0, len(audio) / config.SAMPLE_RATE))
        return dict(self.languages)

    def transcribe(
        self,
        audio: np.ndarray,
        options: DecodeOptions,
        offset: float = 0.0,
        on_progress: Callable[[float], None] | None = None,
    ) -> list[Segment]:
        duration = len(audio) / config.SAMPLE_RATE
        self.calls.append(("transcribe", offset, duration))
        self.decode_options.append(options)
        if self.fail_at_offset is not None and offset >= self.fail_at_offset:
            raise KeyboardInterrupt  # simulates the process being stopped mid-job
        segments = []
        start = 0.0
        while start < duration - 0.5:
            end = min(duration, start + self.segment_seconds)
            text = self.texts(offset + start)
            words = None
            if options.word_timestamps:
                parts = text.split()
                step = (end - start) / max(1, len(parts))
                words = [
                    Word(offset + start + i * step, offset + start + (i + 1) * step, part, 0.9)
                    for i, part in enumerate(parts)
                ]
            segments.append(
                Segment(
                    id=0,
                    start=offset + start,
                    end=offset + end,
                    text=text,
                    avg_logprob=-0.2,
                    no_speech_prob=0.01,
                    compression_ratio=1.2,
                    temperature=0.0,
                    words=words,
                )
            )
            if on_progress:
                on_progress(end)
            start = end
        return segments

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def close(self) -> None:
        self.closed = True


class FakeEngineFactory:
    """Creates :class:`FakeEngine` instances and records which models were loaded.

    Args:
        out_of_memory: Model keys that raise :class:`GpuOutOfMemory` when loaded on the GPU.
        engine_kwargs: Passed to every :class:`FakeEngine`.
    """

    def __init__(self, *, out_of_memory: tuple[str, ...] = (), **engine_kwargs: object) -> None:
        self.out_of_memory = out_of_memory
        self.engine_kwargs = engine_kwargs
        self.loaded: list[tuple[str, str]] = []
        self.calls: list[tuple[str, float, float]] = []
        self.decode_options: list[DecodeOptions] = []

    def __call__(self, choice: ModelChoice) -> FakeEngine:
        if choice.device == "cuda" and choice.spec.key in self.out_of_memory:
            raise GpuOutOfMemory("CUDA failed with error out of memory")
        self.loaded.append((choice.spec.key, choice.device))
        return FakeEngine(
            choice,
            calls=self.calls,
            decode_options=self.decode_options,
            **self.engine_kwargs,  # type: ignore[arg-type]
        )


class FakeDiarizer:
    """Alternates two speakers every ``turn_seconds``."""

    def __init__(self, turn_seconds: float = 10.0) -> None:
        self.turn_seconds = turn_seconds

    def diarize(self, audio: np.ndarray, **_: object) -> list[Turn]:
        duration = len(audio) / config.SAMPLE_RATE
        turns, start, index = [], 0.0, 0
        while start < duration:
            end = min(duration, start + self.turn_seconds)
            turns.append(Turn(start, end, f"SPEAKER_0{index % 2}"))
            start, index = end, index + 1
        return turns


def every_n_seconds(
    step: float = 30.0, length: float = 20.0
) -> Callable[[np.ndarray], list[SpeechRegion]]:
    """Fake VAD: speech for ``length`` seconds every ``step`` seconds."""

    def find_speech(audio: np.ndarray) -> list[SpeechRegion]:
        duration = len(audio) / config.SAMPLE_RATE
        regions, start = [], 0.0
        while start < duration:
            regions.append(SpeechRegion(start, min(duration, start + length)))
            start += step
        return regions

    return find_speech


def fake_services(
    work_root: Path,
    factory: FakeEngineFactory | None = None,
    *,
    gpu: bool = True,
    free_vram_gb: float = 3.5,
    find_speech: Callable[[np.ndarray], list[SpeechRegion]] | None = None,
) -> PipelineServices:
    """Pipeline services with fake models/VAD/diarization and real ffmpeg."""
    return PipelineServices(
        engines=EngineManager(factory or FakeEngineFactory()),
        find_speech=find_speech or every_n_seconds(),
        device_info=lambda: DeviceInfo(
            cuda_available=gpu, free_vram_gb=free_vram_gb if gpu else None
        ),
        diarizer_factory=FakeDiarizer,
        work_root=lambda: work_root,
        record_speed=lambda *args: None,
    )

"""The engine interface: what the pipeline needs from a speech-recognition backend.

An engine wraps one loaded model. The pipeline only talks to this protocol, so another
backend (whisper.cpp, a different model family, a remote service) can be added by writing a
class with these four methods and registering a factory in :mod:`pytranscribe.engine`.
Tests use a fake engine with the same methods.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from pytranscribe.config import DECODING, DecodingDefaults
from pytranscribe.model_catalog import ModelChoice
from pytranscribe.transcript import Segment


@dataclass(frozen=True)
class DecodeOptions:
    """Per-recording decoding options.

    Attributes:
        language: Language code passed to the model (``"sv"`` or ``"en"``).
        beam_size: Beam search width.
        batch_size: >1 enables batched inference.
        word_timestamps: Compute per-word timing (needed for speaker labels).
        hotwords: Glossary terms joined into one prompt string, or None.
        decoding: Shared thresholds (see :data:`pytranscribe.config.DECODING`).
    """

    language: str
    beam_size: int
    batch_size: int = 1
    word_timestamps: bool = False
    hotwords: str | None = None
    decoding: DecodingDefaults = field(default=DECODING)


#: Called with "seconds of this audio chunk decoded so far".
ProgressCallback = Callable[[float], None]


class Engine(Protocol):
    """A loaded speech-recognition model."""

    choice: ModelChoice

    def language_probabilities(self, audio: np.ndarray) -> dict[str, float]:
        """Probability per language code for up to 30 s of 16 kHz audio."""
        ...

    def transcribe(
        self,
        audio: np.ndarray,
        options: DecodeOptions,
        offset: float = 0.0,
        on_progress: ProgressCallback | None = None,
    ) -> list[Segment]:
        """Transcribe a chunk of audio.

        Args:
            audio: 16 kHz mono float32 samples.
            options: Decoding options.
            offset: Position of the chunk in the recording; added to all timestamps.
            on_progress: Called as decoding advances.

        Raises:
            GpuOutOfMemory: The GPU ran out of memory.
        """
        ...

    def count_tokens(self, text: str) -> int:
        """Number of tokens ``text`` takes in the model's prompt."""
        ...

    def close(self) -> None:
        """Release the model and its GPU memory."""
        ...


#: Creates an engine for a model choice (loading the model).
EngineFactory = Callable[[ModelChoice], Engine]


class GpuOutOfMemory(RuntimeError):
    """The GPU ran out of memory while loading or running a model."""


class GpuFailure(RuntimeError):
    """The GPU could not be used (driver, library or device problem other than memory)."""


def is_out_of_memory(error: BaseException) -> bool:
    """True if an exception from CTranslate2/CUDA means "out of GPU memory"."""
    text = str(error).lower()
    return "out of memory" in text or "cuda_error_out_of_memory" in text

"""The production engine: faster-whisper (CTranslate2) running Whisper-family models."""

from __future__ import annotations

import gc
import os
from typing import Any

import numpy as np

from pytranscribe.engine.base import (
    DecodeOptions,
    GpuFailure,
    GpuOutOfMemory,
    ProgressCallback,
    is_out_of_memory,
)
from pytranscribe.errors import EnvironmentProblem
from pytranscribe.gpu import setup_cuda_dll_paths
from pytranscribe.model_catalog import ModelChoice
from pytranscribe.model_store import install_hint, local_model_dir
from pytranscribe.transcript import Segment, Word


def cpu_threads() -> int:
    """Threads for CPU decoding: the physical cores (half the logical ones)."""
    return max(1, (os.cpu_count() or 2) // 2)


class FasterWhisperEngine:
    """A Whisper-family model loaded with faster-whisper.

    The model is read from the local Hugging Face cache only; it is never downloaded here
    (``pytranscribe models download`` does that).

    Raises:
        GpuOutOfMemory: Not enough GPU memory to load the model.
        GpuFailure: The GPU could not be used for another reason.
        EnvironmentProblem: The model is not downloaded (``model_missing``).
    """

    def __init__(self, choice: ModelChoice) -> None:
        setup_cuda_dll_paths()  # must happen before ctranslate2 is imported
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        self.choice = choice
        source, revision = choice.spec.repo_id, choice.spec.revision
        if choice.spec.convert:
            # Opt-in models are converted locally (see pytranscribe.model_store).
            folder = local_model_dir(choice.spec)
            if not (folder / "model.bin").is_file():
                raise EnvironmentProblem(
                    "model_missing",
                    f"Model {choice.spec.key} is not installed.",
                    hint=install_hint(choice.spec),
                )
            source, revision = str(folder), None
        kwargs: dict[str, Any] = {
            "device": choice.device,
            "compute_type": choice.compute_type,
            "cpu_threads": cpu_threads() if choice.device == "cpu" else 0,
            "revision": revision,
        }
        try:
            # Local files only: transcription never downloads (see pytranscribe.offline).
            self._model = WhisperModel(source, local_files_only=True, **kwargs)
        except RuntimeError as error:
            if is_out_of_memory(error):
                raise GpuOutOfMemory(str(error)) from error
            if choice.device == "cuda":
                raise GpuFailure(str(error)) from error
            raise
        except Exception as error:
            if is_missing_model(error):
                raise EnvironmentProblem(
                    "model_missing",
                    f"Model {choice.spec.key} ({choice.spec.repo_id}) is not downloaded.",
                    hint=install_hint(choice.spec),
                ) from error
            raise
        self._batched = BatchedInferencePipeline(self._model) if choice.batch_size > 1 else None

    def language_probabilities(self, audio: np.ndarray) -> dict[str, float]:
        """Probability per language for up to 30 s of audio."""
        _, _, probabilities = self._model.detect_language(audio=np.asarray(audio, dtype=np.float32))
        return {language: float(p) for language, p in probabilities}

    def transcribe(
        self,
        audio: np.ndarray,
        options: DecodeOptions,
        offset: float = 0.0,
        on_progress: ProgressCallback | None = None,
    ) -> list[Segment]:
        """Transcribe a chunk; timestamps are shifted by ``offset`` seconds."""
        decoding = options.decoding
        kwargs: dict[str, Any] = {
            "language": options.language,
            "task": "transcribe",
            "beam_size": options.beam_size,
            "temperature": list(decoding.temperature),
            "compression_ratio_threshold": decoding.compression_ratio_threshold,
            "log_prob_threshold": decoding.log_prob_threshold,
            "no_speech_threshold": decoding.no_speech_threshold,
            "condition_on_previous_text": decoding.condition_on_previous_text,
            "word_timestamps": options.word_timestamps,
            "hotwords": options.hotwords,
            "vad_filter": True,
        }
        samples = np.asarray(audio, dtype=np.float32)
        try:
            if self._batched is not None:
                segments, _ = self._batched.transcribe(
                    samples, batch_size=options.batch_size, **kwargs
                )
            else:
                segments, _ = self._model.transcribe(samples, **kwargs)
            results = []
            for raw in segments:  # decoding happens lazily while iterating
                results.append(_to_segment(raw, offset))
                if on_progress is not None:
                    on_progress(float(raw.end))
            return results
        except RuntimeError as error:
            if is_out_of_memory(error):
                raise GpuOutOfMemory(str(error)) from error
            raise

    def count_tokens(self, text: str) -> int:
        """Tokens ``text`` takes as a prompt (faster-whisper prefixes a space)."""
        encoding = self._model.hf_tokenizer.encode(" " + text.strip(), add_special_tokens=False)
        return len(encoding.ids)

    def close(self) -> None:
        """Drop the model; CTranslate2 frees its GPU memory when the object is deleted."""
        self._batched = None
        if getattr(self, "_model", None) is not None:
            del self._model
        gc.collect()


def is_missing_model(error: BaseException) -> bool:
    """True if loading failed only because the model is not in the local cache."""
    try:
        from huggingface_hub.errors import LocalEntryNotFoundError

        if isinstance(error, LocalEntryNotFoundError):
            return True
    except ImportError:  # pragma: no cover - very old huggingface_hub
        pass
    text = str(error).lower()
    return "local_files_only" in text or "cannot find the requested files" in text


def _to_segment(raw: Any, offset: float) -> Segment:
    words = None
    if getattr(raw, "words", None):
        words = [
            Word(
                start=offset + float(word.start),
                end=offset + float(word.end),
                text=word.word.strip(),
                probability=float(word.probability),
            )
            for word in raw.words
        ]
    return Segment(
        id=0,
        start=offset + float(raw.start),
        end=offset + float(raw.end),
        text=raw.text.strip(),
        avg_logprob=float(raw.avg_logprob),
        no_speech_prob=float(raw.no_speech_prob),
        compression_ratio=float(raw.compression_ratio),
        temperature=float(raw.temperature) if raw.temperature is not None else None,
        words=words,
    )

"""Speaker diarization with pyannote ``speaker-diarization-community-1``.

The model is free but gated on Hugging Face. It is downloaded once with
``pytranscribe models download speakers``, which needs an account that has accepted the
model's conditions (see :data:`SETUP_HINT`). This module only ever loads it from the local
cache, and pyannote's telemetry is switched off (see :mod:`pytranscribe.offline`), so speaker
labelling makes no network requests.

Audio is passed in memory (``{"waveform", "sample_rate"}``), which avoids pyannote's file
decoding (torchcodec needs FFmpeg DLLs on Windows). The pipeline runs on the CPU by default
to leave the GPU to the transcription models; PyTorch on Windows is CPU-only anyway.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from pytranscribe import config
from pytranscribe.errors import EnvironmentProblem
from pytranscribe.model_catalog import CATALOG
from pytranscribe.model_store import model_status
from pytranscribe.speakers.assign import Turn

MODEL = CATALOG["speakers"]
MODEL_PAGE = f"https://huggingface.co/{MODEL.repo_id}"
#: How to get the model: the one step that needs the internet and a (free) account.
SETUP_HINT = (
    f"One-time setup (the only online step): accept the conditions at {MODEL_PAGE}, run "
    "`uvx --from huggingface-hub hf auth login`, then `pytranscribe models download speakers`. "
    "After that, speaker labels work offline and the login is no longer needed."
)


def local_model_dir() -> str | None:
    """Path of the downloaded model in the Hugging Face cache, or None."""
    status = model_status(MODEL)
    return status.path if status.downloaded else None


class PyannoteDiarizer:
    """Wraps a loaded pyannote pipeline."""

    def __init__(self, device: str = "cpu") -> None:
        from pyannote.audio import Pipeline

        source = local_model_dir()
        if source is None:  # never downloaded here: see pytranscribe.offline
            raise EnvironmentProblem(
                "speakers_model_missing",
                "The speaker-labelling model is not downloaded.",
                hint=SETUP_HINT,
            )
        try:
            pipeline = Pipeline.from_pretrained(source)  # local folder: no network
        except Exception as error:
            raise EnvironmentProblem(
                "speakers_model_unavailable",
                f"Could not load the speaker-labelling model from {source}: {error}",
                hint="Download it again: `pytranscribe models download speakers`.",
            ) from error
        if pipeline is None:
            raise EnvironmentProblem(
                "speakers_model_unavailable",
                f"The speaker-labelling model in {source} could not be loaded.",
                hint="Download it again: `pytranscribe models download speakers`.",
            )
        if device == "cuda":
            import torch

            if torch.cuda.is_available():
                pipeline.to(torch.device("cuda"))
        self._pipeline = pipeline

    def diarize(
        self,
        audio: np.ndarray,
        *,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[Turn]:
        """Speaker turns for 16 kHz mono audio, using pyannote's exclusive output."""
        import torch

        waveform = torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32)).unsqueeze(0)
        options: dict[str, Any] = {
            key: value
            for key, value in (
                ("num_speakers", num_speakers),
                ("min_speakers", min_speakers),
                ("max_speakers", max_speakers),
            )
            if value is not None
        }
        output = self._pipeline(
            {"waveform": waveform, "sample_rate": config.SAMPLE_RATE}, **options
        )
        annotation = getattr(output, "exclusive_speaker_diarization", None)
        if annotation is None:
            annotation = getattr(output, "speaker_diarization", output)
        return sorted(_turns(annotation), key=lambda turn: turn.start)


def _turns(annotation: Any) -> list[Turn]:
    """Read (segment, label) pairs from a pyannote Annotation-like object."""
    if hasattr(annotation, "itertracks"):
        pairs = ((segment, label) for segment, _, label in annotation.itertracks(yield_label=True))
    else:
        pairs = iter(annotation)
    return [Turn(float(segment.start), float(segment.end), str(label)) for segment, label in pairs]

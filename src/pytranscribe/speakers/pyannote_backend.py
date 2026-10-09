"""Speaker diarization with pyannote ``speaker-diarization-community-1``.

The model is gated on Hugging Face: accept its conditions once at
https://huggingface.co/pyannote/speaker-diarization-community-1 and provide a token
(``HF_TOKEN`` or ``hf auth login``). After the first download it is loaded from the local
cache, so later runs work offline.

Audio is passed in memory (``{"waveform", "sample_rate"}``), which avoids pyannote's file
decoding (torchcodec needs FFmpeg DLLs on Windows). The pipeline runs on the CPU by default
to leave the GPU to the transcription models; PyTorch on Windows is CPU-only anyway.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from pytranscribe import config
from pytranscribe.errors import EnvironmentProblem
from pytranscribe.model_catalog import CATALOG
from pytranscribe.model_store import hf_token, model_status
from pytranscribe.speakers.assign import Turn

log = logging.getLogger(__name__)

MODEL = CATALOG["speakers"]
MODEL_PAGE = f"https://huggingface.co/{MODEL.repo_id}"


def local_model_dir() -> str | None:
    """Path of the downloaded model in the Hugging Face cache, or None."""
    status = model_status(MODEL)
    return status.path if status.downloaded else None


class PyannoteDiarizer:
    """Wraps a loaded pyannote pipeline."""

    def __init__(self, device: str = "cpu") -> None:
        from pyannote.audio import Pipeline

        source = local_model_dir()
        token = hf_token()
        if source is None and token is None:
            raise EnvironmentProblem(
                "speakers_token_missing",
                "The speaker-labelling model is not downloaded and no Hugging Face token is set.",
                hint=(
                    f"Accept the conditions at {MODEL_PAGE}, create a read token at "
                    "https://huggingface.co/settings/tokens, then run `uvx --from huggingface-hub hf auth login` "
                    "(or set HF_TOKEN) and `pytranscribe models download speakers`."
                ),
            )
        try:
            if source is not None:
                pipeline = Pipeline.from_pretrained(source)
            else:
                log.info("Downloading %s (first use only)", MODEL.repo_id)
                pipeline = Pipeline.from_pretrained(MODEL.repo_id, token=token)
        except Exception as error:
            raise EnvironmentProblem(
                "speakers_model_unavailable",
                f"Could not load the speaker-labelling model: {error}",
                hint=f"Make sure you accepted the conditions at {MODEL_PAGE} with the account of your token.",
            ) from error
        if pipeline is None:  # pyannote returns None when access to the gated model is denied
            raise EnvironmentProblem(
                "speakers_model_unavailable",
                "Access to the speaker-labelling model was denied.",
                hint=f"Accept the conditions at {MODEL_PAGE} with the account of your token.",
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

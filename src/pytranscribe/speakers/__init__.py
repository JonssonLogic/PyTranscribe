"""Speaker labels ("who said what"), an optional feature (SPEC.md section 3.7).

The diarization backend (pyannote) needs PyTorch and is installed with the ``speakers``
extra; this package can be imported without it. :func:`create_diarizer` checks the
installation and returns the backend; :func:`assign_speakers` (pure logic) merges its
speaker turns into the transcript.

To use another diarization backend, implement :class:`Diarizer` and return it from
:func:`create_diarizer`.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from pytranscribe.errors import EnvironmentProblem
from pytranscribe.speakers.assign import Turn, assign_speakers

__all__ = [
    "Diarizer",
    "Turn",
    "assign_speakers",
    "check_ready",
    "create_diarizer",
    "speakers_installed",
]

INSTALL_HINT = (
    'Install the speakers extra: uv tool install --editable "<path to PyTranscribe>[speakers]" '
    "(see README, 'Speaker labels')."
)


class Diarizer(Protocol):
    """Finds speaker turns in a recording."""

    def diarize(
        self,
        audio: np.ndarray,
        *,
        num_speakers: int | None = None,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
    ) -> list[Turn]:
        """Return non-overlapping speaker turns for 16 kHz mono audio."""
        ...


def speakers_installed() -> tuple[bool, str | None]:
    """Whether the optional speaker-labelling packages can be imported."""
    try:
        import pyannote.audio  # noqa: F401
    except Exception as error:  # ImportError, or a broken torch installation
        return False, f"{type(error).__name__}: {error}"
    return True, None


def check_ready() -> None:
    """Fail fast, before a long transcription, if speaker labelling cannot work.

    Cheap checks only (no PyTorch import): the packages are present, and the model is either
    downloaded or downloadable with a Hugging Face token.

    Raises:
        EnvironmentProblem: ``speakers_not_installed`` or ``speakers_token_missing``.
    """
    import importlib.util

    from pytranscribe.model_catalog import CATALOG
    from pytranscribe.model_store import hf_token, model_status

    if importlib.util.find_spec("pyannote") is None or importlib.util.find_spec("torch") is None:
        raise EnvironmentProblem(
            "speakers_not_installed",
            "Speaker labels need the optional 'speakers' packages (pyannote.audio, torch).",
            hint=INSTALL_HINT,
        )
    spec = CATALOG["speakers"]
    if not model_status(spec).downloaded and hf_token() is None:
        raise EnvironmentProblem(
            "speakers_token_missing",
            "The speaker-labelling model is not downloaded and no Hugging Face token is set.",
            hint=(
                f"One-time setup: accept the conditions at https://huggingface.co/{spec.repo_id}, "
                "run `uvx --from huggingface-hub hf auth login` (or set HF_TOKEN), then "
                "`pytranscribe models download speakers`."
            ),
        )


def create_diarizer() -> Diarizer:
    """Create the pyannote backend.

    Raises:
        EnvironmentProblem: The extra is not installed, or the model is neither downloaded
            nor downloadable (missing Hugging Face token or accepted terms).
    """
    installed, error = speakers_installed()
    if not installed:
        raise EnvironmentProblem(
            "speakers_not_installed",
            f"Speaker labels need the optional 'speakers' packages ({error}).",
            hint=INSTALL_HINT,
        )
    from pytranscribe.speakers.pyannote_backend import PyannoteDiarizer

    return PyannoteDiarizer()

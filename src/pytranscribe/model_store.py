"""Downloading models and checking which ones are present (``pytranscribe models``).

Models live in the standard Hugging Face cache (``%USERPROFILE%\\.cache\\huggingface`` on
Windows), shared with other tools. Whisper models are fetched with the same file list
faster-whisper uses, so a model downloaded here is found by the engine and vice versa.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pytranscribe.errors import EnvironmentProblem, UsageError
from pytranscribe.model_catalog import CATALOG, ModelSpec

#: Files faster-whisper needs from a CTranslate2 model repository (same list as its own).
WHISPER_FILES = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]

_GIB = 1024**3


@dataclass(frozen=True)
class ModelStatus:
    """Whether a model is in the local cache, and where."""

    spec: ModelSpec
    downloaded: bool
    path: str | None = None
    size_gb: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.spec.key,
            "repo_id": self.spec.repo_id,
            "revision": self.spec.revision,
            "kind": self.spec.kind,
            "description": self.spec.description,
            "download_gb": self.spec.download_gb,
            "downloaded": self.downloaded,
            "size_gb": self.size_gb,
            "path": self.path,
        }


def hf_token() -> str | None:
    """The Hugging Face token from ``HF_TOKEN`` or a stored ``hf auth login``, if any."""
    try:
        from huggingface_hub import get_token

        return get_token()
    except Exception:
        return None


def model_status(spec: ModelSpec) -> ModelStatus:
    """Check the local cache for ``spec`` without touching the network."""
    from huggingface_hub import snapshot_download

    try:
        path = Path(
            snapshot_download(
                spec.repo_id,
                revision=spec.revision,
                allow_patterns=_patterns(spec),
                local_files_only=True,
            )
        )
    except Exception:
        return ModelStatus(spec, downloaded=False)
    marker = "model.bin" if spec.kind == "whisper" else "config.yaml"
    if not (path / marker).exists():
        return ModelStatus(spec, downloaded=False, path=str(path))
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return ModelStatus(spec, downloaded=True, path=str(path), size_gb=round(size / _GIB, 2))


def resolve_names(names: list[str]) -> list[ModelSpec]:
    """Look up model names given on the command line.

    Raises:
        UsageError: A name is not in the catalog.
    """
    unknown = [name for name in names if name not in CATALOG]
    if unknown:
        raise UsageError(
            "unknown_model",
            f"Unknown model name(s): {', '.join(unknown)}.",
            hint=f"Choose from: {', '.join(CATALOG)}.",
        )
    return [CATALOG[name] for name in names]


def download(spec: ModelSpec) -> ModelStatus:
    """Download ``spec`` into the cache (no-op for files already present).

    Raises:
        EnvironmentProblem: The download failed (network, missing token, terms not accepted).
    """
    from huggingface_hub import snapshot_download

    token = None
    if spec.kind == "diarization":
        token = hf_token()
        if token is None:
            raise EnvironmentProblem(
                "speakers_token_missing",
                "Downloading the speaker-labelling model needs a Hugging Face token.",
                hint=_gated_hint(spec),
            )
    try:
        snapshot_download(
            spec.repo_id, revision=spec.revision, allow_patterns=_patterns(spec), token=token
        )
    except Exception as error:
        hint = (
            _gated_hint(spec)
            if spec.kind == "diarization"
            else "Check the internet connection and try again."
        )
        raise EnvironmentProblem(
            "download_failed", f"Could not download {spec.key} ({spec.repo_id}): {error}", hint=hint
        ) from error
    status = model_status(spec)
    if not status.downloaded:
        # The repository answered, but without the model file (e.g. a revision that only
        # holds weights in another format). Report it instead of pretending success.
        raise EnvironmentProblem(
            "download_incomplete",
            f"{spec.repo_id} (revision {spec.revision or 'default'}) has no usable model file.",
            hint="This is a bug in the model catalog; please report it.",
        )
    return status


def _patterns(spec: ModelSpec) -> list[str] | None:
    return WHISPER_FILES if spec.kind == "whisper" else None


def _gated_hint(spec: ModelSpec) -> str:
    return (
        f"Accept the conditions at https://huggingface.co/{spec.repo_id}, create a read token at "
        "https://huggingface.co/settings/tokens, run `uvx --from huggingface-hub hf auth login` (or set HF_TOKEN), then retry."
    )

"""Downloading, converting and removing models; checking which ones are present.

Most models live in the standard Hugging Face cache (``%USERPROFILE%\\.cache\\huggingface`` on
Windows), shared with other tools. Whisper models are fetched with the same file list
faster-whisper uses, so a model downloaded here is found by the engine and vice versa.

Models marked ``convert`` in the catalog (the opt-in strict style) have no ready-made
CTranslate2 file on the Hub. ``download`` fetches their original weights, converts them into
``<app home>/models/<key>`` and then deletes the downloaded originals, which are only needed
for the conversion. Converting needs the optional ``strict`` packages (transformers, torch).

This is the only module that uses the network, and only from ``pytranscribe models
download``; every other command runs with model downloads disabled (see
:mod:`pytranscribe.offline`).
"""

from __future__ import annotations

import importlib.util
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pytranscribe.errors import EnvironmentProblem, UsageError
from pytranscribe.model_catalog import CATALOG, ModelSpec
from pytranscribe.paths import models_dir

log = logging.getLogger(__name__)

#: Files faster-whisper needs from a CTranslate2 model repository (same list as its own).
WHISPER_FILES = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]
#: Files copied from the original repository next to a converted model.
CONVERT_COPY_FILES = ["tokenizer.json", "preprocessor_config.json"]

_GIB = 1024**3


@dataclass(frozen=True)
class ModelStatus:
    """Whether a model is present locally, and where."""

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
            "opt_in": self.spec.convert,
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


def local_model_dir(spec: ModelSpec) -> Path:
    """Where a locally converted model lives."""
    return models_dir() / spec.key


def install_hint(spec: ModelSpec) -> str:
    """How to get a model that is missing."""
    if spec.convert:
        return (
            "This model is opt-in. Install the extra once with "
            '`uv tool install --editable "<path to PyTranscribe>[speakers,strict]" --force`, '
            f"then run `pytranscribe models download {spec.key}` (downloads about "
            f"{spec.download_gb:.0f} GB once and converts it)."
        )
    return f"Run `pytranscribe models download {spec.key}` once, while online."


def model_status(spec: ModelSpec) -> ModelStatus:
    """Check whether ``spec`` is present locally, without touching the network."""
    if spec.convert:
        folder = local_model_dir(spec)
        if not (folder / "model.bin").is_file():
            return ModelStatus(spec, downloaded=False)
        return ModelStatus(spec, downloaded=True, path=str(folder), size_gb=_size_gb(folder))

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
    return ModelStatus(spec, downloaded=True, path=str(path), size_gb=_size_gb(path))


def require_installed(spec: ModelSpec) -> None:
    """Fail fast, before a long job, if a model is not present.

    Raises:
        EnvironmentProblem: ``model_missing``, with a hint on how to install it.
    """
    if not model_status(spec).downloaded:
        raise EnvironmentProblem(
            "model_missing", f"Model {spec.key} is not installed.", hint=install_hint(spec)
        )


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
    """Download ``spec`` (converting it if needed); a no-op for models already present.

    Raises:
        EnvironmentProblem: The download or conversion failed (network, missing token,
            terms not accepted, conversion packages not installed).
    """
    if spec.convert:
        return _download_and_convert(spec)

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


def remove(spec: ModelSpec) -> float:
    """Delete a model from this machine. Returns the gigabytes freed (0 if not present).

    For a converted model this removes its folder and any leftover original weights; for a
    Hub model, its revision in the Hugging Face cache. Files shared with other cached
    revisions (for example identical files on two branches) are kept.
    """
    freed = 0
    if spec.convert:
        folder = local_model_dir(spec)
        if folder.exists():
            freed += _size_bytes(folder)
            shutil.rmtree(folder)
    freed += remove_cached_revision(spec.repo_id, spec.revision)
    return round(freed / _GIB, 2)


def remove_cached_revision(repo_id: str, revision: str | None) -> int:
    """Delete one revision of a repository from the Hugging Face cache; returns bytes freed.

    Blobs that other cached revisions still use are kept.
    """
    try:
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
    except Exception:  # no cache yet, or an unreadable one: nothing to remove
        return 0
    wanted = revision or "main"
    hashes = [
        cached.commit_hash
        for repo in cache.repos
        if repo.repo_id == repo_id
        for cached in repo.revisions
        if wanted in cached.refs
    ]
    if not hashes:
        return 0
    strategy = cache.delete_revisions(*hashes)
    freed = int(strategy.expected_freed_size)
    strategy.execute()
    return freed


def _download_and_convert(spec: ModelSpec) -> ModelStatus:
    """Fetch the original weights of ``spec`` and convert them to CTranslate2 locally."""
    status = model_status(spec)
    if status.downloaded:
        return status
    if (
        importlib.util.find_spec("transformers") is None
        or importlib.util.find_spec("torch") is None
    ):
        raise EnvironmentProblem(
            "strict_not_installed",
            f"Converting {spec.key} needs the optional 'strict' packages (transformers, torch).",
            hint=install_hint(spec),
        )
    from pytranscribe.gpu import setup_cuda_dll_paths

    setup_cuda_dll_paths()  # before ctranslate2 is imported
    from ctranslate2.converters import TransformersConverter

    target = local_model_dir(spec)
    partial = target.with_name(target.name + ".partial")
    shutil.rmtree(partial, ignore_errors=True)
    log.info(
        "Converting %s (%s, revision %s) to CTranslate2...", spec.key, spec.repo_id, spec.revision
    )
    try:
        converter = TransformersConverter(
            spec.repo_id,
            copy_files=CONVERT_COPY_FILES,
            load_as_float16=True,  # halves the memory needed while converting
            revision=spec.revision,
            low_cpu_mem_usage=True,
        )
        converter.convert(str(partial), quantization="float16", force=True)
    except Exception as error:
        shutil.rmtree(partial, ignore_errors=True)
        raise EnvironmentProblem(
            "download_failed",
            f"Could not download and convert {spec.key} ({spec.repo_id}): {error}",
            hint="Check the internet connection and free disk space (about 7 GB during "
            "the conversion), then try again.",
        ) from error
    shutil.rmtree(target, ignore_errors=True)
    partial.rename(target)
    # The original weights were only needed for the conversion.
    freed = remove_cached_revision(spec.repo_id, spec.revision)
    log.info("Converted %s; removed %.1f GB of downloaded originals", spec.key, freed / _GIB)
    return model_status(spec)


def _patterns(spec: ModelSpec) -> list[str] | None:
    return WHISPER_FILES if spec.kind == "whisper" else None


def _size_bytes(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def _size_gb(folder: Path) -> float:
    return round(_size_bytes(folder) / _GIB, 2)


def _gated_hint(spec: ModelSpec) -> str:
    return (
        f"Accept the conditions at https://huggingface.co/{spec.repo_id}, create a read token at "
        "https://huggingface.co/settings/tokens, run `uvx --from huggingface-hub hf auth login` (or set HF_TOKEN), then retry."
    )

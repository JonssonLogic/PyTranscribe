"""Environment checks behind ``pytranscribe doctor``.

Each check reports ``ok``, ``warn`` (works, but slower or a feature is unavailable) or
``fail`` (transcription cannot work), with a hint on how to fix it. Only ffmpeg/ffprobe can
fail: without a GPU the tool still runs on the CPU. Missing models are a warning with the command
that downloads them (transcription itself never downloads; see :mod:`pytranscribe.offline`).
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pytranscribe import __version__, config, gpu, skill
from pytranscribe.errors import EnvironmentProblem
from pytranscribe.model_catalog import CATALOG, DEFAULT_DOWNLOADS
from pytranscribe.model_store import hf_token, model_status
from pytranscribe.paths import app_home

OK, WARN, FAIL = "ok", "warn", "fail"


@dataclass
class Check:
    """One line of the doctor report."""

    name: str
    status: str
    detail: str
    hint: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "status": self.status, "detail": self.detail, "hint": self.hint}


def run_checks(*, deep: bool = False) -> list[Check]:
    """Run all checks; ``deep`` also runs a short transcription on the GPU."""
    checks = [
        Check(
            "pytranscribe",
            OK,
            f"version {__version__}, Python {platform.python_version()} ({sys.executable})",
        ),
        _tool("ffmpeg"),
        _tool("ffprobe"),
    ]
    checks += _gpu()
    checks += [_models(), _offline(), _disk(), _speakers(), _skill()]
    if deep:
        checks.append(_gpu_inference())
    return checks


def _tool(name: str) -> Check:
    path = shutil.which(name)
    if path is None:
        return Check(
            name,
            FAIL,
            f"{name} not found on PATH",
            "Install ffmpeg: `winget install Gyan.FFmpeg`, then open a new terminal.",
        )
    try:
        first_line = subprocess.run(
            [path, "-version"], capture_output=True, text=True, timeout=20, check=False
        ).stdout.splitlines()[0]
    except (OSError, IndexError, subprocess.TimeoutExpired):
        first_line = "version unknown"
    return Check(name, OK, f"{first_line} ({path})")


def _gpu() -> list[Check]:
    status = gpu.query_gpu()
    if not status.available:
        return [
            Check(
                "gpu",
                WARN,
                f"No usable NVIDIA GPU ({status.error or 'none found'}); transcription runs on the CPU, which is much slower.",
                "Check the NVIDIA driver if this machine has an NVIDIA GPU.",
            )
        ]
    checks = [
        Check(
            "gpu",
            OK,
            f"{status.name}: {status.total_gb} GB total, {status.free_gb} GB free (driver {status.driver})",
        )
    ]
    cuda = gpu.check_cuda_libraries()
    if cuda.ok:
        checks.append(
            Check(
                "cuda_libraries",
                OK,
                f"{cuda.detail}; compute types: {', '.join(cuda.compute_types)}",
            )
        )
    else:
        checks.append(
            Check(
                "cuda_libraries",
                WARN,
                f"{cuda.detail}. The GPU cannot be used; transcription falls back to the CPU.",
                "Reinstall PyTranscribe so the nvidia-cublas-cu12 and nvidia-cudnn-cu12 packages are present.",
            )
        )
    large = CATALOG["kb-large"]
    if status.free_gb is not None and status.free_gb < large.vram_gb:
        checks.append(
            Check(
                "gpu_memory",
                WARN,
                f"{status.free_gb} GB free GPU memory; KB-Whisper large needs about {large.vram_gb} GB, "
                "so Swedish uses KB-Whisper medium for now.",
                "Close GPU-heavy programs (browsers, games, video tools) to free GPU memory.",
            )
        )
    return checks


def _models() -> Check:
    statuses = [model_status(CATALOG[key]) for key in DEFAULT_DOWNLOADS]
    missing = [s.spec.key for s in statuses if not s.downloaded]
    present = ", ".join(f"{s.spec.key} ({s.size_gb} GB)" for s in statuses if s.downloaded)
    if missing:
        return Check(
            "models",
            WARN,
            f"Not downloaded yet: {', '.join(missing)}"
            + (f"; downloaded: {present}" if present else ""),
            "Run `pytranscribe models download` once while online; transcription never downloads.",
        )
    return Check("models", OK, f"Downloaded: {present}")


def _disk() -> Check:
    folders = {"app data": app_home()}
    try:
        from huggingface_hub import constants

        folders["model cache"] = Path(constants.HF_HUB_CACHE)
    except Exception:
        pass
    parts, low = [], []
    for label, folder in folders.items():
        probe = folder if folder.exists() else folder.anchor or Path.home()
        free_gb = shutil.disk_usage(probe).free / 1024**3
        parts.append(f"{label} {folder}: {free_gb:.1f} GB free")
        if free_gb < config.DISK_WARN_GB:
            low.append(label)
    if low:
        return Check(
            "disk",
            WARN,
            "; ".join(parts),
            "Free up disk space; models need about 6 GB and work files ~230 MB per hour of audio.",
        )
    return Check("disk", OK, "; ".join(parts))


def _speakers() -> Check:
    from pytranscribe.speakers import INSTALL_HINT, speakers_installed

    installed, error = speakers_installed()
    if not installed:
        return Check(
            "speakers",
            WARN,
            f"Speaker labels unavailable: optional packages not installed ({error}).",
            INSTALL_HINT,
        )
    status = model_status(CATALOG["speakers"])
    if status.downloaded:
        return Check("speakers", OK, "Speaker labels ready (model downloaded, works offline).")
    from pytranscribe.speakers.pyannote_backend import SETUP_HINT

    token = "a Hugging Face login was found" if hf_token() else "no Hugging Face login yet"
    return Check(
        "speakers",
        WARN,
        f"Speaker labels: packages installed, model not downloaded ({token}).",
        SETUP_HINT,
    )


def _offline() -> Check:
    """Report the offline guarantee (set up by the CLI before any command runs)."""
    from pytranscribe import offline

    if offline.network_disabled() and offline.telemetry_disabled():
        return Check(
            "offline",
            OK,
            "Transcription is offline: models are read from the local cache only and telemetry "
            "(pyannote, Hugging Face) is off. Only `pytranscribe models download` uses the network.",
        )
    return Check(
        "offline",
        WARN,
        "Offline settings are not active in this process.",
        "Run PyTranscribe through the `pytranscribe` command, which applies them.",
    )


def _skill() -> Check:
    entries = skill.installed_status()
    installed = [e for e in entries if e["installed"]]
    if not installed:
        return Check(
            "skill", WARN, "The agent skill is not installed.", "Run `pytranscribe install-skill`."
        )
    outdated = [e["agent"] for e in installed if not e["current"]]
    detail = ", ".join(f"{e['agent']} ({e['version']})" for e in installed)
    if outdated:
        return Check(
            "skill",
            WARN,
            f"Installed for: {detail}; out of date for: {', '.join(outdated)}",
            "Run `pytranscribe install-skill`.",
        )
    return Check("skill", OK, f"Installed for: {detail}")


def _gpu_inference() -> Check:
    """Load a downloaded model on the GPU and run language detection on one second of noise."""
    import numpy as np

    from pytranscribe.engine.faster_whisper_engine import FasterWhisperEngine
    from pytranscribe.model_catalog import ModelChoice

    candidates = [
        key for key in ("turbo", "kb-medium", "kb-large") if model_status(CATALOG[key]).downloaded
    ]
    if not candidates:
        return Check(
            "gpu_inference",
            WARN,
            "Skipped: no model downloaded yet.",
            "Run `pytranscribe models download`.",
        )
    if not gpu.query_gpu().available:
        return Check("gpu_inference", WARN, "Skipped: no GPU.")
    choice = ModelChoice(CATALOG[candidates[0]], "cuda", "int8_float16", 1, 1, "doctor --deep")
    started = time.monotonic()
    try:
        engine = FasterWhisperEngine(choice)
        try:
            engine.language_probabilities(
                np.random.default_rng(0).normal(0, 0.01, 16000).astype(np.float32)
            )
        finally:
            engine.close()
    except (EnvironmentProblem, RuntimeError, OSError) as error:
        return Check(
            "gpu_inference",
            WARN,
            f"GPU inference with {choice.spec.key} failed: {error}",
            "Transcription falls back to the CPU; see the cuda_libraries check.",
        )
    return Check(
        "gpu_inference",
        OK,
        f"Ran {choice.spec.key} on the GPU in {time.monotonic() - started:.1f} s (load + detect).",
    )

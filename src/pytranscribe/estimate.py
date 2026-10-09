"""Processing-time estimates, learned from past runs.

After each transcription the speed is appended to ``<app home>/history.jsonl``. Estimates
use the median real-time factor (processing seconds per audio second) of the last runs of
the same model family on the same device, falling back to the defaults below, which were
measured on the target machine (docs/benchmarks.md).
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from typing import Any

from pytranscribe.paths import history_path

#: Processing seconds per second of audio, by (model family, device).
DEFAULT_REALTIME_FACTOR: dict[tuple[str, str], float] = {
    ("kb-large", "cuda"): 0.17,
    ("kb-medium", "cuda"): 0.13,
    ("turbo", "cuda"): 0.05,
    ("kb-large", "cpu"): 1.5,
    ("kb-medium", "cpu"): 0.6,
    ("turbo", "cpu"): 0.4,
}
_FALLBACK_FACTOR = 0.5
_RECENT_RUNS = 10


def family(model_key: str) -> str:
    """Model family: style variants share speed (``kb-large-strict`` -> ``kb-large``)."""
    return model_key.removesuffix("-strict")


def record_run(
    model_key: str, device: str, audio_s: float, processing_s: float, path: Path | None = None
) -> None:
    """Remember how fast a transcription ran (failures to write are ignored)."""
    if audio_s <= 0 or processing_s <= 0:
        return
    entry = {
        "time": int(time.time()),
        "model": family(model_key),
        "device": device,
        "audio_s": round(audio_s, 1),
        "processing_s": round(processing_s, 1),
    }
    try:
        with open(path or history_path(), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry) + "\n")
    except OSError:
        pass


def realtime_factor(model_key: str, device: str, path: Path | None = None) -> float:
    """Median processing/audio ratio of recent runs, or the default for this model."""
    key = (family(model_key), device)
    recent = [
        entry["processing_s"] / entry["audio_s"]
        for entry in _read_history(path or history_path())
        if (entry.get("model"), entry.get("device")) == key and entry.get("audio_s")
    ][-_RECENT_RUNS:]
    if recent:
        return float(statistics.median(recent))
    return DEFAULT_REALTIME_FACTOR.get(key, _FALLBACK_FACTOR)


def estimate_seconds(
    duration_s: float, model_key: str, device: str, path: Path | None = None
) -> float:
    """Expected processing time for a recording, including a little fixed overhead."""
    overhead = 20.0  # decoding, loading the model, writing
    return round(duration_s * realtime_factor(model_key, device, path) + overhead, 1)


def _read_history(path: Path) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    try:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                try:
                    entries.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    return entries

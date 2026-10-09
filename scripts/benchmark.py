"""Benchmark model settings on this machine (SPEC.md section 8).

Transcribes the first minutes of a recording with several model/setting combinations and
reports speed, peak GPU memory and how much each output differs from a reference
configuration. The results decide the defaults in ``model_catalog.py`` (GPU memory needs,
batch sizes) and ``estimate.py`` (speed); record them in ``docs/benchmarks.md``.

Usage::

    uv run python scripts/benchmark.py tests/data/cache/sv_baron_olson_07.mp3 --language sv
    uv run python scripts/benchmark.py tests/data/cache/en_gift_of_the_magi.mp3 --language en

Runs that do not fit in GPU memory are reported as "out of memory" and skipped.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from pytranscribe import config, media
from pytranscribe.engine import DecodeOptions, GpuOutOfMemory
from pytranscribe.engine.faster_whisper_engine import FasterWhisperEngine
from pytranscribe.gpu import query_gpu
from pytranscribe.model_catalog import CATALOG, ModelChoice

# (model, device, compute type, beam size, batch size); the first one is the reference.
CONFIGS = {
    "sv": [
        ("kb-large", "cuda", "int8_float16", 5, 1),
        ("kb-large", "cuda", "int8_float16", 1, 1),
        ("kb-large", "cuda", "int8_float16", 5, 4),
        ("kb-medium", "cuda", "int8_float16", 5, 1),
        ("kb-medium", "cuda", "int8_float16", 1, 1),
        ("kb-medium", "cuda", "int8_float16", 5, 4),
        ("kb-medium", "cuda", "int8_float16", 5, 8),
        ("kb-medium", "cpu", "int8", 5, 1),
    ],
    "en": [
        ("turbo", "cuda", "int8_float16", 5, 1),
        ("turbo", "cuda", "int8_float16", 5, 8),
        ("turbo", "cpu", "int8", 5, 1),
    ],
}


@dataclass
class Result:
    model: str
    device: str
    compute_type: str
    beam_size: int
    batch_size: int
    load_s: float | None = None
    transcribe_s: float | None = None
    realtime_factor: float | None = None
    peak_vram_gb: float | None = None
    words: int | None = None
    wer_vs_reference: float | None = None
    error: str | None = None


class VramMonitor:
    """Samples GPU memory use in a thread and remembers the peak above a baseline."""

    def __init__(self) -> None:
        self.baseline = self._used()
        self.peak = self.baseline
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def _used() -> float:
        status = query_gpu()
        if status.total_gb is None or status.free_gb is None:
            return 0.0
        return status.total_gb - status.free_gb

    def _run(self) -> None:
        while not self._stop.wait(0.2):
            self.peak = max(self.peak, self._used())

    def __enter__(self) -> VramMonitor:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()


def words_of(text: str) -> list[str]:
    return re.sub(r"[^\w\s'-]", " ", text.lower()).split()


def word_error_rate(reference: list[str], hypothesis: list[str]) -> float:
    """Levenshtein distance over words, divided by the reference length."""
    previous = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        current = [i] + [0] * len(hypothesis)
        for j, hyp in enumerate(hypothesis, 1):
            current[j] = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (ref != hyp))
        previous = current
    return previous[-1] / max(1, len(reference))


def run_one(
    audio: np.ndarray, language: str, spec: tuple[str, str, str, int, int]
) -> tuple[Result, str]:
    key, device, compute_type, beam, batch = spec
    result = Result(key, device, compute_type, beam, batch)
    choice = ModelChoice(CATALOG[key], device, compute_type, beam, batch, "benchmark")
    text = ""
    try:
        with VramMonitor() as monitor:
            started = time.monotonic()
            engine = FasterWhisperEngine(choice)
            result.load_s = round(time.monotonic() - started, 1)
            try:
                started = time.monotonic()
                options = DecodeOptions(language=language, beam_size=beam, batch_size=batch)
                segments = engine.transcribe(audio, options)
                result.transcribe_s = round(time.monotonic() - started, 1)
            finally:
                engine.close()
        result.peak_vram_gb = (
            round(monitor.peak - monitor.baseline, 2) if device == "cuda" else None
        )
        text = " ".join(segment.text for segment in segments)
        result.words = len(words_of(text))
        result.realtime_factor = round(result.transcribe_s / (len(audio) / config.SAMPLE_RATE), 3)
    except GpuOutOfMemory:
        result.error = "out of memory"
    except Exception as error:  # report and continue with the next configuration
        result.error = f"{type(error).__name__}: {error}"
    return result, text


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("--language", choices=("sv", "en"), required=True)
    parser.add_argument(
        "--minutes", type=float, default=10.0, help="Audio to use from the start (default: 10)."
    )
    parser.add_argument("--skip-cpu", action="store_true", help="Leave out CPU configurations.")
    parser.add_argument(
        "--only", metavar="MODEL", help="Run only configurations of this model, e.g. kb-medium."
    )
    args = parser.parse_args()

    info = media.probe(args.recording)
    work = Path(__file__).parent / "out"
    work.mkdir(exist_ok=True)
    decoded = work / "benchmark-audio.flac"
    media.extract_audio(args.recording, media.choose_audio_stream(info), decoded, info.duration_s)
    audio = media.load_audio(decoded)[: int(args.minutes * 60 * config.SAMPLE_RATE)]
    seconds = len(audio) / config.SAMPLE_RATE
    gpu = query_gpu()
    print(
        f"{args.recording.name}: {seconds / 60:.1f} min of audio; GPU: {gpu.name}, {gpu.free_gb} GB free",
        file=sys.stderr,
    )

    results: list[Result] = []
    reference: list[str] | None = None
    for spec in CONFIGS[args.language]:
        if (args.skip_cpu and spec[1] == "cpu") or (args.only and spec[0] != args.only):
            continue
        print(f"running {spec} ...", file=sys.stderr, flush=True)
        result, text = run_one(audio, args.language, spec)
        if result.error is None:
            if reference is None:
                reference = words_of(text)
                result.wer_vs_reference = 0.0
            else:
                result.wer_vs_reference = round(word_error_rate(reference, words_of(text)), 4)
        results.append(result)
        print(f"  -> {asdict(result)}", file=sys.stderr, flush=True)

    header = "| model | device | beam | batch | load s | RTF | peak GPU GB | WER vs ref | note |"
    print(header)
    print("|---|---|---|---|---|---|---|---|---|")
    for r in results:
        print(
            f"| {r.model} | {r.device} {r.compute_type} | {r.beam_size} | {r.batch_size} | {r.load_s} | "
            f"{r.realtime_factor} | {r.peak_vram_gb} | {r.wer_vs_reference} | {r.error or ''} |"
        )
    out = work / f"benchmark-{args.language}-{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(
        json.dumps(
            {
                "recording": str(args.recording),
                "seconds": seconds,
                "gpu": asdict(gpu),
                "results": [asdict(r) for r in results],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved {out}", file=sys.stderr)
    decoded.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Transcribing one recording, step by step (SPEC.md section 3.3).

:meth:`Pipeline.process` runs these steps for one recording:

1. Probe the file with ffprobe and pick the audio stream.
2. Skip it if an up-to-date transcript exists; refuse to overwrite an edited one.
3. Extract the audio track as lossless 16 kHz mono FLAC (kept in the work folder for
   resuming; a video's picture is never decoded).
4. Find speech (voice activity detection).
5. Decide the language from windows spread over the recording, unless ``--language``
   was given.
6. Choose the model from language, options and free GPU memory.
7. Transcribe in work units of about ten minutes, checkpointing each one. If the GPU runs
   out of memory or fails, continue with a smaller model or on the CPU.
8. Add speaker labels (``--speakers`` only).
9. Remove invented boilerplate, flag doubtful passages, build paragraphs.
10. Write the transcript (JSON, then Markdown) and delete the work folder.

The heavy parts (models, VAD, ffmpeg, speaker labelling) come in through
:class:`PipelineServices`, so tests can replace each of them with a fake.
"""

from __future__ import annotations

import logging
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from pytranscribe import __version__, config, estimate, gpu, media, quality
from pytranscribe.engine import DecodeOptions, Engine, EngineManager, GpuFailure, GpuOutOfMemory
from pytranscribe.errors import EnvironmentProblem, InputProblem, PyTranscribeError, UsageError
from pytranscribe.fingerprint import inspect_existing, request_fingerprint, source_fingerprint
from pytranscribe.glossary import Glossary, fit_hotwords, load_glossary
from pytranscribe.language import detect_language
from pytranscribe.model_catalog import (
    CATALOG,
    DeviceInfo,
    ModelChoice,
    choose_model,
    cpu_fallback,
    fallback_after_oom,
)
from pytranscribe.paragraphs import build_paragraphs
from pytranscribe.paths import InputFile, OutputPaths, output_paths, work_root
from pytranscribe.progress import ProgressReporter
from pytranscribe.request import TranscribeRequest
from pytranscribe.speakers import Diarizer, Turn, assign_speakers, create_diarizer
from pytranscribe.transcript import (
    GlossaryInfo,
    LanguageDecision,
    ModelInfo,
    Segment,
    SourceInfo,
    SpeakerInfo,
    Transcript,
    TranscriptStats,
)
from pytranscribe.units import WorkUnit, plan_work_units
from pytranscribe.util.atomic import read_json
from pytranscribe.util.timefmt import now_iso
from pytranscribe.vad import SpeechRegion, detect_speech, speech_seconds
from pytranscribe.workdir import WorkDir
from pytranscribe.writers import write_transcript

log = logging.getLogger(__name__)
T = TypeVar("T")


@dataclass
class FileResult:
    """Outcome for one recording, as listed in receipts and status files."""

    source: Path
    status: str  # "done" | "skipped" | "failed"
    markdown: Path | None = None
    json: Path | None = None
    language: str | None = None
    duration_s: float | None = None
    flags: int = 0
    model: str | None = None
    processing_s: float | None = None
    error: dict[str, Any] | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "status": self.status,
            "markdown": str(self.markdown) if self.markdown else None,
            "json": str(self.json) if self.json else None,
            "language": self.language,
            "duration_s": round(self.duration_s, 1) if self.duration_s is not None else None,
            "flags": self.flags,
            "model": self.model,
            "processing_s": round(self.processing_s, 1) if self.processing_s is not None else None,
            "error": self.error,
            "warnings": list(self.warnings),
        }

    @classmethod
    def failed(cls, source: Path, error: PyTranscribeError) -> FileResult:
        return cls(source=source, status="failed", error=error.to_dict())


@dataclass
class PipelineServices:
    """The replaceable parts of the pipeline: real implementations by default."""

    engines: EngineManager = field(default_factory=EngineManager)
    probe: Callable[[Path], media.MediaInfo] = media.probe
    extract_audio: Callable[..., None] = media.extract_audio
    find_speech: Callable[[np.ndarray], list[SpeechRegion]] = detect_speech
    device_info: Callable[[], DeviceInfo] = gpu.device_info
    diarizer_factory: Callable[[], Diarizer] = create_diarizer
    work_root: Callable[[], Path] = work_root
    record_speed: Callable[[str, str, float, float], None] = estimate.record_run


class Pipeline:
    """Processes recordings one at a time; reuse one instance for a whole job."""

    def __init__(
        self, services: PipelineServices | None = None, reporter: ProgressReporter | None = None
    ) -> None:
        self.services = services or PipelineServices()
        self.reporter = reporter or ProgressReporter()

    def process(self, item: InputFile, request: TranscribeRequest) -> FileResult:
        """Transcribe one recording.

        Problems with this recording (unreadable file, edited transcript, ...) are returned
        as a ``failed`` result. Problems with the machine (:class:`EnvironmentProblem`) are
        raised, because every other recording would fail the same way.
        """
        out_dir = Path(request.out_dir) if request.out_dir else None
        run = _RecordingRun(
            self.services, self.reporter, item, request, output_paths(item, out_dir)
        )
        try:
            return run.execute()
        except (InputProblem, UsageError) as error:
            log.warning("%s: %s", item.path.name, error.message)
            return FileResult.failed(item.path, error)


class _RecordingRun:
    """State and steps for one recording (a new instance per recording)."""

    def __init__(
        self,
        services: PipelineServices,
        reporter: ProgressReporter,
        item: InputFile,
        request: TranscribeRequest,
        outputs: OutputPaths,
    ) -> None:
        self.services = services
        self.reporter = reporter
        self.item = item
        self.request = request
        self.outputs = outputs
        self.started = time.monotonic()
        self.warnings: list[str] = []
        self.fallbacks: list[str] = []
        self.resumed = False

    # --- The steps --------------------------------------------------------------------------

    def execute(self) -> FileResult:
        self.reporter.stage("reading file")
        info = self.services.probe(self.item.path)
        stream = media.choose_audio_stream(info)
        glossary = load_glossary(
            self.item.path.parent, self.request.glossary_file, self.request.terms
        )
        source_fp = source_fingerprint(self.item.path)
        request_fp = request_fingerprint(self.request, glossary.terms)

        skipped = self._skip_if_up_to_date(source_fp, request_fp)
        if skipped is not None:
            return skipped

        work = WorkDir(self.services.work_root(), source_fp, request_fp)
        audio = self._audio(work, info, stream)
        duration = len(audio) / config.SAMPLE_RATE
        self.reporter.set_duration(duration)
        speech = self._speech(work, audio)
        language = self._language(work, audio, speech, duration)

        segments: list[Segment] = []
        model: ModelInfo | None = None
        units_used: list[dict[str, Any]] = []
        glossary_info = GlossaryInfo(terms=list(glossary.terms), sources=list(glossary.sources))
        plan: list[WorkUnit] = []
        if speech and language.language:
            plan = self._plan(work, speech, duration)
            segments, model, units_used, glossary_info = self._transcribe(
                work, audio, plan, language.language, glossary
            )
        else:
            self.warnings.append("No speech was found in the recording.")

        labels: list[str] = []
        if self.request.speakers and segments:
            segments, labels = self._label_speakers(work, audio, segments)

        segments, removed = quality.remove_boilerplate(segments)
        for number, segment in enumerate(segments):
            segment.id = number
        quality.flag_segments(segments)
        paragraphs = build_paragraphs(segments)

        elapsed = time.monotonic() - self.started
        transcript = Transcript(
            title=self.item.path.stem,
            created=now_iso(),
            tool_version=__version__,
            source=SourceInfo(
                path=str(self.item.path),
                name=self.item.path.name,
                size=info.size,
                mtime=_iso_mtime(self.item.path),
                fingerprint=source_fp,
                duration_s=round(duration, 3),
                audio_stream=stream.index,
                codec=stream.codec,
                has_video=info.has_video,
            ),
            request=self.request.to_dict(),
            request_fingerprint=request_fp,
            language=language,
            style=self.request.style if language.language == "sv" else None,
            model=model,
            glossary=glossary_info,
            speakers=SpeakerInfo(
                enabled=self.request.speakers,
                num_speakers=self.request.num_speakers,
                min_speakers=self.request.min_speakers,
                max_speakers=self.request.max_speakers,
                labels=labels,
            ),
            words=self.request.words,
            stats=TranscriptStats(
                speech_s=round(speech_seconds(speech), 1),
                processing_s=round(elapsed, 1),
                realtime_factor=round(elapsed / duration, 3) if duration > 0 else None,
                units=len(plan),
                models_used=units_used,
                fallbacks=list(self.fallbacks),
            ),
            quality=quality.build_report(segments, removed),
            segments=segments,
            paragraphs=paragraphs,
            warnings=list(self.warnings),
        )

        self.reporter.stage("writing")
        write_transcript(transcript, self.outputs)
        work.remove()
        if model is not None and not self.resumed:
            self.services.record_speed(model.key, model.device, duration, elapsed)
        return FileResult(
            source=self.item.path,
            status="done",
            markdown=self.outputs.markdown,
            json=self.outputs.json,
            language=language.language,
            duration_s=duration,
            flags=transcript.flagged_paragraphs,
            model=model.key if model else None,
            processing_s=elapsed,
            warnings=list(self.warnings),
        )

    def _skip_if_up_to_date(self, source_fp: str, request_fp: str) -> FileResult | None:
        existing = inspect_existing(self.outputs, source_fp, request_fp)
        if existing.up_to_date and not self.request.force:
            return self._skipped_result()
        if existing.edited and not self.request.force:
            raise InputProblem(
                "transcript_edited",
                f"{self.outputs.markdown.name} was changed after it was written, so it is not overwritten.",
                hint="Re-run with --force to replace it, or move the edited file away first.",
            )
        return None

    def _skipped_result(self) -> FileResult:
        data: dict[str, Any] = {}
        try:
            loaded = read_json(self.outputs.json)
            data = loaded if isinstance(loaded, dict) else {}
        except (OSError, ValueError):
            pass
        settings = data.get("settings") or {}
        model = settings.get("model") or {}
        flagged = sum(1 for p in data.get("paragraphs") or [] if p.get("flags"))
        return FileResult(
            source=self.item.path,
            status="skipped",
            markdown=self.outputs.markdown,
            json=self.outputs.json,
            language=(settings.get("language") or {}).get("language"),
            duration_s=(data.get("source") or {}).get("duration_s"),
            flags=flagged,
            model=model.get("key"),
            warnings=["An up-to-date transcript already exists (use --force to redo it)."],
        )

    def _audio(self, work: WorkDir, info: media.MediaInfo, stream: media.AudioStream) -> np.ndarray:
        if not work.audio_path.exists():
            self.reporter.stage("extracting audio")
            self.services.extract_audio(self.item.path, stream, work.audio_path, info.duration_s)
        else:
            self.resumed = True
        return media.load_audio(work.audio_path)

    def _speech(self, work: WorkDir, audio: np.ndarray) -> list[SpeechRegion]:
        cached = work.load_json("speech")
        if isinstance(cached, list):
            return [SpeechRegion.from_dict(region) for region in cached]
        self.reporter.stage("finding speech")
        regions = self.services.find_speech(audio)
        work.save_json("speech", [region.to_dict() for region in regions])
        return regions

    def _language(
        self, work: WorkDir, audio: np.ndarray, speech: list[SpeechRegion], duration: float
    ) -> LanguageDecision:
        if self.request.language != "auto":
            return LanguageDecision(language=self.request.language, source="user")
        if not speech:
            return LanguageDecision(language=None, source="none")
        cached = work.load_json("language")
        if isinstance(cached, dict):
            return LanguageDecision.from_dict(cached)

        self.reporter.stage("detecting language")
        # Language detection uses the multilingual Whisper turbo, placed like an English job.
        choice = choose_model("en", "standard", "auto", self.request.device, self._free_device())
        decision, _ = self._with_fallback(
            choice,
            lambda engine: detect_language(audio, speech, duration, engine.language_probabilities),
        )
        work.save_json("language", decision.to_dict())
        if decision.uncertain:
            self.warnings.append(
                f"Language detection was uncertain ({decision.language}, probability "
                f"{decision.probability}); re-run with --language sv or --language en if it is wrong."
            )
        return decision

    def _plan(self, work: WorkDir, speech: list[SpeechRegion], duration: float) -> list[WorkUnit]:
        cached = work.load_json("plan")
        if isinstance(cached, list):
            return [WorkUnit.from_dict(unit) for unit in cached]
        plan = plan_work_units(
            speech, duration, config.WORK_UNIT_TARGET_SECONDS, config.WORK_UNIT_MAX_SECONDS
        )
        work.save_json("plan", [unit.to_dict() for unit in plan])
        return plan

    def _transcribe(
        self,
        work: WorkDir,
        audio: np.ndarray,
        plan: list[WorkUnit],
        language: str,
        glossary: Glossary,
    ) -> tuple[list[Segment], ModelInfo, list[dict[str, Any]], GlossaryInfo]:
        choice = choose_model(
            language,
            self.request.style,
            self.request.quality,
            self.request.device,
            self._free_device(),
        )
        log.info(
            "%s: %s on %s (%s)", self.item.path.name, choice.spec.key, choice.device, choice.reason
        )
        checkpoint = work.checkpoint()
        finished = checkpoint.load()
        if finished:
            self.resumed = True
            log.info("Resuming: %d of %d work units already done", len(finished), len(plan))
        hotwords = self._hotword_state(work)

        self.reporter.stage("transcribing")
        segments: list[Segment] = []
        units_used: list[dict[str, Any]] = []
        records = dict(finished)
        for unit in plan:
            record = records.get(unit.index)
            if record is None:
                record, choice = self._transcribe_unit(
                    audio, unit, language, glossary, hotwords, choice
                )
                checkpoint.append(record)
                records[unit.index] = record
                if "used" in hotwords:
                    work.save_json("hotwords", hotwords)  # resumed runs report the same terms
                self.reporter.advance(unit.end)
            else:
                self.reporter.skip(unit.end)  # done in an earlier run: not part of the speed
            for data in record["segments"]:
                segment = Segment.from_dict(data)
                segment.unit = unit.index
                segments.append(segment)
            units_used.append(
                {key: record[key] for key in ("unit", "model", "device", "processing_s")}
            )

        glossary_info = GlossaryInfo(
            terms=list(hotwords["used"]) if "used" in hotwords else list(glossary.terms),
            sources=list(glossary.sources),
            dropped=list(hotwords.get("dropped") or []),
        )
        if glossary_info.dropped:
            self.warnings.append(
                f"{len(glossary_info.dropped)} glossary term(s) did not fit in the model's prompt "
                f"and were ignored: {', '.join(glossary_info.dropped[:10])}"
            )
        return segments, _primary_model(units_used, records), units_used, glossary_info

    def _transcribe_unit(
        self,
        audio: np.ndarray,
        unit: WorkUnit,
        language: str,
        glossary: Glossary,
        hotwords: dict[str, Any],
        choice: ModelChoice,
    ) -> tuple[dict[str, Any], ModelChoice]:
        chunk = audio[int(unit.start * config.SAMPLE_RATE) : int(unit.end * config.SAMPLE_RATE)]
        started = time.monotonic()

        def run(engine: Engine) -> list[Segment]:
            if "used" not in hotwords and glossary.terms:
                text, used, dropped = fit_hotwords(glossary.terms, engine.count_tokens)
                hotwords.update({"text": text, "used": used, "dropped": dropped})
            options = DecodeOptions(
                language=language,
                beam_size=engine.choice.beam_size,
                batch_size=engine.choice.batch_size,
                word_timestamps=self.request.words or self.request.speakers,
                hotwords=hotwords.get("text"),
            )
            return engine.transcribe(
                chunk,
                options,
                offset=unit.start,
                on_progress=lambda s: self.reporter.advance(unit.start + s),
            )

        unit_segments, choice = self._with_fallback(choice, run)
        record = {
            "unit": unit.index,
            "start": unit.start,
            "end": unit.end,
            "model": choice.spec.key,
            "device": choice.device,
            "compute_type": choice.compute_type,
            "beam_size": choice.beam_size,
            "batch_size": choice.batch_size,
            "processing_s": round(time.monotonic() - started, 2),
            "segments": [segment.to_dict() for segment in unit_segments],
        }
        return record, choice

    def _hotword_state(self, work: WorkDir) -> dict[str, Any]:
        cached = work.load_json("hotwords")
        return cached if isinstance(cached, dict) else {}

    def _label_speakers(
        self, work: WorkDir, audio: np.ndarray, segments: list[Segment]
    ) -> tuple[list[Segment], list[str]]:
        cached = work.load_json("speakers")
        if isinstance(cached, list):
            turns = [Turn.from_dict(turn) for turn in cached]
        else:
            self.services.engines.close()  # leave memory to the diarization model
            self.reporter.stage("labelling speakers")
            diarizer = self.services.diarizer_factory()
            turns = diarizer.diarize(
                audio,
                num_speakers=self.request.num_speakers,
                min_speakers=self.request.min_speakers,
                max_speakers=self.request.max_speakers,
            )
            work.save_json("speakers", [turn.to_dict() for turn in turns])
        if not turns:
            self.warnings.append("Speaker labelling found no speakers.")
            return segments, []
        return assign_speakers(segments, turns)

    # --- GPU ------------------------------------------------------------------------------

    def _free_device(self) -> DeviceInfo:
        """GPU state with no model of ours loaded.

        A loaded model holds GPU memory, so measuring free memory while one is loaded (for
        example the language-detection model) would make the next choice too pessimistic.
        Unloading costs a few seconds of reloading when the same model is chosen again.
        """
        self.services.engines.close()
        return self.services.device_info()

    def _with_fallback(
        self, choice: ModelChoice, action: Callable[[Engine], T]
    ) -> tuple[T, ModelChoice]:
        """Run ``action`` with an engine for ``choice``, degrading on GPU trouble.

        Out of memory: large -> medium -> CPU. Other GPU failures: straight to the CPU
        (unless ``--device cuda`` was given, which makes them an error).
        """
        while True:
            try:
                return action(self.services.engines.get(choice)), choice
            except (GpuOutOfMemory, GpuFailure) as error:
                self.services.engines.close()
                fallback = self._fallback_for(choice, error)
                if fallback is None:
                    raise EnvironmentProblem(
                        "gpu_failed",
                        f"The GPU could not run {choice.spec.key}: {error}",
                        hint="Run `pytranscribe doctor`; use --device cpu to avoid the GPU.",
                    ) from error
                log.warning("%s: %s", self.item.path.name, fallback.reason)
                self.fallbacks.append(
                    f"{choice.spec.key}/{choice.device} -> {fallback.spec.key}/{fallback.device}: {fallback.reason}"
                )
                choice = fallback

    def _fallback_for(self, choice: ModelChoice, error: Exception) -> ModelChoice | None:
        if isinstance(error, GpuOutOfMemory):
            return fallback_after_oom(choice)
        if self.request.device == "cuda" or choice.device != "cuda":
            return None
        return cpu_fallback(choice, self.request.quality)


def _primary_model(
    units_used: list[dict[str, Any]], records: dict[int, dict[str, Any]]
) -> ModelInfo:
    """The model that transcribed most of the recording (by unit count)."""
    counts = Counter((unit["model"], unit["device"]) for unit in units_used)
    (key, device), _ = counts.most_common(1)[0]
    spec = CATALOG[key]
    # Settings of a unit that used it (from this run or from the checkpoint).
    sample = next(
        (
            record
            for record in records.values()
            if record["model"] == key and record["device"] == device
        ),
        None,
    )
    compute_type = (
        sample["compute_type"] if sample else ("int8_float16" if device == "cuda" else "int8")
    )
    return ModelInfo(
        key=key,
        repo_id=spec.repo_id,
        revision=spec.revision,
        device=device,
        compute_type=compute_type,
        beam_size=int(sample["beam_size"]) if sample else 5,
        batch_size=int(sample["batch_size"]) if sample else 1,
    )


def _iso_mtime(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime).astimezone().isoformat(timespec="seconds")

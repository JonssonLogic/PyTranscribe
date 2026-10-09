"""The transcript data model.

The pipeline fills these dataclasses and the writers in :mod:`pytranscribe.writers` render
them. The model knows nothing about files or output formats. Only the pieces that are also
stored in checkpoints and work files (words, segments, language decisions) have
``to_dict``/``from_dict``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


def _round(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


@dataclass
class Word:
    """One word with timing from Whisper's alignment, and optionally its speaker."""

    start: float
    end: float
    text: str
    probability: float
    speaker: str | None = None

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "start": _round(self.start),
            "end": _round(self.end),
            "text": self.text,
            "probability": _round(self.probability),
        }
        if self.speaker is not None:
            data["speaker"] = self.speaker
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Word:
        return cls(
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data["text"]),
            probability=float(data.get("probability", 0.0)),
            speaker=data.get("speaker"),
        )


@dataclass
class Segment:
    """A stretch of speech as decoded by Whisper, with its quality signals.

    Attributes:
        id: Position in the final transcript (renumbered after post-processing).
        start, end: Seconds from the start of the recording.
        text: Decoded text, without surrounding whitespace.
        avg_logprob: Average token log-probability (closer to 0 = more confident).
        no_speech_prob: The model's probability that the window held no speech.
        compression_ratio: gzip ratio of the text; high values mean repetitive output.
        temperature: Decoding temperature that produced the text (fallback raises it).
        words: Word timings, when requested (``--words``) or needed (``--speakers``).
        speaker: ``Speaker N`` label when speaker labelling ran.
        flags: Quality flags from :mod:`pytranscribe.quality`.
        unit: Index of the work unit the segment came from.
    """

    id: int
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 1.0
    temperature: float | None = None
    words: list[Word] | None = None
    speaker: str | None = None
    flags: list[str] = field(default_factory=list)
    unit: int | None = None

    def to_dict(self, *, include_words: bool = True) -> dict[str, Any]:
        data: dict[str, Any] = {
            "id": self.id,
            "start": _round(self.start),
            "end": _round(self.end),
            "text": self.text,
            "speaker": self.speaker,
            "avg_logprob": _round(self.avg_logprob, 4),
            "no_speech_prob": _round(self.no_speech_prob, 4),
            "compression_ratio": _round(self.compression_ratio, 3),
            "temperature": self.temperature,
            "flags": list(self.flags),
            "unit": self.unit,
        }
        if include_words and self.words is not None:
            data["words"] = [word.to_dict() for word in self.words]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Segment:
        words = data.get("words")
        return cls(
            id=int(data["id"]),
            start=float(data["start"]),
            end=float(data["end"]),
            text=str(data["text"]),
            avg_logprob=float(data.get("avg_logprob", 0.0)),
            no_speech_prob=float(data.get("no_speech_prob", 0.0)),
            compression_ratio=float(data.get("compression_ratio", 1.0)),
            temperature=data.get("temperature"),
            words=[Word.from_dict(word) for word in words] if words is not None else None,
            speaker=data.get("speaker"),
            flags=list(data.get("flags", [])),
            unit=data.get("unit"),
        )


@dataclass
class Paragraph:
    """Consecutive segments shown as one Markdown paragraph."""

    start: float
    end: float
    segment_ids: list[int]
    speaker: str | None = None
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": _round(self.start),
            "end": _round(self.end),
            "speaker": self.speaker,
            "flags": list(self.flags),
            "segment_ids": list(self.segment_ids),
        }


@dataclass
class LanguageDecision:
    """Which language a recording is in, and how that was decided.

    Attributes:
        language: ``"sv"``, ``"en"``, or None when the recording holds no speech.
        source: ``"detected"``, ``"user"`` (``--language``) or ``"none"`` (no speech).
        probability: Averaged probability of the chosen language (detection only).
        uncertain: Detection was below the confidence threshold.
        windows: Per-window detail: ``start``, ``end`` and ``probabilities``.
    """

    language: str | None
    source: str
    probability: float | None = None
    uncertain: bool = False
    windows: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> LanguageDecision:
        return cls(
            language=data.get("language"),
            source=str(data.get("source", "detected")),
            probability=data.get("probability"),
            uncertain=bool(data.get("uncertain", False)),
            windows=list(data.get("windows", [])),
        )


@dataclass
class SourceInfo:
    """The recording a transcript was made from."""

    path: str
    name: str
    size: int
    mtime: str
    fingerprint: str
    duration_s: float
    audio_stream: int | None
    codec: str | None
    has_video: bool


@dataclass
class ModelInfo:
    """The model and settings that produced (most of) a transcript."""

    key: str
    repo_id: str
    revision: str | None
    device: str
    compute_type: str
    beam_size: int
    batch_size: int


@dataclass
class GlossaryInfo:
    """Glossary terms passed to the model, where they came from, and what did not fit."""

    terms: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)


@dataclass
class SpeakerInfo:
    """Speaker-labelling options and the labels that were found."""

    enabled: bool = False
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    labels: list[str] = field(default_factory=list)


@dataclass
class TranscriptStats:
    """Processing statistics, used for estimates and troubleshooting."""

    speech_s: float = 0.0
    processing_s: float = 0.0
    realtime_factor: float | None = None
    units: int = 0
    models_used: list[dict[str, Any]] = field(default_factory=list)
    fallbacks: list[str] = field(default_factory=list)


@dataclass
class QualityReport:
    """Quality flags and removed boilerplate, see :mod:`pytranscribe.quality`."""

    counts: dict[str, int] = field(default_factory=dict)
    flags: list[dict[str, Any]] = field(default_factory=list)
    removed: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class Transcript:
    """Everything known about one finished transcription."""

    title: str
    created: str
    tool_version: str
    source: SourceInfo
    request: dict[str, Any]
    request_fingerprint: str
    language: LanguageDecision
    style: str | None
    model: ModelInfo | None  # None when the recording held no speech
    glossary: GlossaryInfo
    speakers: SpeakerInfo
    words: bool
    stats: TranscriptStats
    quality: QualityReport
    segments: list[Segment]
    paragraphs: list[Paragraph]
    warnings: list[str] = field(default_factory=list)

    def segment_map(self) -> dict[int, Segment]:
        """Segments by id."""
        return {segment.id: segment for segment in self.segments}

    def paragraph_text(
        self, paragraph: Paragraph, segments: dict[int, Segment] | None = None
    ) -> str:
        """The paragraph's text: its segments' texts joined with spaces."""
        lookup = segments if segments is not None else self.segment_map()
        parts = (lookup[sid].text.strip() for sid in paragraph.segment_ids)
        return " ".join(part for part in parts if part)

    @property
    def flagged_paragraphs(self) -> int:
        """Number of paragraphs marked with ⚠ in the Markdown."""
        return sum(1 for paragraph in self.paragraphs if paragraph.flags)

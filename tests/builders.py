"""Builders for transcript objects used by writer tests."""

from __future__ import annotations

from pytranscribe.transcript import (
    GlossaryInfo,
    LanguageDecision,
    ModelInfo,
    Paragraph,
    QualityReport,
    Segment,
    SourceInfo,
    SpeakerInfo,
    Transcript,
    TranscriptStats,
    Word,
)


def make_transcript(
    *, title: str = "Föreläsning 3", speakers: bool = False, words: bool = False
) -> Transcript:
    """A small but complete transcript: three paragraphs, one of them flagged."""
    speaker_a, speaker_b = ("Speaker 1", "Speaker 2") if speakers else (None, None)
    segments = [
        Segment(0, 12.2, 20.0, "Välkomna tillbaka.", -0.1, 0.01, 1.1, 0.0, speaker=speaker_a),
        Segment(1, 20.0, 31.5, "Idag pratar vi om regression.", -0.2, 0.02, 1.2, 0.0, speaker=speaker_a),
        Segment(2, 843.0, 850.0, "det här kallas heteroskedasticitet", -1.3, 0.1, 1.3, 0.4, speaker=speaker_b, flags=["low_confidence"]),
        Segment(3, 2470.0, 2475.0, "Har du en fråga där?", -0.3, 0.02, 1.0, 0.0, speaker=speaker_b),
    ]  # fmt: skip
    if words:
        segments[0].words = [
            Word(12.2, 13.0, "Välkomna", 0.98, speaker_a),
            Word(13.0, 14.0, "tillbaka.", 0.97, speaker_a),
        ]
    paragraphs = [
        Paragraph(12.2, 31.5, [0, 1], speaker_a),
        Paragraph(843.0, 850.0, [2], speaker_b, ["low_confidence"]),
        Paragraph(2470.0, 2475.0, [3], speaker_b),
    ]
    return Transcript(
        title=title,
        created="2026-10-09T17:20:00+02:00",
        tool_version="0.1.0",
        source=SourceInfo(
            path=f"C:/lectures/{title}.mp4",
            name=f"{title}.mp4",
            size=123,
            mtime="2026-10-01T10:00:00+02:00",
            fingerprint="sha256:abc",
            duration_s=5530.7,
            audio_stream=1,
            codec="aac",
            has_video=True,
        ),
        request={"language": "auto"},
        request_fingerprint="sha256:def",
        language=LanguageDecision("sv", "detected", 0.99, False),
        style="standard",
        model=ModelInfo("kb-large", "KBLab/kb-whisper-large", None, "cuda", "int8_float16", 5, 1),
        glossary=GlossaryInfo(["ANOVA"] * 14, ["pytranscribe-glossary.txt"], []),
        speakers=SpeakerInfo(
            enabled=speakers, labels=["Speaker 1", "Speaker 2"] if speakers else []
        ),
        words=words,
        stats=TranscriptStats(speech_s=5000.0, processing_s=900.0, realtime_factor=0.16, units=10),
        quality=QualityReport(counts={"low_confidence": 1}, flags=[], removed=[]),
        segments=segments,
        paragraphs=paragraphs,
    )

"""Quality flags, boilerplate removal and paragraph building."""

from __future__ import annotations

import pytest

from pytranscribe.config import ParagraphRules
from pytranscribe.paragraphs import build_paragraphs
from pytranscribe.quality import (
    LOW_CONFIDENCE,
    POSSIBLE_HALLUCINATION,
    REPETITION,
    build_report,
    flag_segments,
    has_repeated_phrase,
    is_boilerplate,
    remove_boilerplate,
)
from pytranscribe.transcript import Segment


def seg(
    i: int,
    start: float,
    end: float,
    text: str = "Hej.",
    *,
    logprob: float = -0.2,
    no_speech: float = 0.01,
    ratio: float = 1.2,
    speaker: str | None = None,
    flags: list[str] | None = None,
) -> Segment:
    return Segment(
        id=i,
        start=start,
        end=end,
        text=text,
        avg_logprob=logprob,
        no_speech_prob=no_speech,
        compression_ratio=ratio,
        speaker=speaker,
        flags=flags or [],
    )


class TestBoilerplate:
    @pytest.mark.parametrize(
        "text",
        [
            "Undertexter från Amara.org-gemenskapen",
            "Textning Stina Hedin www.btistudios.com",
            "Svensktextning.nu",
            "♪ Textning.nu ♪",
            "Subtitles by the Amara.org community",
            "www.example.com",
        ],
    )
    def test_known_credits_are_boilerplate(self, text: str) -> None:
        assert is_boilerplate(text)

    @pytest.mark.parametrize(
        "text",
        [
            "Textning är viktigt för döva studenter.",
            "Vi ska prata om undertexter från Amara.org-gemenskapen och deras kvalitet.",
            "Tack för att ni tittade på förra veckans uppgift.",
        ],
    )
    def test_real_sentences_are_kept(self, text: str) -> None:
        assert not is_boilerplate(text)

    def test_removal_is_logged(self) -> None:
        kept, removed = remove_boilerplate(
            [seg(0, 0, 2, "Hej."), seg(1, 2, 4, "Svensktextning.nu")]
        )
        assert [s.text for s in kept] == ["Hej."]
        assert removed == [{"start": 2.0, "end": 4.0, "text": "Svensktextning.nu"}]


class TestFlags:
    def test_low_confidence(self) -> None:
        segments = [seg(0, 0, 2, logprob=-1.4)]
        flag_segments(segments)
        assert segments[0].flags == [LOW_CONFIDENCE]

    def test_repetition_by_compression_ratio_and_phrase(self) -> None:
        segments = [seg(0, 0, 2, ratio=2.9), seg(1, 2, 4, "och så och så och så och så och så")]
        flag_segments(segments)
        assert REPETITION in segments[0].flags
        assert REPETITION in segments[1].flags

    def test_repeated_segments(self) -> None:
        segments = [seg(i, i, i + 1, "Tack.") for i in range(3)] + [seg(3, 3, 4, "Nästa.")]
        flag_segments(segments)
        assert [REPETITION in s.flags for s in segments] == [True, True, True, False]

    def test_possible_hallucination(self) -> None:
        segments = [seg(0, 0, 2, no_speech=0.8), seg(1, 2, 4, "Tack för att ni tittade!")]
        flag_segments(segments)
        assert all(POSSIBLE_HALLUCINATION in s.flags for s in segments)

    def test_clean_segments_have_no_flags(self) -> None:
        segments = [
            seg(0, 0, 2, "Idag pratar vi om regression."),
            seg(1, 2, 4, "Först lite repetition."),
        ]
        flag_segments(segments)
        assert all(s.flags == [] for s in segments)

    def test_phrase_detector(self) -> None:
        assert has_repeated_phrase("a b a b a b a b a b", 5)
        assert not has_repeated_phrase("a b a b a b", 5)

    def test_report(self) -> None:
        segments = [seg(0, 0, 2, logprob=-2.0), seg(1, 2, 4)]
        flag_segments(segments)
        report = build_report(segments, [{"start": 9.0, "end": 10.0, "text": "x"}])
        assert report.counts[LOW_CONFIDENCE] == 1
        assert report.counts["removed_boilerplate"] == 1
        assert report.flags[0]["segment_id"] == 0
        assert report.flags[0]["reasons"] == [LOW_CONFIDENCE]


class TestParagraphs:
    rules = ParagraphRules(pause_seconds=2.0, soft_max_seconds=60.0, max_seconds=90.0)

    def test_pause_starts_a_new_paragraph(self) -> None:
        paragraphs = build_paragraphs([seg(0, 0, 5), seg(1, 5.5, 9), seg(2, 12, 15)], self.rules)
        assert [p.segment_ids for p in paragraphs] == [[0, 1], [2]]
        assert (paragraphs[0].start, paragraphs[0].end) == (0, 9)

    def test_speaker_change_starts_a_new_paragraph(self) -> None:
        segments = [seg(0, 0, 5, speaker="Speaker 1"), seg(1, 5, 9, speaker="Speaker 2")]
        assert len(build_paragraphs(segments, self.rules)) == 2

    def test_flagged_segments_get_their_own_paragraph(self) -> None:
        segments = [seg(0, 0, 5), seg(1, 5, 9, flags=[LOW_CONFIDENCE]), seg(2, 9, 12)]
        paragraphs = build_paragraphs(segments, self.rules)
        assert [p.segment_ids for p in paragraphs] == [[0], [1], [2]]
        assert paragraphs[1].flags == [LOW_CONFIDENCE]

    def test_long_paragraph_breaks_at_a_sentence_end(self) -> None:
        segments = [seg(i, i * 10, i * 10 + 10, "Mening." if i == 6 else "ord") for i in range(9)]
        paragraphs = build_paragraphs(segments, self.rules)
        assert paragraphs[0].segment_ids == list(range(7))  # 70 s, ends with "Mening."

    def test_paragraph_never_exceeds_the_maximum(self) -> None:
        segments = [seg(i, i * 10, i * 10 + 10, "ord") for i in range(20)]
        paragraphs = build_paragraphs(segments, self.rules)
        assert all(p.end - p.start <= 90 for p in paragraphs)

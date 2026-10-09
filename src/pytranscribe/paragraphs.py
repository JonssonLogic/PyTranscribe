"""Grouping segments into the paragraphs shown in the Markdown transcript.

A new paragraph starts when:

* the speaker changes,
* a flagged segment begins or ends (so a ⚠ marks exactly the doubtful text, never a
  whole paragraph around it),
* there is a pause of at least ``pause_seconds``,
* the paragraph has reached ``soft_max_seconds`` and the previous segment ended a sentence,
* adding the next segment would exceed ``max_seconds``.

Each paragraph gets one timestamp in the Markdown, which keeps transcripts compact while
still letting an agent cite any passage.
"""

from __future__ import annotations

from collections.abc import Sequence

from pytranscribe.config import PARAGRAPHS, ParagraphRules
from pytranscribe.transcript import Paragraph, Segment

_SENTENCE_END = (".", "!", "?", "…", '."', '?"', '!"')


def build_paragraphs(
    segments: Sequence[Segment], rules: ParagraphRules = PARAGRAPHS
) -> list[Paragraph]:
    """Group consecutive segments into paragraphs (see module docstring for the rules)."""
    paragraphs: list[Paragraph] = []
    current: Paragraph | None = None
    previous: Segment | None = None

    for segment in segments:
        if current is None or previous is None or _starts_new(current, previous, segment, rules):
            current = Paragraph(
                start=segment.start,
                end=segment.end,
                segment_ids=[segment.id],
                speaker=segment.speaker,
                flags=list(segment.flags),
            )
            paragraphs.append(current)
        else:
            current.segment_ids.append(segment.id)
            current.end = max(current.end, segment.end)
        previous = segment
    return paragraphs


def _starts_new(
    current: Paragraph, previous: Segment, segment: Segment, rules: ParagraphRules
) -> bool:
    if segment.speaker != current.speaker:
        return True
    if sorted(segment.flags) != sorted(current.flags):
        return True
    if segment.start - previous.end >= rules.pause_seconds:
        return True
    length = previous.end - current.start
    if length >= rules.soft_max_seconds and previous.text.rstrip().endswith(_SENTENCE_END):
        return True
    return segment.end - current.start > rules.max_seconds

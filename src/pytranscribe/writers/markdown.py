"""The Markdown transcript: the primary output and a stable, versioned format contract.

Format ``pytranscribe-md/1`` (SPEC.md section 5.2):

* UTF-8 without BOM, ``\\n`` line endings.
* YAML front matter between ``---`` lines with the keys in :data:`FRONT_MATTER_KEYS`,
  always present, in this order. Within a format version keys may be added (at the end)
  but are never renamed or removed.
* One ``# Title`` heading.
* One paragraph per block, separated by blank lines. Each paragraph is a single line::

      [HH:MM:SS] **Speaker N:** ⚠ (reason, reason) text

  where the speaker part appears only with speaker labels and the ⚠ part only for
  flagged passages. Nothing else appears in the body, so ``^\\[(\\d{2}:\\d{2}:\\d{2})\\]``
  finds every paragraph.

Changing any of this is a breaking change for downstream processing: bump
:data:`pytranscribe.config.MARKDOWN_FORMAT` and update SPEC.md and the skill reference.
"""

from __future__ import annotations

from pytranscribe import config
from pytranscribe.quality import FLAG_LABELS
from pytranscribe.transcript import Paragraph, Segment, Transcript
from pytranscribe.util.timefmt import hms
from pytranscribe.util.yamlfmt import Raw, front_matter

#: Front-matter keys, in output order. Part of the format contract.
FRONT_MATTER_KEYS = (
    "format",
    "title",
    "source",
    "duration",
    "language",
    "language_source",
    "language_probability",
    "language_uncertain",
    "model",
    "style",
    "device",
    "speakers",
    "glossary",
    "glossary_terms",
    "flagged_passages",
    "transcribed",
    "tool",
)


def render_markdown(transcript: Transcript) -> str:
    """Render the transcript in format ``pytranscribe-md/1``."""
    blocks = [front_matter(_front_matter_pairs(transcript)), f"# {transcript.title}"]
    segments = transcript.segment_map()
    blocks.extend(_paragraph_line(transcript, p, segments) for p in transcript.paragraphs)
    return "\n\n".join(block.rstrip("\n") for block in blocks) + "\n"


def _front_matter_pairs(t: Transcript) -> list[tuple[str, object]]:
    values: dict[str, object] = {
        "format": config.MARKDOWN_FORMAT,
        "title": t.title,
        "source": t.source.name,
        "duration": hms(t.source.duration_s),
        "language": t.language.language,
        "language_source": t.language.source,
        "language_probability": t.language.probability,
        "language_uncertain": t.language.uncertain,
        "model": t.model.repo_id if t.model else None,
        "style": t.style,
        "device": t.model.device if t.model else None,
        "speakers": list(t.speakers.labels),
        "glossary": ", ".join(t.glossary.sources) if t.glossary.sources else None,
        "glossary_terms": len(t.glossary.terms),
        "flagged_passages": t.flagged_paragraphs,
        "transcribed": Raw(t.created),  # a YAML timestamp, intentionally unquoted
        "tool": f"pytranscribe {t.tool_version}",
    }
    return [(key, values[key]) for key in FRONT_MATTER_KEYS]


def _paragraph_line(t: Transcript, paragraph: Paragraph, segments: dict[int, Segment]) -> str:
    parts = [f"[{hms(paragraph.start)}]"]
    if paragraph.speaker:
        parts.append(f"**{paragraph.speaker}:**")
    if paragraph.flags:
        labels = ", ".join(FLAG_LABELS.get(flag, flag) for flag in paragraph.flags)
        parts.append(f"⚠ ({labels})")
    # Whisper text never contains line breaks, but a paragraph must stay on one line.
    parts.append(" ".join(t.paragraph_text(paragraph, segments).split()))
    return " ".join(part for part in parts if part)

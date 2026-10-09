"""Output writers: turning a :class:`~pytranscribe.transcript.Transcript` into files.

* :mod:`.markdown` renders the transcript itself (the primary format, SPEC.md 5.2).
* :mod:`.json_writer` renders the JSON companion with extra detail (SPEC.md 5.3).

The JSON is written first and records a hash of the Markdown. That makes the pair safe to
interrupt (a missing Markdown is simply regenerated) and lets the tool notice when someone
edited the Markdown afterwards. To add a format (for example SRT subtitles), add a module
with a ``render(transcript) -> str`` function, a path in
:class:`~pytranscribe.paths.OutputPaths`, and a write step in :func:`write_transcript`.
"""

from __future__ import annotations

from pytranscribe.fingerprint import text_sha256
from pytranscribe.paths import OutputPaths
from pytranscribe.transcript import Transcript
from pytranscribe.util.atomic import atomic_write_text
from pytranscribe.writers.json_writer import render_json
from pytranscribe.writers.markdown import render_markdown

__all__ = ["render_json", "render_markdown", "write_transcript"]


def write_transcript(transcript: Transcript, outputs: OutputPaths) -> None:
    """Render both formats and write them atomically: JSON first, then Markdown."""
    markdown = render_markdown(transcript)
    document = render_json(
        transcript,
        markdown_name=outputs.markdown.name,
        markdown_sha256=text_sha256(markdown),
    )
    atomic_write_text(outputs.json, document)
    atomic_write_text(outputs.markdown, markdown)

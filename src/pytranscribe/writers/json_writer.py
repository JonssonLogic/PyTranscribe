"""The JSON companion: extra detail for programs (schema ``pytranscribe.transcript/1``).

Holds what the Markdown cannot carry compactly: confidence values per segment, timing per
word, the fingerprints used to skip finished recordings, and a hash of the Markdown as
written (to detect manual edits). Field reference: ``skill/reference/output-format.md``.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from pytranscribe import config
from pytranscribe.transcript import Transcript


def build_document(t: Transcript, *, markdown_name: str, markdown_sha256: str) -> dict[str, Any]:
    """Build the JSON document as a dict (exposed for tests)."""
    include_words = t.words or t.speakers.enabled
    return {
        "schema": config.JSON_SCHEMA,
        "tool": {"name": "pytranscribe", "version": t.tool_version},
        "created": t.created,
        "title": t.title,
        "source": asdict(t.source),
        "settings": {
            "request": t.request,
            "request_fingerprint": t.request_fingerprint,
            "language": t.language.to_dict(),
            "style": t.style,
            "model": asdict(t.model) if t.model else None,
            "glossary": asdict(t.glossary),
            "speakers": {
                "enabled": t.speakers.enabled,
                "num_speakers": t.speakers.num_speakers,
                "min_speakers": t.speakers.min_speakers,
                "max_speakers": t.speakers.max_speakers,
            },
            "words": t.words,
        },
        "stats": asdict(t.stats),
        "quality": asdict(t.quality),
        "speakers": list(t.speakers.labels),
        "segments": [segment.to_dict(include_words=include_words) for segment in t.segments],
        "paragraphs": [paragraph.to_dict() for paragraph in t.paragraphs],
        "warnings": list(t.warnings),
        "outputs": {"markdown": markdown_name, "markdown_sha256": markdown_sha256},
    }


def render_json(t: Transcript, *, markdown_name: str, markdown_sha256: str) -> str:
    """Render the JSON companion as UTF-8 text."""
    document = build_document(t, markdown_name=markdown_name, markdown_sha256=markdown_sha256)
    return json.dumps(document, ensure_ascii=False, indent=1) + "\n"

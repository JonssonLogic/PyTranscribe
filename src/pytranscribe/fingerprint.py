"""Fingerprints that decide whether an existing transcript is still up to date.

A transcript is up to date when its JSON companion records the same *source fingerprint*
(the recording has not changed) and the same *request fingerprint* (the options that change
the content are the same). Up-to-date recordings are skipped, so agents can repeat a command
at no cost (SPEC.md section 4.4).

The JSON also stores a hash of the Markdown as written. If the Markdown no longer matches,
someone edited it, and it is only overwritten with ``--force``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pytranscribe import config
from pytranscribe.paths import OutputPaths
from pytranscribe.request import TranscribeRequest
from pytranscribe.util.atomic import read_json

_CHUNK = 1 << 20  # 1 MiB


def source_fingerprint(path: Path) -> str:
    """Fingerprint a recording by its size and the hash of its first and last MiB.

    Reading two MiB is fast even for multi-gigabyte videos, and it survives copying or
    moving the file (which changes the modification time but not the content).
    """
    size = path.stat().st_size
    digest = hashlib.sha256(str(size).encode())
    with open(path, "rb") as handle:
        digest.update(handle.read(_CHUNK))
        if size > _CHUNK:
            handle.seek(max(_CHUNK, size - _CHUNK))
            digest.update(handle.read(_CHUNK))
    return "sha256:" + digest.hexdigest()[:32]


def request_fingerprint(request: TranscribeRequest, glossary_terms: Sequence[str]) -> str:
    """Fingerprint the options that change transcript content, plus the output formats.

    Editing the glossary therefore makes existing transcripts out of date, and so does a
    new Markdown format or JSON schema version.
    """
    payload = {
        "settings": request.output_settings(),
        "glossary": list(glossary_terms),
        "formats": [config.MARKDOWN_FORMAT, config.JSON_SCHEMA],
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def text_sha256(text: str) -> str:
    """Hash of a text as written to disk (UTF-8), used to detect edited transcripts."""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ExistingTranscript:
    """What is already on disk for one recording.

    Attributes:
        exists: A Markdown or JSON transcript exists.
        up_to_date: Both exist, nothing was edited, and both fingerprints match.
        edited: The Markdown differs from what the tool wrote (or has no JSON companion),
            so it must not be overwritten without ``--force``.
        source_unchanged: The recording still matches the transcript (None if unknown).
        settings: The ``request`` stored in the existing JSON, if readable.
    """

    exists: bool
    up_to_date: bool
    edited: bool
    source_unchanged: bool | None
    settings: dict[str, Any] | None


def inspect_existing(
    outputs: OutputPaths, source_fp: str | None, request_fp: str | None
) -> ExistingTranscript:
    """Compare the transcripts on disk with the current recording and options.

    Args:
        outputs: Where this recording's transcripts live.
        source_fp: Current :func:`source_fingerprint`, or None to skip that comparison.
        request_fp: Current :func:`request_fingerprint`, or None to skip that comparison.
    """
    md_exists = outputs.markdown.is_file()
    json_exists = outputs.json.is_file()
    if not md_exists and not json_exists:
        return ExistingTranscript(False, False, False, None, None)

    data: dict[str, Any] | None = None
    if json_exists:
        try:
            loaded = read_json(outputs.json)
            data = loaded if isinstance(loaded, dict) else None
        except (OSError, ValueError):
            data = None

    recorded_md_hash = _get(data, "outputs", "markdown_sha256")
    recorded_source = _get(data, "source", "fingerprint")
    recorded_request = _get(data, "settings", "request_fingerprint")
    settings = _get(data, "settings", "request")

    edited = False
    if md_exists:
        current_md_hash = text_sha256(outputs.markdown.read_text(encoding="utf-8"))
        edited = data is None or recorded_md_hash != current_md_hash

    source_unchanged = None if source_fp is None or data is None else recorded_source == source_fp
    up_to_date = (
        md_exists
        and data is not None
        and not edited
        and bool(source_unchanged)
        and (request_fp is None or recorded_request == request_fp)
    )
    return ExistingTranscript(
        exists=True,
        up_to_date=up_to_date,
        edited=edited,
        source_unchanged=source_unchanged,
        settings=settings if isinstance(settings, dict) else None,
    )


def _get(data: dict[str, Any] | None, *keys: str) -> Any:
    current: Any = data
    for key in keys:
        if not isinstance(current, dict):
            return None
        current = current.get(key)
    return current

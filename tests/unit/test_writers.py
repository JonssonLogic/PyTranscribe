"""The Markdown format contract (pytranscribe-md/1) and the JSON companion.

Downstream processing relies on the Markdown structure, so these tests pin it down. A
change that breaks them is a breaking change of the format: bump MARKDOWN_FORMAT.
"""

from __future__ import annotations

import datetime
import json
import re
from pathlib import Path

import pytest
import yaml

from pytranscribe import config
from pytranscribe.fingerprint import text_sha256
from pytranscribe.paths import OutputPaths
from pytranscribe.writers import render_markdown, write_transcript
from pytranscribe.writers.json_writer import build_document
from pytranscribe.writers.markdown import FRONT_MATTER_KEYS
from tests.builders import make_transcript

PARAGRAPH = re.compile(r"^\[(\d{2}:\d{2}:\d{2})\] (\*\*Speaker \d+:\*\* )?(⚠ \([a-z ,]+\) )?\S.*$")


def split(markdown: str) -> tuple[dict, list[str]]:
    """Front matter (parsed) and body lines of a transcript."""
    assert markdown.startswith("---\n")
    end = markdown.index("\n---\n", 4)
    front = yaml.safe_load(markdown[4:end])
    body = markdown[end + 5 :]
    return front, body.split("\n")


class TestMarkdownContract:
    def test_front_matter_keys_and_types(self) -> None:
        front, _ = split(render_markdown(make_transcript()))
        assert list(front) == list(FRONT_MATTER_KEYS)
        assert front["format"] == config.MARKDOWN_FORMAT
        assert front["title"] == "Föreläsning 3"
        assert front["source"] == "Föreläsning 3.mp4"
        assert front["duration"] == "01:32:10"
        assert front["language"] == "sv"
        assert front["language_source"] == "detected"
        assert front["language_probability"] == 0.99
        assert front["language_uncertain"] is False
        assert front["model"] == "KBLab/kb-whisper-large"
        assert front["style"] == "standard"
        assert front["device"] == "cuda"
        assert front["speakers"] == []
        assert front["glossary"] == "pytranscribe-glossary.txt"
        assert front["glossary_terms"] == 14
        assert front["flagged_passages"] == 1
        assert isinstance(front["transcribed"], datetime.datetime)
        assert front["tool"] == "pytranscribe 0.1.0"

    def test_body_is_a_title_and_one_line_per_paragraph(self) -> None:
        _, lines = split(render_markdown(make_transcript()))
        assert lines[0] == ""
        assert lines[1] == "# Föreläsning 3"
        content = [line for line in lines[2:] if line]
        assert content == [
            "[00:00:12] Välkomna tillbaka. Idag pratar vi om regression.",
            "[00:14:03] ⚠ (low confidence) det här kallas heteroskedasticitet",
            "[00:41:10] Har du en fråga där?",
        ]
        assert all(PARAGRAPH.match(line) for line in content)
        # Paragraphs are separated by exactly one blank line.
        assert lines[2::2] == ["", "", "", ""] and lines[-1] == ""

    def test_speaker_labels(self) -> None:
        front, lines = split(render_markdown(make_transcript(speakers=True)))
        assert front["speakers"] == ["Speaker 1", "Speaker 2"]
        content = [line for line in lines[2:] if line]
        assert content[0].startswith("[00:00:12] **Speaker 1:** Välkomna")
        assert content[1].startswith("[00:14:03] **Speaker 2:** ⚠ (low confidence) det här")
        assert all(PARAGRAPH.match(line) for line in content)

    @pytest.mark.parametrize("title", ["2026-10-09", "yes", "Ämne: statistik", "#1 intro", "01:30"])
    def test_tricky_titles_stay_valid_yaml(self, title: str) -> None:
        front, lines = split(render_markdown(make_transcript(title=title)))
        assert front["title"] == title
        assert lines[1] == f"# {title}"

    def test_files_are_utf8_without_bom_and_use_lf(self, tmp_path: Path) -> None:
        outputs = OutputPaths(tmp_path / "x.transcript.md", tmp_path / "x.transcript.json")
        write_transcript(make_transcript(), outputs)
        raw = outputs.markdown.read_bytes()
        assert not raw.startswith(b"\xef\xbb\xbf")
        assert b"\r\n" not in raw
        document = json.loads(outputs.json.read_text(encoding="utf-8"))
        assert document["outputs"] == {
            "markdown": "x.transcript.md",
            "markdown_sha256": text_sha256(raw.decode("utf-8")),
        }


class TestJsonCompanion:
    def test_schema_and_sections(self) -> None:
        document = build_document(make_transcript(), markdown_name="x.md", markdown_sha256="h")
        assert document["schema"] == config.JSON_SCHEMA
        assert set(document) >= {
            "schema", "tool", "created", "title", "source", "settings", "stats", "quality",
            "speakers", "segments", "paragraphs", "warnings", "outputs",
        }  # fmt: skip
        assert document["settings"]["language"]["language"] == "sv"
        assert document["settings"]["model"]["key"] == "kb-large"
        assert document["segments"][2]["flags"] == ["low_confidence"]
        assert document["paragraphs"][1]["segment_ids"] == [2]

    def test_words_only_when_requested(self) -> None:
        without = build_document(
            make_transcript(words=False), markdown_name="x", markdown_sha256="h"
        )
        assert "words" not in without["segments"][0]
        with_words = build_document(
            make_transcript(words=True), markdown_name="x", markdown_sha256="h"
        )
        assert with_words["segments"][0]["words"][0]["text"] == "Välkomna"

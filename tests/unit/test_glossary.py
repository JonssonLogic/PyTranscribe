"""Glossary parsing, merging and fitting into the prompt budget."""

from __future__ import annotations

from pathlib import Path

import pytest

from pytranscribe.config import GLOSSARY_FILENAME
from pytranscribe.errors import UsageError
from pytranscribe.glossary import (
    fit_hotwords,
    load_glossary,
    parse_glossary_text,
    parse_terms_option,
)


def test_parse_text_skips_comments_and_blank_lines() -> None:
    text = "# Statistik HT26\nANOVA\n\n  p-värde  \n# not this\nKolmogorov–Smirnov\n"
    assert parse_glossary_text(text) == ["ANOVA", "p-värde", "Kolmogorov–Smirnov"]


def test_parse_terms_option() -> None:
    assert parse_terms_option("Bayes, posterior; prior\nlikelihood,,") == [
        "Bayes",
        "posterior",
        "prior",
        "likelihood",
    ]


def test_sources_are_merged_in_priority_order_without_duplicates(tmp_path: Path) -> None:
    (tmp_path / GLOSSARY_FILENAME).write_text("﻿ANOVA\nregression\n", encoding="utf-8")  # with BOM
    extra = tmp_path / "extra.txt"
    extra.write_text("regression\nt-test\n", encoding="utf-8")
    glossary = load_glossary(tmp_path, str(extra), "Bayes, ANOVA")
    assert glossary.terms == ("ANOVA", "regression", "t-test", "Bayes")
    assert glossary.sources == (GLOSSARY_FILENAME, "extra.txt", "--terms")


def test_no_glossary(tmp_path: Path) -> None:
    glossary = load_glossary(tmp_path, None, None)
    assert glossary.terms == () and glossary.sources == ()


def test_missing_glossary_file(tmp_path: Path) -> None:
    with pytest.raises(UsageError) as error:
        load_glossary(tmp_path, str(tmp_path / "missing.txt"), None)
    assert error.value.code == "glossary_not_found"


def test_fit_hotwords_drops_terms_that_do_not_fit() -> None:
    def count(text: str) -> int:
        return len(text.split())

    hotwords, used, dropped = fit_hotwords(["one", "two", "three", "four"], count, max_tokens=3)
    assert hotwords == "one, two, three"
    assert used == ["one", "two", "three"]
    assert dropped == ["four"]
    assert fit_hotwords([], count) == (None, [], [])

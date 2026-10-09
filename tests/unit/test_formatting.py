"""YAML front-matter emitter and time formatting."""

from __future__ import annotations

import datetime

import pytest
import yaml

from pytranscribe.util.timefmt import hms, human_duration
from pytranscribe.util.yamlfmt import Raw, front_matter, scalar

TRICKY_STRINGS = [
    "Föreläsning 3", "01:32:10", "12:30", "yes", "No", "null", "~", "on", "OFF", "Y",
    "2026-10-09", "3.14", "1e5", "0x1F", "1_000", "+12", ".inf", "-.inf", ".nan",
    "#hashtag", "- item", "key: value", "ends with:", "a # comment", " leading", "trailing ",
    "quote's", '"quoted"', "[brackets]", "{braces}", "*star", "&anchor", "!tag", "%percent",
    "@at", "`tick", "|pipe", ">gt", "tab\there", "line\nbreak", "", "Ämne: Statistik (del 2)",
]  # fmt: skip


def load(document: str) -> dict:
    return next(doc for doc in yaml.safe_load_all(document) if doc is not None)


@pytest.mark.parametrize("text", TRICKY_STRINGS)
def test_strings_survive_a_yaml_round_trip(text: str) -> None:
    assert load(front_matter([("value", text)]))["value"] == text


@pytest.mark.parametrize("text", [*TRICKY_STRINGS, "a, b", "x]y", "{z}"])
def test_list_items_survive_a_yaml_round_trip(text: str) -> None:
    assert load(front_matter([("items", [text, "Speaker 1"])]))["items"] == [text, "Speaker 1"]


def test_ordinary_values_stay_readable() -> None:
    assert scalar("Föreläsning 3") == "Föreläsning 3"
    assert scalar("KBLab/kb-whisper-large") == "KBLab/kb-whisper-large"
    assert scalar("01:32:10") == '"01:32:10"'  # YAML 1.1 would read it as the number 5530
    assert scalar(None) == "null"
    assert scalar(True) == "true"
    assert scalar(14) == "14"
    assert scalar(0.99) == "0.99"
    assert scalar([]) == "[]"
    assert scalar(["Speaker 1", "Speaker 2"]) == "[Speaker 1, Speaker 2]"


def test_raw_timestamp_is_a_yaml_datetime() -> None:
    data = load(front_matter([("transcribed", Raw("2026-10-09T17:20:00+02:00"))]))
    assert isinstance(data["transcribed"], datetime.datetime)


def test_front_matter_keeps_key_order() -> None:
    document = front_matter([("b", 1), ("a", 2), ("c", 3)])
    assert document == "---\nb: 1\na: 2\nc: 3\n---\n"


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "00:00:00"),
        (59.9, "00:00:59"),
        (5530.7, "01:32:10"),
        (36000, "10:00:00"),
        (-3, "00:00:00"),
    ],
)
def test_hms(seconds: float, expected: str) -> None:
    assert hms(seconds) == expected


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [(35, "35 s"), (240, "4 min"), (3600, "1 h"), (5520, "1 h 32 min")],
)
def test_human_duration(seconds: float, expected: str) -> None:
    assert human_duration(seconds) == expected

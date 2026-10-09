"""Cutting recordings into work units at pauses."""

from __future__ import annotations

from itertools import pairwise

import pytest

from pytranscribe.units import plan_work_units
from pytranscribe.vad import SpeechRegion, merge_regions


def regions(*pairs: tuple[float, float]) -> list[SpeechRegion]:
    return [SpeechRegion(a, b) for a, b in pairs]


def assert_contiguous(units, duration: float) -> None:
    assert units[0].start == 0.0
    assert units[-1].end == duration
    for previous, following in pairwise(units):
        assert previous.end == following.start
    assert [u.index for u in units] == list(range(len(units)))


def test_no_speech_means_no_units() -> None:
    assert plan_work_units([], 100.0) == []


def test_short_recording_is_one_unit() -> None:
    units = plan_work_units(regions((1, 50), (60, 90)), 100.0)
    assert [(u.start, u.end) for u in units] == [(0.0, 100.0)]


def test_cuts_in_the_middle_of_pauses_after_the_target() -> None:
    speech = regions((0, 100), (110, 300), (310, 650), (660, 1250), (1260, 1500))
    units = plan_work_units(speech, 1500.0, target=600, max_len=900)
    assert [u.end for u in units[:-1]] == [655.0, 1255.0]
    assert_contiguous(units, 1500.0)


def test_never_longer_than_max_and_prefers_an_earlier_pause() -> None:
    # One pause at 300 s, then 1000 s of continuous speech.
    speech = regions((0, 299), (301, 1400))
    units = plan_work_units(speech, 1400.0, target=600, max_len=900)
    assert units[0].end == 300.0  # the pause, rather than a forced cut inside speech
    assert all(u.duration <= 900 for u in units)
    assert_contiguous(units, 1400.0)


def test_continuous_speech_is_cut_at_target_intervals() -> None:
    units = plan_work_units(regions((0, 2000)), 2000.0, target=600, max_len=900)
    assert [u.end for u in units] == [600.0, 1200.0, 2000.0]  # last unit 800 s <= max_len


def test_short_tail_is_folded_into_the_previous_unit() -> None:
    speech = regions((0, 600), (602, 700))
    units = plan_work_units(speech, 700.0, target=600, max_len=900)
    assert len(units) == 1


@pytest.mark.parametrize("gap", [0.0, 0.05])
def test_merge_regions_joins_touching_regions(gap: float) -> None:
    merged = merge_regions(regions((5, 10), (0, 4), (4 + gap, 6)))
    assert [(r.start, r.end) for r in merged] == [(0, 10)]

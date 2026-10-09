"""Shared fixtures.

Every test runs with its own app folder (``PYTRANSCRIBE_HOME``), so tests never touch the
real jobs, work files or history of the machine they run on.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.fakes import FakeEngineFactory, fake_services, write_wav

requires_ffmpeg = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)


@pytest.fixture(autouse=True)
def restore_environment() -> Iterator[None]:
    """Undo environment changes made by code under test (the CLI sets offline variables)."""
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture(autouse=True)
def isolated_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A private app folder for each test."""
    home = tmp_path / "app-home"
    monkeypatch.setenv("PYTRANSCRIBE_HOME", str(home))
    return home


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    """A 65-second WAV file in its own folder."""
    folder = tmp_path / "lectures"
    folder.mkdir()
    return write_wav(folder / "Föreläsning 1.wav", 65.0)


@pytest.fixture
def engine_factory() -> FakeEngineFactory:
    return FakeEngineFactory()


@pytest.fixture
def use_fakes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, engine_factory: FakeEngineFactory
) -> FakeEngineFactory:
    """Make jobs (and so the CLI) use fake models instead of real ones."""
    monkeypatch.setattr(
        "pytranscribe.jobs.runner.default_services",
        lambda: fake_services(tmp_path / "work", engine_factory),
    )
    return engine_factory

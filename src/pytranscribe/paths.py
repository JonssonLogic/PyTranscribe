"""Where things live: the app data folder, transcript file names and input discovery."""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from pathlib import Path

import platformdirs

from pytranscribe import config

#: Extensions picked up when a folder is given. Files named explicitly are accepted
#: whatever their extension; ffprobe then decides whether they contain audio.
MEDIA_EXTENSIONS = frozenset(
    {
        # Audio
        ".mp3", ".m4a", ".m4b", ".aac", ".wav", ".flac", ".ogg", ".oga", ".opus",
        ".wma", ".aif", ".aiff", ".amr",
        # Video
        ".mp4", ".m4v", ".mkv", ".mov", ".avi", ".wmv", ".webm", ".mpg", ".mpeg",
        ".ts", ".mts", ".3gp", ".flv",
    }
)  # fmt: skip

_GLOB_CHARS = frozenset("*?[")


# --- App folders ----------------------------------------------------------------------------


def app_home() -> Path:
    """Return the per-user app folder, creating it if needed.

    Windows: ``%LOCALAPPDATA%\\pytranscribe``. Override with ``PYTRANSCRIBE_HOME``.
    """
    override = os.environ.get(config.ENV_HOME)
    root = Path(override) if override else Path(platformdirs.user_data_dir("pytranscribe", False))
    root.mkdir(parents=True, exist_ok=True)
    return root


def jobs_dir() -> Path:
    """Folder holding one sub-folder per job (status, log)."""
    return _subdir("jobs")


def work_root() -> Path:
    """Folder holding resumable work files (decoded audio, checkpoints) per recording."""
    return _subdir("work")


def models_dir() -> Path:
    """Folder for models converted locally (opt-in models without a ready-made file)."""
    return _subdir("models")


def runner_lock_path() -> Path:
    """Lock file that lets only one job use the GPU at a time."""
    return app_home() / "runner.lock"


def history_path() -> Path:
    """JSON-lines file with past processing speeds, used for time estimates."""
    return app_home() / "history.jsonl"


def _subdir(name: str) -> Path:
    path = app_home() / name
    path.mkdir(parents=True, exist_ok=True)
    return path


# --- Inputs and outputs -----------------------------------------------------------------------


@dataclass(frozen=True)
class InputFile:
    """A recording to transcribe.

    Attributes:
        path: Absolute path of the recording.
        base: The folder the user named (or the file's own folder). ``--out`` mirrors the
            sub-folders below it.
    """

    path: Path
    base: Path


@dataclass(frozen=True)
class OutputPaths:
    """The transcript files written for one recording."""

    markdown: Path
    json: Path


def output_paths(item: InputFile, out_dir: Path | None = None) -> OutputPaths:
    """Return where the transcripts of ``item`` go.

    ``Föreläsning 3.mp4`` becomes ``Föreläsning 3.transcript.md`` and
    ``Föreläsning 3.transcript.json``, next to the recording or below ``out_dir``.
    """
    name = item.path.stem + config.TRANSCRIPT_SUFFIX
    if out_dir is None:
        folder = item.path.parent
    else:
        try:
            relative = item.path.parent.relative_to(item.base)
        except ValueError:
            relative = Path()
        folder = out_dir / relative
    return OutputPaths(markdown=folder / f"{name}.md", json=folder / f"{name}.json")


def is_transcript_output(path: Path) -> bool:
    """True for files this tool writes, so folder scans never pick them up as input."""
    name = path.name.lower()
    return name.endswith(config.TRANSCRIPT_SUFFIX + ".md") or name.endswith(
        config.TRANSCRIPT_SUFFIX + ".json"
    )


def discover_inputs(
    raw_paths: list[str], recursive: bool = False
) -> tuple[list[InputFile], list[str]]:
    """Expand files, folders and glob patterns into a sorted list of recordings.

    Args:
        raw_paths: Paths as given on the command line.
        recursive: Also look in sub-folders of named folders (and expand ``**`` in globs).

    Returns:
        ``(inputs, missing)``: the recordings found (deduplicated) and the raw paths that
        matched nothing.
    """
    found: dict[Path, InputFile] = {}
    missing: list[str] = []
    for raw in raw_paths:
        literal = Path(raw).expanduser()
        if literal.exists():
            candidates = [literal]
        elif _GLOB_CHARS & set(raw):
            # PowerShell does not expand wildcards, so do it here for every shell.
            candidates = [Path(p) for p in sorted(glob.glob(raw, recursive=recursive))]
        else:
            candidates = []
        if not candidates:
            missing.append(raw)
            continue
        for candidate in candidates:
            if candidate.is_dir():
                base = candidate.resolve()
                pattern = "**/*" if recursive else "*"
                for child in sorted(candidate.glob(pattern)):
                    if (
                        child.is_file()
                        and child.suffix.lower() in MEDIA_EXTENSIONS
                        and not is_transcript_output(child)
                    ):
                        resolved = child.resolve()
                        found.setdefault(resolved, InputFile(resolved, base))
            elif candidate.is_file() and not is_transcript_output(candidate):
                resolved = candidate.resolve()
                found.setdefault(resolved, InputFile(resolved, resolved.parent))
    return sorted(found.values(), key=lambda item: str(item.path).lower()), missing

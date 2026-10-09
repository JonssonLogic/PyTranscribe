"""Installing the Agent Skill that teaches agents how to use this tool.

The skill (``SKILL.md`` plus reference files) ships inside the package, in
``pytranscribe/skill/``. ``pytranscribe install-skill`` copies it to each agent's user-level
skill folder:

* ``~/.claude/skills/pytranscribe`` (Claude Code),
* ``~/.codex/skills/pytranscribe`` (OpenAI Codex),
* ``~/.agents/skills/pytranscribe`` (shared location read by Gemini CLI and other tools
  following the Agent Skills standard).

A ``.pytranscribe-version`` file records the tool version and a hash of the skill's content, so
``doctor`` can tell when an installed copy is out of date, also after editing the skill in an
editable install (where the version number does not change).
"""

from __future__ import annotations

import hashlib
import shutil
from importlib import resources
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import Any

from pytranscribe import __version__

SKILL_NAME = "pytranscribe"
VERSION_FILE = ".pytranscribe-version"


def default_targets() -> dict[str, Path]:
    """User-level skill folders of the supported agents, by agent name."""
    home = Path.home()
    return {
        "claude": home / ".claude" / "skills",
        "codex": home / ".codex" / "skills",
        "agents": home / ".agents" / "skills",
    }


def detected_targets() -> dict[str, Path]:
    """Default targets for the agents present on this machine.

    Claude Code and Codex count as present when their home folder (``~/.claude``,
    ``~/.codex``) exists. ``~/.agents/skills`` is always included: it is the shared location of
    the Agent Skills standard (Gemini CLI reads it, other tools may too).
    """
    home = Path.home()
    targets = default_targets()
    return {
        agent: path
        for agent, path in targets.items()
        if agent == "agents" or (home / f".{agent}").is_dir()
    }


def skill_source() -> Traversable:
    """The packaged skill folder."""
    return resources.files("pytranscribe") / "skill"


def skill_hash() -> str:
    """Short hash of the packaged skill's files (names and content)."""
    digest = hashlib.sha256()
    for name, data in sorted(_files(skill_source())):
        digest.update(name.encode("utf-8") + b"\0" + data)
    return digest.hexdigest()[:16]


def install(targets: list[Path], *, dry_run: bool = False) -> list[dict[str, Any]]:
    """Copy the skill into ``<target>/pytranscribe`` for every target folder.

    Files from an earlier version are replaced. A same-named folder that this tool did not
    create is left alone apart from the files it overwrites.
    """
    results = []
    for target in targets:
        destination = target / SKILL_NAME
        previous, _ = _read_marker(destination)
        if not dry_run:
            if previous is not None:
                shutil.rmtree(destination, ignore_errors=True)  # drop files no longer shipped
            for name, data in _files(skill_source()):
                path = destination / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            marker = f"{__version__}\n{skill_hash()}\n"
            (destination / VERSION_FILE).write_text(marker, encoding="utf-8")
        results.append(
            {
                "path": str(destination),
                "previous_version": previous,
                "version": __version__,
                "status": "would install" if dry_run else "installed",
            }
        )
    return results


def installed_status() -> list[dict[str, Any]]:
    """Where the skill is installed and which version, for each default target."""
    status = []
    current_hash = skill_hash()
    for agent, target in default_targets().items():
        destination = target / SKILL_NAME
        version, content_hash = _read_marker(destination)
        status.append(
            {
                "agent": agent,
                "path": str(destination),
                "installed": (destination / "SKILL.md").exists(),
                "version": version,
                "current": version == __version__ and content_hash == current_hash,
            }
        )
    return status


def _read_marker(destination: Path) -> tuple[str | None, str | None]:
    """(version, content hash) from the marker file, or (None, None) if there is none."""
    try:
        lines = (destination / VERSION_FILE).read_text(encoding="utf-8").split()
    except OSError:
        return None, None
    return (lines[0] if lines else None), (lines[1] if len(lines) > 1 else None)


def _files(folder: Traversable, prefix: str = "") -> list[tuple[str, bytes]]:
    """All files below ``folder`` as (relative path, content), skipping hidden/cache entries."""
    found: list[tuple[str, bytes]] = []
    for entry in folder.iterdir():
        if entry.name.startswith((".", "__")):
            continue
        relative = f"{prefix}{entry.name}"
        if entry.is_dir():
            found += _files(entry, relative + "/")
        else:
            found.append((relative, entry.read_bytes()))
    return found

"""``pytranscribe install-skill``: install the Agent Skill for coding agents."""

from __future__ import annotations

import argparse
from pathlib import Path

from pytranscribe.cli.commands import CommandSpec
from pytranscribe.cli.receipts import Outcome, base
from pytranscribe.errors import ExitCode
from pytranscribe.skill import default_targets, detected_targets, install

_TARGETS = "\n".join(
    f"  {path / 'pytranscribe'}  ({agent})" for agent, path in default_targets().items()
)

DESCRIPTION = f"""\
Install the Agent Skill that teaches coding agents how to use PyTranscribe. It is copied to
the skill folders of the agents found on this machine:

{_TARGETS}

Claude Code and Codex are included when ~/.claude or ~/.codex exists; ~/.agents/skills (read
by Gemini CLI and other tools following the Agent Skills standard) is always included.
Run it again after updating PyTranscribe; `pytranscribe doctor` tells when it is out of date."""

EPILOG = """\
examples:
  pytranscribe install-skill
  pytranscribe install-skill --all                      # also agents not found on this machine
  pytranscribe install-skill --target ~/my-agent/skills  # a custom skills folder"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--target",
        action="append",
        metavar="DIR",
        help="Skills folder to install into instead of the defaults (repeatable).",
    )
    parser.add_argument(
        "--all", action="store_true", help="Install for all known agents, even if not found."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show where it would be installed without copying."
    )


def run(args: argparse.Namespace) -> Outcome:
    if args.target:
        targets = [Path(t).expanduser() for t in args.target]
    else:
        found = default_targets() if args.all else detected_targets()
        targets = list(found.values())
    receipt = base("install-skill")
    receipt["installed"] = install(targets, dry_run=args.dry_run)
    return Outcome(receipt, ExitCode.OK)


COMMAND = CommandSpec(
    name="install-skill",
    help="Install the Agent Skill for Claude Code, Codex and Gemini CLI.",
    description=DESCRIPTION,
    epilog=EPILOG,
    add_arguments=add_arguments,
    run=run,
)

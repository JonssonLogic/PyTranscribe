"""One module per command. To add a command:

1. Create a module here defining ``COMMAND = CommandSpec(...)`` with ``add_arguments`` (argparse
   options, with complete help texts: agents read them) and ``run`` (returns an
   :class:`~pytranscribe.cli.receipts.Outcome`; never prints to stdout).
2. Add it to :func:`all_commands`.
3. Document it in the skill (``src/pytranscribe/skill/SKILL.md``) and add tests.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass

from pytranscribe.cli.receipts import Outcome


@dataclass(frozen=True)
class CommandSpec:
    """A command of the CLI.

    Attributes:
        name: Command word, e.g. ``"transcribe"``.
        help: One line for the command list in ``pytranscribe --help``.
        description: Text at the top of ``pytranscribe NAME --help``.
        epilog: Examples at the bottom of ``pytranscribe NAME --help``.
        add_arguments: Adds the command's options to its parser.
        run: Executes the command.
        hidden: Leave out of ``--help`` (internal commands).
        downloads: May use the network to download models. Every other command runs with
            network access to model hubs disabled (see :mod:`pytranscribe.offline`).
    """

    name: str
    help: str
    description: str
    epilog: str
    add_arguments: Callable[[argparse.ArgumentParser], None]
    run: Callable[[argparse.Namespace], Outcome]
    hidden: bool = False
    downloads: bool = False


def all_commands() -> list[CommandSpec]:
    """The commands, in the order they appear in ``--help``."""
    from pytranscribe.cli.commands import (
        doctor,
        install_skill,
        models,
        probe,
        status,
        transcribe,
        worker,
    )

    return [
        transcribe.COMMAND,
        status.COMMAND,
        probe.COMMAND,
        doctor.COMMAND,
        models.COMMAND,
        install_skill.COMMAND,
        worker.COMMAND,
    ]

"""``pytranscribe doctor``: check that everything needed is in place."""

from __future__ import annotations

import argparse
import sys

from pytranscribe.cli.commands import CommandSpec
from pytranscribe.cli.receipts import Outcome, base
from pytranscribe.doctor import FAIL, run_checks
from pytranscribe.errors import ExitCode

DESCRIPTION = """\
Check the environment: ffmpeg/ffprobe, the GPU and its CUDA libraries, free GPU memory,
downloaded models, disk space, the optional speaker-label setup, and the agent skill.
Each check is ok, warn (works, but slower or a feature is unavailable) or fail (cannot
transcribe). Every warn/fail comes with a hint on how to fix it."""

EPILOG = """\
examples:
  pytranscribe doctor
  pytranscribe doctor --deep    # also loads a model on the GPU (takes ~10-30 s)

exit codes: 0 no failures (warnings allowed) · 3 something essential is missing"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--deep",
        action="store_true",
        help="Also run a short inference on the GPU to prove it works.",
    )


def run(args: argparse.Namespace) -> Outcome:
    checks = run_checks(deep=args.deep)
    for check in checks:  # a readable summary for people; the receipt has the same data
        sys.stderr.write(f"{check.status:<4}  {check.name:<15} {check.detail}\n")
        if check.hint and check.status != "ok":
            sys.stderr.write(f"      {'':<15} hint: {check.hint}\n")
    failed = [check.name for check in checks if check.status == FAIL]
    receipt = base("doctor", ok=not failed)
    receipt["checks"] = [check.to_dict() for check in checks]
    if failed:
        receipt["error"] = {
            "code": "environment_incomplete",
            "message": f"Essential checks failed: {', '.join(failed)}.",
            "hint": "Follow the hints of the failed checks.",
        }
    return Outcome(receipt, ExitCode.ENVIRONMENT if failed else ExitCode.OK)


COMMAND = CommandSpec(
    name="doctor",
    help="Check ffmpeg, GPU, CUDA libraries, models, disk space and the agent skill.",
    description=DESCRIPTION,
    epilog=EPILOG,
    add_arguments=add_arguments,
    run=run,
)

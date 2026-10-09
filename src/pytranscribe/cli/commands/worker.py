"""``pytranscribe _worker JOB``: internal command run by background job processes."""

from __future__ import annotations

import argparse
import sys

from pytranscribe.cli.commands import CommandSpec
from pytranscribe.cli.receipts import Outcome, job_outcome
from pytranscribe.jobs import run_job


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("job", help="Job id.")


def run(args: argparse.Namespace) -> Outcome:
    # stdout/stderr of a worker go to the job log, so the receipt ends up there too.
    return job_outcome("_worker", run_job(args.job, stream=sys.stderr))


COMMAND = CommandSpec(
    name="_worker",
    help="internal: run a background job",
    description="Internal: runs a background job created by `transcribe --wait`.",
    epilog="",
    add_arguments=add_arguments,
    run=run,
    hidden=True,
)

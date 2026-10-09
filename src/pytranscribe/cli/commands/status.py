"""``pytranscribe status``: progress or result of a job, optionally waiting for it."""

from __future__ import annotations

import argparse

from pytranscribe.cli.commands import CommandSpec
from pytranscribe.cli.parser import non_negative_float, positive_int
from pytranscribe.cli.receipts import Outcome, base, job_outcome
from pytranscribe.errors import ExitCode, UsageError
from pytranscribe.jobs import JobStore, wait_for_job

DESCRIPTION = """\
Show the progress or result of a transcription job, or list recent jobs.

With --wait the command blocks until the job finishes or SECONDS pass, whichever comes first,
so an agent can wait for a long job in slices below its shell timeout. A job whose process
died is reported as "interrupted"; run the same transcribe command again to resume it."""

EPILOG = """\
examples:
  pytranscribe status                          # recent jobs, newest first
  pytranscribe status 20261009-172000-123ab     # one job, right now
  pytranscribe status 20261009-172000-123ab --wait 540
  pytranscribe status latest --wait 540        # the most recent job

exit codes: 0 done · 1 some recordings failed or job interrupted · 2 unknown job ·
            3 environment problem · 10 still running · 130 cancelled"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "job",
        nargs="?",
        metavar="JOB",
        help='Job id from a transcribe receipt, or "latest". Omit to list jobs.',
    )
    parser.add_argument(
        "--wait",
        type=non_negative_float,
        metavar="SECONDS",
        help="Wait up to SECONDS for the job to finish.",
    )
    parser.add_argument(
        "--limit", type=positive_int, default=20, metavar="N", help="Jobs to list (default: 20)."
    )


def run(args: argparse.Namespace) -> Outcome:
    store = JobStore()
    if args.job is None:
        receipt = base("status")
        receipt["jobs"] = store.list_recent(args.limit)
        return Outcome(receipt, ExitCode.OK)
    job_id = args.job
    if job_id == "latest":
        ids = store.job_ids()
        if not ids:
            raise UsageError("unknown_job", "There are no jobs yet.")
        job_id = ids[-1]
    status = wait_for_job(store, job_id, args.wait) if args.wait else store.refresh(job_id)
    return job_outcome("status", status)


COMMAND = CommandSpec(
    name="status",
    help="Show (and optionally wait for) a job, or list recent jobs.",
    description=DESCRIPTION,
    epilog=EPILOG,
    add_arguments=add_arguments,
    run=run,
)

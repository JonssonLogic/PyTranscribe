"""``pytranscribe transcribe``: transcribe recordings, in the foreground or as a background job."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from pytranscribe import config, model_store, speakers
from pytranscribe.cli.commands import CommandSpec
from pytranscribe.cli.parser import non_negative_float, positive_int
from pytranscribe.cli.receipts import Outcome, job_outcome
from pytranscribe.errors import UsageError
from pytranscribe.jobs import JobStore, run_job, start_background, wait_for_job
from pytranscribe.model_catalog import CATALOG
from pytranscribe.paths import discover_inputs, work_root
from pytranscribe.request import (
    DEVICE_CHOICES,
    LANGUAGE_CHOICES,
    QUALITY_CHOICES,
    STYLE_CHOICES,
    TranscribeRequest,
)
from pytranscribe.workdir import prune_work_dirs

DESCRIPTION = f"""\
Transcribe audio or video recordings (Swedish or English) into Markdown transcripts.

Each recording gets <name>.transcript.md (the transcript) and <name>.transcript.json (extra
detail) next to it. Recordings with an up-to-date transcript are skipped, so repeating a
command costs nothing; an interrupted run resumes where it stopped. A transcript that was
edited after it was written is never overwritten without --force.

A file named {config.GLOSSARY_FILENAME} next to the recordings (one term per line) is used
as glossary automatically."""

EPILOG = """\
examples:
  pytranscribe transcribe "Föreläsning 3.mp4"
  pytranscribe transcribe lectures/ --recursive
  pytranscribe transcribe talk.m4a --language en --terms "Bayes, posterior"
  pytranscribe transcribe seminar.mp4 --speakers --num-speakers 3

long recordings (agents): run as a background job and wait in slices below your shell timeout
  pytranscribe transcribe lecture.mp4 --wait 540   # returns within 9 minutes, done or not
  pytranscribe status JOB --wait 540               # repeat until "state" is "done"

exit codes: 0 done/skipped · 1 some recordings failed · 2 invalid usage ·
            3 environment problem · 10 still running (see "next") · 130 cancelled"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "paths",
        nargs="+",
        metavar="PATH",
        help='Recordings, folders, or glob patterns such as "lectures/*.mp4".',
    )
    parser.add_argument(
        "--language",
        choices=LANGUAGE_CHOICES,
        default="auto",
        help="Language of the recordings; auto detects Swedish or English per recording (default: auto).",
    )
    parser.add_argument(
        "--style",
        choices=STYLE_CHOICES,
        default="standard",
        help="Swedish style: standard (clean, faithful) or strict (verbatim: keeps spoken words "
        "such as 'ju' and repetitions; opt-in, see `pytranscribe models --help`) "
        "(default: standard).",
    )
    parser.add_argument(
        "--quality",
        choices=QUALITY_CHOICES,
        default="auto",
        help="auto: best model that fits in free GPU memory; best: always KB-Whisper large; "
        "fast: KB-Whisper medium, batched (about 3x faster, slightly less accurate) (default: auto).",
    )
    parser.add_argument(
        "--device",
        choices=DEVICE_CHOICES,
        default="auto",
        help="auto: GPU when usable, else CPU; cuda: fail if the GPU is unusable (default: auto).",
    )
    parser.add_argument(
        "--glossary",
        metavar="FILE",
        help="UTF-8 text file with domain terms (names, jargon), one per line; '#' starts a comment.",
    )
    parser.add_argument(
        "--terms",
        metavar="TEXT",
        help='Comma-separated domain terms, e.g. "Bayes, p-värde, ANOVA".',
    )

    speakers = parser.add_argument_group(
        "speaker labels (optional extra; see `pytranscribe doctor`)"
    )
    speakers.add_argument(
        "--speakers",
        action="store_true",
        help="Label who speaks: **Speaker 1:**, **Speaker 2:**, ...",
    )
    speakers.add_argument(
        "--num-speakers",
        type=positive_int,
        metavar="N",
        help="Exact number of speakers (implies --speakers).",
    )
    speakers.add_argument(
        "--min-speakers",
        type=positive_int,
        metavar="N",
        help="At least N speakers (implies --speakers).",
    )
    speakers.add_argument(
        "--max-speakers",
        type=positive_int,
        metavar="N",
        help="At most N speakers (implies --speakers).",
    )

    output = parser.add_argument_group("output and execution")
    output.add_argument(
        "--out",
        metavar="DIR",
        help="Write transcripts below DIR (mirroring sub-folders) instead of next to the recordings.",
    )
    output.add_argument(
        "--recursive", action="store_true", help="Include sub-folders of the folders given."
    )
    output.add_argument(
        "--force",
        action="store_true",
        help="Transcribe again even if an up-to-date transcript exists; also overwrites edited transcripts.",
    )
    output.add_argument(
        "--words", action="store_true", help="Include per-word timestamps in the JSON companion."
    )
    output.add_argument(
        "--wait",
        type=non_negative_float,
        metavar="SECONDS",
        help="Run as a background job and return when it finishes or after SECONDS (0 = at once). "
        "Continue with `pytranscribe status JOB --wait SECONDS`.",
    )
    output.add_argument("--quiet", action="store_true", help="No progress output on stderr.")


def run(args: argparse.Namespace) -> Outcome:
    request = TranscribeRequest(
        language=args.language,
        style=args.style,
        quality=args.quality,
        device=args.device,
        glossary_file=str(Path(args.glossary).expanduser().resolve()) if args.glossary else None,
        terms=args.terms,
        speakers=args.speakers,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
        words=args.words,
        out_dir=str(Path(args.out).expanduser().resolve()) if args.out else None,
        recursive=args.recursive,
        force=args.force,
    )
    if request.glossary_file and not Path(request.glossary_file).is_file():
        raise UsageError(
            "glossary_not_found",
            f"Glossary file not found: {args.glossary}",
            hint="Check the path given to --glossary.",
        )
    inputs, missing = discover_inputs(args.paths, request.recursive)
    if not inputs and not missing:
        raise UsageError(
            "no_inputs",
            "No audio or video files found in the given folders.",
            hint="Name the files directly, or add --recursive to search sub-folders.",
        )
    if request.speakers:
        speakers.check_ready()  # fail now, not after a long transcription
    if request.style == "strict" and request.language != "en":
        model_store.require_installed(CATALOG["kb-large-strict"])  # opt-in model

    store = JobStore()
    store.prune()
    prune_work_dirs(work_root())
    mode = "foreground" if args.wait is None else "background"
    spec = store.create(request, inputs, missing, mode=mode)
    if args.wait is None:
        status = run_job(spec.id, store=store, stream=sys.stderr, quiet=args.quiet)
    else:
        start_background(store, spec.id)
        status = wait_for_job(store, spec.id, args.wait)
    return job_outcome("transcribe", status)


COMMAND = CommandSpec(
    name="transcribe",
    help="Transcribe recordings into Markdown (and JSON) transcripts.",
    description=DESCRIPTION,
    epilog=EPILOG,
    add_arguments=add_arguments,
    run=run,
)

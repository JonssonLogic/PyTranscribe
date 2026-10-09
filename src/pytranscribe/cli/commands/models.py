"""``pytranscribe models``: list and download models."""

from __future__ import annotations

import argparse
import logging

from pytranscribe.cli.commands import CommandSpec
from pytranscribe.cli.receipts import Outcome, base
from pytranscribe.errors import ExitCode, PyTranscribeError
from pytranscribe.model_catalog import CATALOG, DEFAULT_DOWNLOADS
from pytranscribe.model_store import download, model_status, resolve_names

log = logging.getLogger(__name__)

_NAMES = "\n".join(
    f"  {spec.key:<17} {spec.download_gb:>4} GB  {spec.description}" for spec in CATALOG.values()
)

DESCRIPTION = f"""\
List the models PyTranscribe uses, or download them. This is the only command that uses the
network: transcription reads models from the local cache only and never downloads.
Without names, `download` fetches {", ".join(DEFAULT_DOWNLOADS)} (about 6 GB), kept in the
Hugging Face cache.

models:
{_NAMES}"""

EPILOG = """\
examples:
  pytranscribe models list
  pytranscribe models download
  pytranscribe models download kb-large-strict
  pytranscribe models download speakers   # needs a Hugging Face token, see `pytranscribe doctor`"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "action",
        choices=("list", "download"),
        help="list: show models and whether they are downloaded; download: fetch them.",
    )
    parser.add_argument(
        "names", nargs="*", metavar="NAME", help="Models to download (default: the standard set)."
    )


def run(args: argparse.Namespace) -> Outcome:
    if args.action == "list":
        receipt = base("models")
        receipt["models"] = [model_status(spec).to_dict() for spec in CATALOG.values()]
        return Outcome(receipt, ExitCode.OK)

    specs = resolve_names(args.names) if args.names else [CATALOG[key] for key in DEFAULT_DOWNLOADS]
    entries, failures = [], 0
    for spec in specs:
        log.info("Downloading %s (%s, about %.1f GB)...", spec.key, spec.repo_id, spec.download_gb)
        try:
            entry = download(spec).to_dict()
            entry["error"] = None
        except PyTranscribeError as error:
            failures += 1
            entry = model_status(spec).to_dict()
            entry["error"] = error.to_dict()
        entries.append(entry)
    receipt = base("models", ok=failures == 0)
    receipt["models"] = entries
    if failures:
        receipt["error"] = {
            "code": "download_failed",
            "message": f"{failures} model(s) could not be downloaded.",
            "hint": "See the error of each model in 'models'.",
        }
    return Outcome(receipt, ExitCode.ENVIRONMENT if failures else ExitCode.OK)


COMMAND = CommandSpec(
    name="models",
    help="List or download models (for offline use).",
    description=DESCRIPTION,
    epilog=EPILOG,
    add_arguments=add_arguments,
    run=run,
    downloads=True,  # the only command that uses the network
)

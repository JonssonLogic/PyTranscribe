"""``pytranscribe probe``: inspect recordings without transcribing them."""

from __future__ import annotations

import argparse
from typing import Any

from pytranscribe import estimate, gpu, media
from pytranscribe.cli.commands import CommandSpec
from pytranscribe.cli.receipts import Outcome, base
from pytranscribe.errors import ExitCode, PyTranscribeError
from pytranscribe.fingerprint import inspect_existing, source_fingerprint
from pytranscribe.model_catalog import DeviceInfo, choose_model
from pytranscribe.paths import discover_inputs, output_paths

DESCRIPTION = """\
Inspect recordings without transcribing them: duration, audio streams, whether a transcript
already exists (and whether the recording changed since), and the expected processing time
for Swedish and English on this machine. Loads no models, so it is fast."""

EPILOG = """\
examples:
  pytranscribe probe lecture.mp4
  pytranscribe probe lectures/ --recursive"""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "paths", nargs="+", metavar="PATH", help="Recordings, folders or glob patterns."
    )
    parser.add_argument(
        "--recursive", action="store_true", help="Include sub-folders of the folders given."
    )


def run(args: argparse.Namespace) -> Outcome:
    inputs, missing = discover_inputs(args.paths, args.recursive)
    device = gpu.device_info()
    files: list[dict[str, Any]] = []
    problems = len(missing)
    for item in inputs:
        entry: dict[str, Any] = {"source": str(item.path)}
        try:
            info = media.probe(item.path)
            entry.update(info.to_dict())
            outputs = output_paths(item)
            existing = inspect_existing(outputs, source_fingerprint(item.path), None)
            entry["transcript"] = {
                "markdown": str(outputs.markdown) if outputs.markdown.exists() else None,
                "json": str(outputs.json) if outputs.json.exists() else None,
                "source_unchanged": existing.source_unchanged,
                "edited": existing.edited,
                "settings": existing.settings,
            }
            entry["estimate"] = {
                lang: _estimate(info.duration_s, lang, device) for lang in ("sv", "en")
            }
            entry["error"] = None
        except PyTranscribeError as error:
            entry["error"] = error.to_dict()
            problems += 1
        files.append(entry)
    receipt = base("probe", ok=problems == 0)
    receipt["files"] = files
    receipt["missing"] = missing
    return Outcome(receipt, ExitCode.OK if problems == 0 else ExitCode.FILE_FAILURES)


def _estimate(duration_s: float, language: str, device: DeviceInfo) -> dict[str, Any]:
    choice = choose_model(language, "standard", "auto", "auto", device)
    return {
        "model": choice.spec.key,
        "device": choice.device,
        "seconds": estimate.estimate_seconds(duration_s, choice.spec.key, choice.device),
    }


COMMAND = CommandSpec(
    name="probe",
    help="Inspect recordings: duration, streams, existing transcripts, time estimate.",
    description=DESCRIPTION,
    epilog=EPILOG,
    add_arguments=add_arguments,
    run=run,
)

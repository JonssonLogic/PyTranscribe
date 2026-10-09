"""Keeping PyTranscribe offline: no network traffic while transcribing.

Nothing about a recording ever leaves the machine. Two kinds of traffic are also prevented:

* **Model downloads.** For every command except ``pytranscribe models download``, the Hugging
  Face libraries run in offline mode (``HF_HUB_OFFLINE=1``): models are read from the local
  cache only, and a missing model is an error that names the download command. Downloading is
  thus always an explicit, separate step.
* **Telemetry.** pyannote.audio 4 reports usage (audio duration, speaker counts) to
  ``otel.pyannote.ai`` by default, and Hugging Face Hub has optional telemetry. Both are switched
  off for every command, downloads included.

The libraries read these variables when they are imported, so :func:`apply` runs in the CLI
before any command (and therefore before any of them is imported). Background workers inherit
the settings from the process that starts them, and apply them again themselves.
"""

from __future__ import annotations

import os

#: Opt-outs for telemetry, applied to every command.
TELEMETRY_OFF = {
    # pyannote.audio 4: OpenTelemetry spans sent to otel.pyannote.ai when models load and run.
    "PYANNOTE_METRICS_ENABLED": "false",
    # Hugging Face Hub usage telemetry.
    "HF_HUB_DISABLE_TELEMETRY": "1",
    # Generic opt-out honoured by several libraries.
    "DO_NOT_TRACK": "1",
}

#: No Hugging Face network access at all: models come from the local cache only.
NETWORK_OFF = {"HF_HUB_OFFLINE": "1"}


def apply(*, allow_downloads: bool = False) -> None:
    """Switch telemetry off and, unless downloads are allowed, all model-hub network access.

    Args:
        allow_downloads: True only for ``pytranscribe models download``, the one command that
            fetches models from Hugging Face.
    """
    os.environ.update(TELEMETRY_OFF)
    if not allow_downloads:
        os.environ.update(NETWORK_OFF)


def network_disabled() -> bool:
    """True when model-hub network access is off in this process."""
    return os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}


def telemetry_disabled() -> bool:
    """True when all known telemetry is off in this process."""
    return all(os.environ.get(key) == value for key, value in TELEMETRY_OFF.items())

"""Central defaults and tunable constants.

Every value a future change might want to tune lives here, with a note on where it comes
from. Other modules import these names instead of hard-coding numbers, so the behaviour of
the tool can be read and adjusted in one place. Model-specific numbers (sizes, GPU memory
needs) live next to the model definitions in :mod:`pytranscribe.model_catalog`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

#: Whisper-family models expect 16 kHz mono audio.
SAMPLE_RATE = 16_000

# --- Languages ------------------------------------------------------------------------------

#: Languages the tool routes between. Detection is restricted to these, which also keeps
#: Swedish from being mistaken for Norwegian or Danish.
SUPPORTED_LANGUAGES: tuple[str, ...] = ("sv", "en")

#: Number of speech windows sampled across a recording for language detection
#: (Whisper's own detection only looks at the first 30 s, often silence in a lecture).
LANGUAGE_DETECTION_WINDOWS = 5
LANGUAGE_WINDOW_SECONDS = 30.0
#: Below this averaged probability the transcript is marked ``language_uncertain``.
LANGUAGE_CONFIDENCE_THRESHOLD = 0.80

# --- Work units (checkpointing) -------------------------------------------------------------

#: Recordings are transcribed in units of about this length, cut at pauses. Each finished
#: unit is checkpointed, so an interrupted job loses at most one unit of work.
WORK_UNIT_TARGET_SECONDS = 600.0
#: Hard upper bound for a unit when no pause is found (the cut then falls inside speech).
WORK_UNIT_MAX_SECONDS = 900.0


# --- Decoding ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class DecodingDefaults:
    """Whisper decoding settings shared by all models, using faster-whisper's names."""

    beam_size: int = 5
    #: Temperature fallback: decode again at higher temperature when a window fails the
    #: compression-ratio or log-probability checks below.
    temperature: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
    compression_ratio_threshold: float = 2.4
    log_prob_threshold: float = -1.0
    no_speech_threshold: float = 0.6
    #: KBLab recommends ``False`` against hallucinations. It also makes work units
    #: independent of each other, so cutting a recording into units costs no accuracy.
    condition_on_previous_text: bool = False


DECODING = DecodingDefaults()


# --- Quality flags ------------------------------------------------------------------------


@dataclass(frozen=True)
class QualityThresholds:
    """Limits used by :mod:`pytranscribe.quality` to flag doubtful segments."""

    #: Average token log-probability below this is flagged ``low_confidence``.
    low_confidence_logprob: float = -1.0
    #: gzip compression ratio above this means repetitive text (Whisper's own threshold).
    repetition_compression_ratio: float = 2.4
    #: The same sentence this many times in a row is flagged ``repetition``.
    repeated_segments: int = 3
    #: The same 1-4 word phrase this many times in a row inside one segment is flagged.
    repeated_phrase: int = 5
    #: Text produced although the model thought there was no speech.
    hallucination_no_speech_prob: float = 0.6


QUALITY = QualityThresholds()


# --- Paragraphs ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ParagraphRules:
    """When :mod:`pytranscribe.paragraphs` starts a new paragraph."""

    #: A pause at least this long starts a new paragraph.
    pause_seconds: float = 2.0
    #: After this long, break at the next sentence end.
    soft_max_seconds: float = 60.0
    #: Never let a paragraph grow beyond this.
    max_seconds: float = 90.0


PARAGRAPHS = ParagraphRules()

# --- Glossary -----------------------------------------------------------------------------

#: A file with this name in a recording's folder is used as glossary automatically.
GLOSSARY_FILENAME = "pytranscribe-glossary.txt"
#: faster-whisper truncates hotwords at 223 tokens (half of Whisper's 448-token context);
#: staying a little below leaves room for the prompt markers.
GLOSSARY_MAX_TOKENS = 200

# --- Jobs ---------------------------------------------------------------------------------

#: Minimum time between two status-file writes while a job runs.
STATUS_WRITE_INTERVAL_SECONDS = 2.0
#: How often ``--wait`` and queued jobs poll.
WAIT_POLL_SECONDS = 1.0
#: A running job whose heartbeat is older than this and whose process is gone is
#: reported as ``interrupted``.
HEARTBEAT_STALE_SECONDS = 120.0
#: Old job folders and abandoned work folders are deleted after these many days.
JOB_RETENTION_DAYS = 14
WORK_RETENTION_DAYS = 7

# --- Environment checks -------------------------------------------------------------------

#: ``doctor`` warns when less disk space than this is free.
DISK_WARN_GB = 5.0

# --- Output formats -------------------------------------------------------------------------

#: Version of the Markdown format contract (SPEC.md section 5.2). Bump on breaking changes.
MARKDOWN_FORMAT = "pytranscribe-md/1"
#: Version of the JSON companion schema (SPEC.md section 5.3). Bump on breaking changes.
JSON_SCHEMA = "pytranscribe.transcript/1"
#: Infix that keeps transcripts from overwriting the user's own ``<name>.md`` notes.
TRANSCRIPT_SUFFIX = ".transcript"

# --- Environment variables ----------------------------------------------------------------

#: Overrides the per-user app folder (jobs, work files, history). Used by the tests.
ENV_HOME = "PYTRANSCRIBE_HOME"
#: ``1`` forbids model downloads; missing models then fail with ``model_missing``.
ENV_OFFLINE = "PYTRANSCRIBE_OFFLINE"


def offline_mode() -> bool:
    """Return True when model downloads are disabled via ``PYTRANSCRIBE_OFFLINE``."""
    return os.environ.get(ENV_OFFLINE, "").strip().lower() in {"1", "true", "yes"}

"""Deciding the language of a recording (SPEC.md section 3.4).

Whisper normally judges the language from the first 30 seconds, which in a lecture is often
silence or chatter. Instead, five 30-second windows are taken from the speech spread across
the whole recording. Each window's probabilities are restricted to the supported languages
(Swedish and English), renormalised and averaged. A result below the confidence threshold
is still used, but marked uncertain, so the agent can re-run with ``--language``.

The window choice and the averaging are pure functions; :func:`detect_language` connects
them to a model.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from pytranscribe import config
from pytranscribe.transcript import LanguageDecision
from pytranscribe.vad import SpeechRegion

#: Returns all language probabilities for one window of 16 kHz audio.
ProbabilityFunction = Callable[[np.ndarray], dict[str, float]]


def choose_windows(
    speech: Sequence[SpeechRegion],
    duration: float,
    count: int = config.LANGUAGE_DETECTION_WINDOWS,
    window: float = config.LANGUAGE_WINDOW_SECONDS,
) -> list[tuple[float, float]]:
    """Pick up to ``count`` windows centred on evenly spread points of the speech.

    The points sit at 10 %, 30 %, 50 %, 70 % and 90 % of the *speech* time (not of the
    recording), so long silent stretches do not attract windows.

    Returns:
        ``(start, end)`` pairs in seconds, without duplicates.
    """
    total = sum(region.duration for region in speech)
    if total <= 0 or duration <= 0:
        return []
    windows: list[tuple[float, float]] = []
    for i in range(count):
        target = total * (i + 0.5) / count
        point = _time_at_speech_offset(speech, target)
        start = min(max(0.0, point - window / 2), max(0.0, duration - window))
        span = (round(start, 3), round(min(duration, start + window), 3))
        if span not in windows:
            windows.append(span)
    return windows


def _time_at_speech_offset(speech: Sequence[SpeechRegion], offset: float) -> float:
    """Map "``offset`` seconds into the speech" to a position in the recording."""
    elapsed = 0.0
    for region in speech:
        if elapsed + region.duration >= offset:
            return region.start + (offset - elapsed)
        elapsed += region.duration
    return speech[-1].end


def aggregate(
    window_probabilities: Sequence[dict[str, float]],
    candidates: Sequence[str] = config.SUPPORTED_LANGUAGES,
) -> tuple[str | None, float | None, list[dict[str, float]]]:
    """Restrict each window to ``candidates``, renormalise, and average across windows.

    Returns:
        ``(language, probability, per_window)``: the winner and its averaged probability
        (None if no window had any probability mass on the candidates), plus the
        renormalised probabilities per window.
    """
    per_window: list[dict[str, float]] = []
    for probabilities in window_probabilities:
        restricted = {lang: max(0.0, probabilities.get(lang, 0.0)) for lang in candidates}
        mass = sum(restricted.values())
        if mass > 0:
            per_window.append({lang: value / mass for lang, value in restricted.items()})
    if not per_window:
        return None, None, []
    averaged = {lang: sum(w[lang] for w in per_window) / len(per_window) for lang in candidates}
    language = max(averaged, key=lambda lang: averaged[lang])
    return language, averaged[language], per_window


def detect_language(
    audio: np.ndarray,
    speech: Sequence[SpeechRegion],
    duration: float,
    probabilities: ProbabilityFunction,
    threshold: float = config.LANGUAGE_CONFIDENCE_THRESHOLD,
) -> LanguageDecision:
    """Detect the language of a recording.

    Args:
        audio: The whole recording, 16 kHz mono.
        speech: Speech regions from :func:`pytranscribe.vad.detect_speech`.
        duration: Length of the recording in seconds.
        probabilities: Model call returning language probabilities for one window.
        threshold: Minimum averaged probability for a confident decision.
    """
    windows = choose_windows(speech, duration)
    if not windows:
        return LanguageDecision(language=None, source="none")
    raw = []
    for start, end in windows:
        chunk = np.asarray(
            audio[int(start * config.SAMPLE_RATE) : int(end * config.SAMPLE_RATE)], dtype=np.float32
        )
        raw.append(probabilities(chunk))
    language, probability, per_window = aggregate(raw)
    if language is None:
        # The model put no weight on Swedish or English; fall back to the first language.
        language, probability = config.SUPPORTED_LANGUAGES[0], 0.0
    details = [
        {"start": start, "end": end, "probabilities": {k: round(v, 4) for k, v in probs.items()}}
        for (start, end), probs in zip(windows, per_window, strict=False)
    ]
    return LanguageDecision(
        language=language,
        source="detected",
        probability=round(probability or 0.0, 4),
        uncertain=(probability or 0.0) < threshold,
        windows=details,
    )

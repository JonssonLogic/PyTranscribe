"""What the user asked for: the validated options of one ``transcribe`` command."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from typing import Any

from pytranscribe.errors import UsageError

LANGUAGE_CHOICES = ("auto", "sv", "en")
STYLE_CHOICES = ("standard", "strict")
QUALITY_CHOICES = ("auto", "best", "fast")
DEVICE_CHOICES = ("auto", "cuda", "cpu")


@dataclass(frozen=True)
class TranscribeRequest:
    """Options of one ``transcribe`` command (SPEC.md section 4.1), validated on creation.

    A speaker count (``num_speakers``, ``min_speakers``, ``max_speakers``) switches speaker
    labelling on, so ``--num-speakers 2`` alone is enough.

    Raises:
        UsageError: An option has an invalid value or options conflict.
    """

    language: str = "auto"
    style: str = "standard"
    quality: str = "auto"
    device: str = "auto"
    glossary_file: str | None = None
    terms: str | None = None
    speakers: bool = False
    num_speakers: int | None = None
    min_speakers: int | None = None
    max_speakers: int | None = None
    words: bool = False
    out_dir: str | None = None
    recursive: bool = False
    force: bool = False

    def __post_init__(self) -> None:
        _check_choice("language", self.language, LANGUAGE_CHOICES)
        _check_choice("style", self.style, STYLE_CHOICES)
        _check_choice("quality", self.quality, QUALITY_CHOICES)
        _check_choice("device", self.device, DEVICE_CHOICES)
        counts = {
            "num-speakers": self.num_speakers,
            "min-speakers": self.min_speakers,
            "max-speakers": self.max_speakers,
        }
        for flag, value in counts.items():
            if value is not None and value < 1:
                raise UsageError("invalid_option", f"--{flag} must be at least 1.")
        if self.num_speakers is not None and (
            self.min_speakers is not None or self.max_speakers is not None
        ):
            raise UsageError(
                "invalid_option",
                "Use either --num-speakers or --min-speakers/--max-speakers, not both.",
            )
        if (
            self.min_speakers is not None
            and self.max_speakers is not None
            and self.min_speakers > self.max_speakers
        ):
            raise UsageError("invalid_option", "--min-speakers is larger than --max-speakers.")
        if any(value is not None for value in counts.values()) and not self.speakers:
            object.__setattr__(self, "speakers", True)  # frozen dataclass

    def output_settings(self) -> dict[str, Any]:
        """The options that change the transcript content.

        Used for the "is the existing transcript up to date?" check. Device, output folder
        and similar options are left out on purpose: they do not change what is said.
        """
        return {
            "language": self.language,
            "style": self.style,
            "quality": self.quality,
            "speakers": self.speakers,
            "num_speakers": self.num_speakers,
            "min_speakers": self.min_speakers,
            "max_speakers": self.max_speakers,
            "words": self.words,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TranscribeRequest:
        known = {f.name for f in fields(cls)}
        return cls(**{key: value for key, value in data.items() if key in known})


def _check_choice(name: str, value: str, choices: tuple[str, ...]) -> None:
    if value not in choices:
        raise UsageError(
            "invalid_option",
            f"--{name} must be one of {', '.join(choices)} (got {value!r}).",
        )

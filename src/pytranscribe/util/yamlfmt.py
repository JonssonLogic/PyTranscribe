"""Minimal YAML emitter for the Markdown front matter.

The front matter only holds flat key/value pairs with scalar or short-list values, so a
full YAML library is not needed at runtime. Strings are written plain when that is
unambiguous (``title: Föreläsning 3``) and double-quoted otherwise. Quoting errs on the
safe side: YAML 1.1 parsers such as PyYAML read ``01:32:10`` as the number 5530 and
``yes`` as a boolean, so anything that could be read as a non-string gets quotes. A
JSON-encoded string is a valid YAML double-quoted scalar, which keeps the quoting simple.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

# Characters that have a special meaning at the start of a plain YAML scalar.
_INDICATORS = frozenset("-?:,[]{}#&*!|>'\"%@`")
# Words that YAML 1.1/1.2 read as booleans or null.
_SPECIAL_WORDS = frozenset({"true", "false", "yes", "no", "on", "off", "y", "n", "null", "~"})
# Numbers, including YAML 1.1 base-60 (01:32:10), hex/octal/binary, inf and nan.
_NUMBER_LIKE = re.compile(
    r"^[-+]?(\.?[0-9][0-9_]*)([.:][0-9_]*)*([eE][-+]?[0-9]+)?$"
    r"|^[-+]?0[xob][0-9a-fA-F_]+$"
    r"|^[-+]?\.(inf|nan)$",
    re.IGNORECASE,
)
# Dates and timestamps (YAML reads them as date/datetime objects).
_DATE_LIKE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}")


@dataclass(frozen=True)
class Raw:
    """A value emitted verbatim. The caller guarantees it is valid YAML.

    Used for the ``transcribed`` timestamp, which is meant to be a YAML timestamp.
    """

    text: str


def needs_quotes(text: str, *, in_flow: bool = False) -> bool:
    """Return True if ``text`` must be quoted to be read back as the same string.

    Args:
        text: The string value.
        in_flow: The value sits inside a ``[...]`` list, where ``,[]{}`` are special too.
    """
    if not text or text != text.strip():
        return True
    if text[0] in _INDICATORS:
        return True
    if ": " in text or " #" in text or text.endswith(":"):
        return True
    if any(ord(ch) < 32 or ch in "\x7f\u0085  ﻿" for ch in text):
        return True
    if text.lower() in _SPECIAL_WORDS:
        return True
    if _NUMBER_LIKE.match(text) or _DATE_LIKE.match(text):
        return True
    return in_flow and any(ch in text for ch in ",[]{}")


def scalar(value: object, *, in_flow: bool = False) -> str:
    """Render one value as YAML: null, booleans, numbers, strings, or a flow list."""
    if isinstance(value, Raw):
        return value.text
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return "null"
        return repr(round(value, 4))
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(scalar(item, in_flow=True) for item in value) + "]"
    text = str(value)
    return json.dumps(text, ensure_ascii=False) if needs_quotes(text, in_flow=in_flow) else text


def front_matter(pairs: Iterable[tuple[str, object]]) -> str:
    """Render ``key: value`` pairs between ``---`` lines, keeping the given key order."""
    lines = ["---"]
    lines.extend(f"{key}: {scalar(value)}" for key, value in pairs)
    lines.append("---")
    return "\n".join(lines) + "\n"

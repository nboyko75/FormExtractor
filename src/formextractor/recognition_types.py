"""Recognition area types and the character sets for constrained fields."""

import re
from typing import Literal

AreaKind = Literal["text", "text_with_digits", "number", "date", "table", "integer"]
AREA_KINDS = ("text", "text_with_digits", "number", "date", "table", "integer")
AreaSourceType = Literal["handwritten", "printed", "all"]
AREA_SOURCE_TYPES = ("handwritten", "printed", "all")
AREA_FORMATS = {
    "integer": "[0-9]+",
    "text_with_digits": "*",
    "text": "[^0-9]+",
    "number": "[-]?[0-9]+([.,][0-9]+)?",
    "date": r"^(0?[1-9]|[12][0-9]|3[01])[\.\/](0?[1-9]|1[0-2])[\.\/]([0-9]{4}|[0-9]{2})$",
    "table": "*",
}


def validate_area_format(pattern: str) -> str:
    if not pattern:
        raise ValueError("Format must not be empty; use * for unrestricted text")
    if pattern != "*":
        try:
            re.compile(pattern)
        except re.error as exc:
            raise ValueError(f"Invalid format regular expression: {exc}") from exc
    return pattern


AREA_CHARACTERS = {
    "number": "0123456789.,+- ",
    "date": "0123456789./- ",
}

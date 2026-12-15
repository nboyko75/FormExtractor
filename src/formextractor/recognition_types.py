"""Recognition area types and the character sets for constrained fields."""

from typing import Literal

AreaKind = Literal["text", "text_with_digits", "number", "date", "table"]
AREA_KINDS = ("text", "text_with_digits", "number", "date", "table")
AreaSourceType = Literal["handwritten", "printed", "all"]
AREA_SOURCE_TYPES = ("handwritten", "printed", "all")
AREA_CHARACTERS = {
    "number": "0123456789.,+- ",
    "date": "0123456789./- ",
}

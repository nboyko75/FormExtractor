"""Conservative, format-guided repair of visually similar OCR characters."""

import re
from itertools import product
from math import prod

from .errors import ExtractionError
from .recognition_types import AREA_FORMATS, validate_area_format

_GROUPS = ("0OoОо", "1Il|Іі", "2Zz", "5Ss", "6G", "8BВ", ".,/-", "-−–—")
_ALTERNATIVES = {
    char: tuple(dict.fromkeys(other for group in _GROUPS if char in group for other in group
                             if other != char))
    for group in _GROUPS for char in group
}


def fit_field_format(value: str, pattern: str) -> str | None:
    """Return the unique closest matching reading, never inventing missing digits."""
    validate_area_format(pattern)
    if pattern == "*" or re.fullmatch(pattern, value):
        return value
    matches = {}
    alphabet = {
        AREA_FORMATS["integer"]: "0123456789",
        AREA_FORMATS["number"]: "0123456789.,-",
        AREA_FORMATS["date"]: "0123456789.",
    }.get(pattern)
    for source, whitespace_cost in ((value, 0), (re.sub(r"\s+", "", value), 1)):
        choices = [(char, *(other for other in _ALTERNATIVES.get(char, ())
                            if alphabet is None or other in alphabet)) for char in source]
        # Bound correction work; never choose from an incompletely searched set.
        if prod(map(len, choices)) > 4096:
            raise ExtractionError("Too many possible format corrections; review the value")
        for characters in product(*choices):
            candidate = "".join(characters)
            if re.fullmatch(pattern, candidate):
                cost = whitespace_cost + sum(a != b for a, b in zip(source, candidate, strict=True))
                matches[candidate] = min(cost, matches.get(candidate, cost))
    if not matches:
        return None
    minimum = min(matches.values())
    best = [candidate for candidate, cost in matches.items() if cost == minimum]
    if len(best) != 1:
        raise ExtractionError(f"Ambiguous format correction for {value!r}; review the value")
    return best[0]

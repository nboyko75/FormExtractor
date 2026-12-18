"""Conservative, format-guided repair of visually similar OCR characters."""

import re
from itertools import product
from math import prod

try:
    from re import _parser as regex_parser
except ImportError:  # Python 3.10
    import sre_parse as regex_parser

from .errors import ExtractionError
from .recognition_types import AREA_FORMATS, validate_area_format

_GROUPS = (
    "0OoОо", "1Il|Іі", "2Zz", "3Зз", "5Ss", "6G", "8BВ", ".,/-", "-−–—",
    "AА", "aа", "CС", "cс", "EЕ", "eе", "HН", "KК", "kк", "MМ",
    "PР", "pр", "TТ", "XХхx×", "YУ", "yу",
)
_ALTERNATIVES = {
    char: tuple(dict.fromkeys(other for group in _GROUPS if char in group for other in group
                             if other != char))
    for group in _GROUPS for char in group
}
# Handwritten multiplication signs can look like a plus, seven or Cyrillic У.
# These are one-way repairs to an explicit format separator, never to digits.
_SEPARATORS = {char: "хx×Х" for char in "+7УуYy"}


def _format_alphabet(pattern):
    """Collect allowed characters, abstaining for open-ended regex constructs."""
    def collect(tokens):
        alphabet = set()
        for op, arg in tokens:
            name = str(op)
            if name == "LITERAL":
                alphabet.add(chr(arg))
            elif name == "RANGE" and arg[1] - arg[0] <= 256:
                alphabet.update(map(chr, range(arg[0], arg[1] + 1)))
            elif name == "IN":
                alphabet.update(collect(arg))
            elif name == "CATEGORY" and str(arg) in (
                "CATEGORY_DIGIT", "CATEGORY_SPACE", "CATEGORY_WORD",
            ):
                category = {"CATEGORY_DIGIT": r"\d", "CATEGORY_SPACE": r"\s",
                            "CATEGORY_WORD": r"\w"}[str(arg)]
                alphabet.update(char for char in _ALTERNATIVES if re.fullmatch(category, char))
            elif name == "SUBPATTERN":
                alphabet.update(collect(arg[-1]))
            elif name == "BRANCH":
                for branch in arg[1]:
                    alphabet.update(collect(branch))
            elif name in ("MAX_REPEAT", "MIN_REPEAT", "POSSESSIVE_REPEAT"):
                alphabet.update(collect(arg[2]))
            elif name != "AT":
                # Negations, backreferences and lookarounds may allow
                # characters outside a finite alphabet. Do not prune those.
                raise ValueError
        return alphabet

    try:
        return collect(regex_parser.parse(pattern))
    except ValueError:
        return None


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
    if alphabet is None:
        alphabet = _format_alphabet(pattern)
    # Treat whitespace runs independently: a format can require the space after
    # a product name while disallowing spaces around its dimensions.
    source = re.sub(r"\s+", " ", value)
    choices = []
    for char in source:
        alternatives = list(_ALTERNATIVES.get(char, ()))
        if alphabet is not None:
            alternatives.extend(other for other in _SEPARATORS.get(char, ()) if other in alphabet)
        choices.append(tuple(dict.fromkeys((
            char, *(other for other in alternatives if alphabet is None or other in alphabet),
            *(("",) if char.isspace() else ()),
        ))))
    # Bound correction work; never choose from an incompletely searched set.
    if prod(map(len, choices)) > 4096:
        raise ExtractionError("Too many possible format corrections; review the value")
    for characters in product(*choices):
        candidate = "".join(characters)
        if re.fullmatch(pattern, candidate):
            cost = sum(a != b for a, b in zip(source, characters, strict=True))
            matches[candidate] = min(cost, matches.get(candidate, cost))
    if not matches:
        return None
    minimum = min(matches.values())
    best = [candidate for candidate, cost in matches.items() if cost == minimum]
    if len(best) != 1:
        raise ExtractionError(f"Ambiguous format correction for {value!r}; review the value")
    return best[0]

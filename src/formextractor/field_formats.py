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

MIN_CHARACTER_SIMILARITY = 0.85

# Heuristic glyph similarities, not OCR probabilities. Keep equally plausible
# readings tied; weaker shape/case matches must not outrank common confusions.
_GROUPS = (
    (0.95, "0OoОо"), (0.95, "1Il|Іі"), (0.95, "2Zz"), (0.95, "3Зз"),
    (0.95, "5Ss"), (0.95, "6G"), (0.95, "8BВ"), (0.88, ".,/-"),
    (0.99, "-−–—"), (0.95, "XХхx×"),
    *((0.99, group) for group in (
        "AА", "aа", "CС", "cс", "EЕ", "eе", "HН", "KК", "kк", "MМ",
        "PР", "pр", "TТ", "YУ", "yу",
    )),
    (0.88, "0Q"), (0.88, "OQ"), (0.88, "4Чч"), (0.88, "9д"),
)
_ALTERNATIVES = {
    char: tuple(dict.fromkeys(other for _, group in _GROUPS if char in group for other in group
                             if other != char))
    for _, group in _GROUPS for char in group
}
# Handwritten multiplication signs can look like a plus, seven or Cyrillic У.
# These are one-way repairs to an explicit format separator, never to digits.
_SEPARATORS = {char: "хx×Х" for char in "+7УуYy"}


def character_similarity(source: str, target: str) -> float:
    """Score a known visual substitution; unrelated characters score zero."""
    if source == target:
        return 1.0
    scores = [score for score, group in _GROUPS if source in group and target in group]
    if source.casefold() == target.casefold():
        scores.append(0.86)
    if target in _SEPARATORS.get(source, ()):
        scores.append(0.86)
    return max(scores, default=0.0)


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
                "CATEGORY_DIGIT", "CATEGORY_SPACE",
            ):
                category = {"CATEGORY_DIGIT": r"\d", "CATEGORY_SPACE": r"\s"}[str(arg)]
                alphabet.update(char for char in _ALTERNATIVES if re.fullmatch(category, char))
            elif name == "SUBPATTERN":
                if arg[1] & re.IGNORECASE:
                    raise ValueError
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
        parsed = regex_parser.parse(pattern)
        # Case-insensitive matching can allow characters absent from literals.
        if parsed.state.flags & re.IGNORECASE:
            return None
        return collect(parsed)
    except ValueError:
        return None


def fit_field_format(
    value: str, pattern: str, *, min_similarity: float = MIN_CHARACTER_SIMILARITY,
) -> str | None:
    """Choose the strongest format-valid reading above the per-character threshold.

    Only substitute observed characters (or remove formatting whitespace).
    Missing/unreadable glyphs cannot be reconstructed from a regex alone.
    """
    if not 0 < min_similarity <= 1:
        raise ValueError("Character similarity threshold must be greater than 0 and at most 1")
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
        alternatives.extend(other for other in (char.lower(), char.upper()) if len(other) == 1)
        if alphabet is not None:
            alternatives.extend(other for other in _SEPARATORS.get(char, ()) if other in alphabet)
        candidates = {
            other: round(100 * (1 - character_similarity(char, other)))
            for other in (char, *alternatives)
            if (other == char or alphabet is None or other in alphabet)
            and character_similarity(char, other) >= min_similarity
        }
        if char.isspace() and min_similarity <= 0.95:
            candidates[""] = 5
        if not candidates:
            return None
        choices.append(tuple(candidates.items()))
    # Bound correction work; never choose from an incompletely searched set.
    if prod(map(len, choices)) > 4096:
        raise ExtractionError("Too many possible format corrections; review the value")
    for characters in product(*choices):
        candidate = "".join(char for char, _ in characters)
        if re.fullmatch(pattern, candidate):
            cost = sum(cost for _, cost in characters)
            matches[candidate] = min(cost, matches.get(candidate, cost))
    if not matches:
        return None
    minimum = min(matches.values())
    best = [candidate for candidate, cost in matches.items() if cost == minimum]
    if len(best) != 1:
        raise ExtractionError(f"Ambiguous format correction for {value!r}; review the value")
    return best[0]

"""Token constraints for TrOCR fields with a finite regular-expression alphabet."""

import re
from functools import lru_cache

from .errors import ExtractionError
from .field_formats import regex_parser


def has_digit_evidence(raw, candidate, *, partial=False):
    """Reject generated digits with no corresponding glyph in the OCR reading.

    This is a guard against an overly broad format admitting a hallucinated
    number. It does not insert decimal marks or infer values from other rows.
    """
    groups = ("0OoОоСсQа", "1Il|Іі/", "2ZzгГ", "3Зз", "4Чч", "5Ss", "6G", "8BВ", "9д")
    evidence = {char: group[0] for group in groups for char in group}
    observed = "".join(char if char.isdecimal() else evidence.get(char, "") for char in raw)
    digits = "".join(char for char in candidate if char.isdecimal())

    def subsequence(needle, haystack):
        remaining = iter(haystack)
        return all(any(char == next_char for next_char in remaining) for char in needle)

    # A recognized seven may be a multiplication sign; preserve other actual
    # digits, and require a source glyph for every digit in the proposed value.
    explicit = "".join(char for char in raw if char.isdecimal() and char != "7")
    return subsequence(digits, observed) and (partial or subsequence(explicit, digits))


def _byte_pattern(pattern):
    """Translate supported character regexes to UTF-8 without splitting letters.

    A tokenizer can emit only the first byte of a Cyrillic character. Matching
    UTF-8 prefixes also handles that case, unlike decoding each token to text.
    Unsupported regex features retain the ordinary OCR/validation path.
    """
    alphabet = set()

    def literal(char):
        encoded = char.encode("utf-8")
        alphabet.update(encoded)
        return re.escape(encoded)

    def alternatives(parts):
        return b"(?:" + b"|".join(parts) + b")"

    def translate(tokens):
        parts = []
        for op, arg in tokens:
            name = str(op)
            if name == "LITERAL":
                part = literal(chr(arg))
            elif name == "RANGE" and arg[1] - arg[0] <= 256:
                part = alternatives([literal(chr(c)) for c in range(arg[0], arg[1] + 1)])
            elif name == "IN":
                part = alternatives([translate([item]) for item in arg])
            elif name == "CATEGORY" and str(arg) in ("CATEGORY_DIGIT", "CATEGORY_SPACE"):
                chars = "0123456789" if str(arg) == "CATEGORY_DIGIT" else " "
                part = alternatives([literal(char) for char in chars])
            elif name == "SUBPATTERN" and not (arg[1] or arg[2]):
                part = translate(arg[-1])
            elif name == "BRANCH":
                part = alternatives([translate(branch) for branch in arg[1]])
            elif name in ("MAX_REPEAT", "MIN_REPEAT"):
                minimum, maximum, body = arg
                if minimum > 128 or (maximum != regex_parser.MAXREPEAT and maximum > 128):
                    raise ValueError
                upper = b"" if maximum == regex_parser.MAXREPEAT else str(maximum).encode()
                part = (b"(?:" + translate(body) + b"){" + str(minimum).encode()
                        + b"," + upper + b"}")
            elif name == "AT" and str(arg) in (
                "AT_BEGINNING", "AT_BEGINNING_STRING", "AT_END", "AT_END_STRING",
            ):
                part = b"\\A" if str(arg).startswith("AT_BEGINNING") else b"\\Z"
            else:
                raise ValueError
            parts.append(part)
        return b"".join(parts)

    if pattern == "*":
        return None
    parsed = regex_parser.parse(pattern)
    if parsed.state.flags & ~(re.UNICODE | re.ASCII):
        return None
    try:
        result = translate(parsed)
    except ValueError:
        return None
    return (result, alphabet) if alphabet else None


class FormatTokenConstraint:
    """Allow only tokenizer continuations that can still satisfy the format."""

    def __init__(self, matcher, tokens, eos_token_id, digit_readings=None):
        self.matcher = matcher
        self.tokens = tokens
        self.eos_token_id = eos_token_id
        self.digit_readings = digit_readings
        # Bound memory and keep the cache scoped to this recognition request.
        self.allowed = lru_cache(maxsize=2048)(self._allowed)

    def _allowed(self, prefix):
        def supported(data, *, partial):
            return self.digit_readings is None or any(
                has_digit_evidence(raw, data.decode("utf-8", errors="ignore"), partial=partial)
                for raw in self.digit_readings
            )

        result = [index for index, data in self.tokens.items()
                  if self.matcher.fullmatch(prefix + data, partial=True)
                  and supported(prefix + data, partial=True)]
        if self.matcher.fullmatch(prefix) and supported(prefix, partial=False):
            result.append(self.eos_token_id)
        if not result:
            if self.digit_readings is not None:
                # End a dead beam without aborting other viable hypotheses.
                # The caller still requires a complete format and digit evidence.
                return [self.eos_token_id]
            raise ExtractionError("No OCR continuation matches the field format")
        return result

    def __call__(self, batch_id, input_ids):
        # TrOCR begins with decoder_start_token_id, which can itself be EOS.
        ids = input_ids.tolist()[1:]
        if self.eos_token_id in ids:
            return [self.eos_token_id]
        try:
            prefix = b"".join(self.tokens[index] for index in ids)
        except KeyError as exc:
            raise ExtractionError("Unexpected token during format-guided OCR") from exc
        return self.allowed(prefix)


def format_token_constraint(pattern, tokenizer, *, digit_readings=None):
    """Return a constraint, or None for unsupported formats/tokenizers."""
    compiled = _byte_pattern(pattern)
    if compiled is None or type(tokenizer).__name__ not in (
        "RobertaTokenizer", "RobertaTokenizerFast",
    ):
        return None
    import regex
    from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

    byte_pattern, alphabet = compiled
    decoder = {value: key for key, value in bytes_to_unicode().items()}
    added = set(tokenizer.get_added_vocab().values())
    special = set(tokenizer.all_special_ids)
    tokens = {}
    for token, index in tokenizer.get_vocab().items():
        if index in special:
            continue
        # The Ukrainian checkpoint adds Cyrillic characters as literal tokens.
        data = token.encode("utf-8") if index in added else bytes(decoder[c] for c in token)
        if data and all(byte in alphabet for byte in data):
            tokens[index] = data
    return FormatTokenConstraint(regex.compile(byte_pattern), tokens, tokenizer.eos_token_id,
                                 digit_readings=digit_readings)

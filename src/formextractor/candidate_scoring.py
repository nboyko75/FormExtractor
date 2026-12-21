"""Select the best supported format-valid value above a minimum confidence."""

import math
import re

import numpy as np
from PIL import Image, ImageOps

from .errors import ExtractionError
from .field_formats import fit_field_format
from .format_decoding import format_token_constraint, has_digit_evidence
from .output import clean_recognized_text
from .paddle import LayoutResult
from .recognition_types import AREA_FORMATS
from .settings import candidate_threshold
from .text_decimal import restore_trailing_decimal
from .trocr import remove_clipped_line_fragments


def candidate_confidences(candidates):
    """Normalize distinct values, without counting comma/dot spellings twice.

    Sequence likelihoods depend heavily on length and formatting. The UI cutoff
    applies to relative support within this finite candidate set, not the chance
    of generating every token verbatim. A lone value has confidence 1; this is
    not a calibrated probability of correctness.
    """
    values = {}
    for text, score in candidates:
        if math.isfinite(score):
            key = re.sub(r"(?<=\d),(?=\d)", ".", text)
            values[key] = max(score, values.get(key, -math.inf))
    if not values:
        return {}
    peak = max(values.values())
    total = math.fsum(math.exp(score - peak) for score in values.values())
    return {text: math.exp(values[re.sub(r"(?<=\d),(?=\d)", ".", text)] - peak) / total
            for text, score in candidates if math.isfinite(score)}


def candidate_details(candidates):
    confidences = candidate_confidences(candidates)
    ordered = sorted((item for item in candidates if math.isfinite(item[1])),
                     key=lambda item: (-item[1], item[0]))
    if not ordered:
        return '\nNearest candidate: unavailable; confidence: unavailable'
    return ''.join(f'\nCandidate: {text!r}; confidence: {confidences[text]:.6g}'
                   for text, _ in ordered[:4])


def select_candidate(candidates, threshold):
    """Accept the strongest distinct value at or above the minimum confidence.

    A comma/dot alias is not a competing reading. Equal support for different
    values remains ambiguous, even when a permissive threshold is configured.
    """
    threshold = candidate_threshold(threshold)
    confidences = candidate_confidences(candidates)
    finite = [item for item in candidates if math.isfinite(item[1])]
    best = max(finite, key=lambda item: item[1], default=None)
    tied = {re.sub(r"(?<=\d),(?=\d)", ".", value) for value, score in finite
            if best is not None and math.isclose(score, best[1], abs_tol=1e-9, rel_tol=0)}
    if best is None or confidences[best[0]] < threshold or len(tied) > 1:
        message = ("Ambiguous OCR candidates have equal comparison_confidence"
                   if len(tied) > 1 else
                   "No OCR candidate has comparison_confidence at or above the threshold")
        if finite:
            nearest, _ = best
            message += (f"\nNearest result: {nearest!r}"
                        f"\nCandidate confidence: {confidences[nearest]:.6g}"
                        f"\nComparison confidence threshold: {threshold:.6g}")
        else:
            message += ("\nNearest result: unavailable (no finite candidate scores)"
                        f"\nComparison confidence threshold: {threshold:.6g}")
        raise ExtractionError(message)
    return best


def score_text(model, processor, encoded, text, device):
    """Unmasked teacher-forced log likelihood, including tokenizer BOS/EOS."""
    import torch

    ids = processor.tokenizer(text, add_special_tokens=True).input_ids
    labels = torch.tensor([ids], device=device)
    inputs = model.prepare_decoder_input_ids_from_labels(labels)
    logits = model(encoder_outputs=encoded, decoder_input_ids=inputs).logits[0]
    log_probs = logits.double().log_softmax(-1).gather(1, labels[0, :, None]).squeeze(1)
    return float(log_probs.sum())


def _complete_readings(processor, tokens):
    readings = processor.batch_decode(tokens, skip_special_tokens=True)
    return [raw.strip() for raw, sequence in zip(readings, tokens, strict=True)
            if processor.tokenizer.eos_token_id in sequence.tolist()[1:]]


def _format_candidates(readings, pattern, kind):
    candidates = set()
    for raw in readings:
        # Only decimal punctuation is interchangeable. Initials and sentence
        # punctuation must not become invented comma/dot candidates.
        for variant in (raw, re.sub(r"(?<=\d),(?=\s*\d)", ".", raw),
                        re.sub(r"(?<=\d)\.(?=\s*\d)", ",", raw)):
            try:
                fitted = fit_field_format(variant, pattern)
                if fitted:
                    clean_recognized_text(fitted, kind=kind)
                    candidates.add(fitted)
            except ExtractionError:
                continue
    return candidates


def _ambiguous_trailing_decimal(text, pattern):
    """A format-only repair cannot decide whether a leading zero lost a mark."""
    match = re.search(r"(?<![0-9.,])0[0-9]+$", text)
    if match is None or pattern == "*":
        return False
    split = match.start() + 1
    return any(re.fullmatch(pattern, text[:split] + separator + text[split:])
               for separator in (",", "."))


def recognize_candidate(reader, image, *, kind, pattern, threshold):
    """Score four beams and their format repairs / decimal-separator variants.

    The search is finite. Format-guided decoding retries fields whose ordinary
    beams cannot be repaired. All hypotheses retain their unmasked likelihoods;
    generation beam scores are never used as probabilities.
    """
    import torch

    candidate_threshold(threshold)
    pattern = pattern or AREA_FORMATS[kind]
    reader._load()
    processor, model = reader._processor, reader._model
    with Image.fromarray(remove_clipped_line_fragments(image, numeric=kind == "number")) as cleaned:
        yy, xx = np.where(np.asarray(cleaned.convert("L")) < 220)
        if not len(xx):
            raise ExtractionError("No text was recognized in the area")
        with cleaned.crop((int(xx.min()), int(yy.min()), int(xx.max()) + 1,
                           int(yy.max()) + 1)) as tight:
            with ImageOps.expand(tight, border=5, fill="white") as padded:
                pixels = processor(images=padded, return_tensors="pt").pixel_values
                pixels = pixels.to(reader.device)
    with torch.inference_mode():
        encoded = model.encoder(pixel_values=pixels, return_dict=True)
        tokens = model.generate(pixel_values=pixels, max_new_tokens=128, num_beams=4,
                                num_return_sequences=4, use_cache=True)
        readings = _complete_readings(processor, tokens)
        candidates = _format_candidates(readings, pattern, kind)
        guided = False
        if not candidates and readings:
            constraint = format_token_constraint(pattern, processor.tokenizer,
                                                 digit_readings=readings)
            if constraint is not None:
                tokens = model.generate(
                    pixel_values=pixels, max_new_tokens=128, num_beams=4,
                    num_return_sequences=4, use_cache=True,
                    prefix_allowed_tokens_fn=constraint,
                )
                # The format guides decoding, but cannot supply missing digits.
                proposals = _format_candidates(_complete_readings(processor, tokens), pattern, kind)
                candidates = {value for value in proposals
                              if any(has_digit_evidence(raw, value) for raw in readings)}
                guided = bool(candidates)
        if not candidates:
            raw_scores = [(value, score_text(model, processor, encoded, value, reader.device))
                          for value in sorted(set(readings)) if value]
            details = candidate_details(raw_scores)
            raise ExtractionError("No OCR candidate matches the field format" + details)
        if kind in ("number", "text_with_digits"):
            with Image.fromarray(
                remove_clipped_line_fragments(image, numeric=kind == "number"),
            ) as decimal_image:
                restored = {restore_trailing_decimal(value, pattern, decimal_image)
                            for value in candidates}
            candidates = _format_candidates(restored, pattern, kind)
        scored = [(text, score_text(model, processor, encoded, text, reader.device))
                  for text in sorted(candidates)]
    eligible = [(value, score) for value, score in scored
                if not (guided and kind == "text_with_digits"
                        and _ambiguous_trailing_decimal(value, pattern))]
    if not eligible:
        raise ExtractionError(
            "Format-guided OCR may have missed a decimal separator; review the value"
            + candidate_details(scored)
        )
    text, log_probability = select_candidate(eligible, threshold)
    confidences = candidate_confidences(eligible)
    return LayoutResult(text, {
        "engine": "TrOCR", "candidate_threshold": threshold,
        "format_guided": guided, "original_readings": readings,
        "candidate_confidence": confidences[text],
        "comparison_confidence": confidences[text],
        "candidate_probability": math.exp(log_probability),
        "candidate_log_probability": log_probability,
        "candidate_scores": [{"text": value, "log_probability": score,
                              "probability": math.exp(score),
                              "confidence": confidences[value],
                              "comparison_confidence": confidences[value]}
                             for value, score in eligible],
        "rejected_decimal_candidates": [value for value, _ in scored
                                        if value not in confidences],
    })

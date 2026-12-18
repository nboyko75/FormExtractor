"""Select the least likely eligible OCR hypothesis, as configured by the user."""

import math

import numpy as np
from PIL import Image, ImageOps

from .errors import ExtractionError
from .field_formats import fit_field_format
from .output import clean_recognized_text
from .paddle import LayoutResult
from .recognition_types import AREA_FORMATS
from .settings import candidate_threshold
from .trocr import remove_clipped_line_fragments


def select_candidate(candidates, threshold):
    """Compare log probabilities to avoid underflow; equality is not eligible."""
    cutoff = math.log(candidate_threshold(threshold))
    eligible = [item for item in candidates
                if math.isfinite(item[1]) and item[1] < cutoff]
    if not eligible:
        raise ExtractionError("No OCR candidate has P(candidate | crop) below the threshold")
    return min(eligible, key=lambda item: (item[1], item[0]))


def score_text(model, processor, encoded, text, device):
    """Unmasked teacher-forced log likelihood, including tokenizer BOS/EOS."""
    import torch

    ids = processor.tokenizer(text, add_special_tokens=True).input_ids
    labels = torch.tensor([ids], device=device)
    inputs = model.prepare_decoder_input_ids_from_labels(labels)
    logits = model(encoder_outputs=encoded, decoder_input_ids=inputs).logits[0]
    log_probs = logits.double().log_softmax(-1).gather(1, labels[0, :, None]).squeeze(1)
    return float(log_probs.sum())


def recognize_candidate(reader, image, *, kind, pattern, threshold):
    """Score four beams and their format repairs / decimal-separator variants.

    The search is finite: this is the minimum among these candidates, not among
    every possible string. Generation beam scores are never used as probabilities.
    """
    import torch

    candidate_threshold(threshold)
    pattern = pattern or AREA_FORMATS[kind]
    reader._load()
    processor, model = reader._processor, reader._model
    with Image.fromarray(remove_clipped_line_fragments(image)) as cleaned:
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
        readings = processor.batch_decode(tokens, skip_special_tokens=True)
        candidates = set()
        for raw, sequence in zip(readings, tokens, strict=True):
            # A truncated beam must not become an apparently complete value.
            ids = sequence.tolist()[1:]
            if processor.tokenizer.eos_token_id not in ids:
                continue
            raw = raw.strip()
            for variant in (raw, raw.replace(",", "."), raw.replace(".", ",")):
                try:
                    fitted = fit_field_format(variant, pattern)
                    if fitted:
                        clean_recognized_text(fitted, kind=kind)
                        candidates.add(fitted)
                except ExtractionError:
                    continue
        if not candidates:
            raise ExtractionError("No OCR candidate matches the field format")
        scored = [(text, score_text(model, processor, encoded, text, reader.device))
                  for text in sorted(candidates)]
    text, log_probability = select_candidate(scored, threshold)
    return LayoutResult(text, {
        "engine": "TrOCR", "candidate_threshold": threshold,
        "candidate_probability": math.exp(log_probability),
        "candidate_log_probability": log_probability,
        "candidate_scores": [{"text": value, "log_probability": score,
                              "probability": math.exp(score)} for value, score in scored],
    })

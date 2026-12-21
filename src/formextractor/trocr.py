"""Local TrOCR recognition of cropped lines, with language-specific checkpoints."""

import re

import numpy as np
from PIL import ImageOps

from .errors import ExtractionError
from .field_formats import fit_field_format
from .paddle import LayoutResult

MODELS = {
    "uk": "Hukyl/trocr-large-rukopys-hw",
    "en": "microsoft/trocr-base-handwritten",
    "ru": "kazars24/trocr-base-handwritten-ru",
}


def remove_clipped_line_fragments(image, *, numeric=False):
    """Remove groups of tiny edge fragments beyond an otherwise complete line.

    A selection can include the tops of letters from the following row. Unlike
    punctuation, these fragments touch the image edge, are much shorter than
    the main letters and extend well beyond the line's horizontal bounds.
    Keep dots/accents, descenders, and isolated marks conservatively.
    Numeric fields can also discard top fragments above a short value: digits
    have no detached accents. Baseline signs and lower decimal marks stay intact.
    """
    import cv2

    pixels = np.array(image.convert("RGB"))
    ink = (cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY) < 220).astype(np.uint8)
    rows = np.flatnonzero(ink.any(axis=1))
    if len(rows):
        groups = np.split(rows, np.flatnonzero(np.diff(rows) > max(4, image.height * .025)) + 1)
        main = max(groups, key=len)
        main_height = int(main[-1] - main[0] + 1)
        main_columns = np.flatnonzero(ink[main[0]:main[-1] + 1].any(axis=0))
        # Table crops can include a few strokes from the previous row directly
        # above the value. They must not become a separate OCR line. Require a
        # wide complete text line, a blank gap, and small edge-bound fragments;
        # ordinary accents and signs on the text baseline remain untouched.
        minimum_width = main_height * (.2 if numeric else 4)
        if main_height >= 12 and main_columns[-1] - main_columns[0] >= minimum_width:
            for group in groups:
                top, bottom = int(group[0]), int(group[-1]) + 1
                columns = np.flatnonzero(ink[top:bottom].any(axis=0))
                if (
                    top <= max(3, image.height * .05)
                    and bottom - top <= main_height * .4
                    and main[0] - bottom >= main_height * .1
                    and columns[-1] - columns[0] <= main_height * 2.5
                ):
                    pixels[top:bottom] = 255
                    ink[top:bottom] = 0
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    components = stats[1:]
    if not len(components):
        return pixels
    tallest = components[:, cv2.CC_STAT_HEIGHT].max()
    body = components[components[:, cv2.CC_STAT_HEIGHT] >= max(8, tallest * .5)]
    if len(body) < 3:
        return pixels
    # Only infer neighbouring-line fragments when the main letters share a row.
    if body[:, 1].max() >= (body[:, 1] + body[:, 3]).min():
        return pixels
    height = float(np.median(body[:, 3]))
    left = body[:, 0].min()
    right = (body[:, 0] + body[:, 2]).max()
    for edge in (0, image.height):
        fragments = []
        for index, (x, y, w, h, _) in enumerate(components, 1):
            touches = y == 0 if edge == 0 else y + h == edge
            outside = x + w < left - height or x > right + height
            if touches and outside and h <= height * .25:
                fragments.append((index, x, x + w))
        if len(fragments) >= 2:
            span = max(f[2] for f in fragments) - min(f[1] for f in fragments)
            if span > height * 2:
                pixels[np.isin(labels, [f[0] for f in fragments])] = 255
    return pixels


def line_crops(image):
    """Split at substantial blank row gaps and trim excess cell whitespace."""
    from PIL import Image

    rgb = Image.fromarray(remove_clipped_line_fragments(image))
    ink = np.asarray(rgb.convert("L")) < 220
    rows = np.flatnonzero(ink.any(axis=1))
    if not len(rows):
        rgb.close()
        return
    # Small gaps within letters (dots/accents) stay with their text line.
    gaps = np.flatnonzero(np.diff(rows) > max(4, image.height * 0.025)) + 1
    try:
        for group in np.split(rows, gaps):
            top, bottom = int(group[0]), int(group[-1]) + 1
            columns = np.flatnonzero(ink[top:bottom].any(axis=0))
            with rgb.crop((int(columns[0]), top, int(columns[-1]) + 1, bottom)) as crop:
                yield ImageOps.expand(crop, border=5, fill="white")
    finally:
        rgb.close()


class TrOCRLayout:
    supports_field_format = True

    def __init__(self, *, lang="en", device="cpu", batch_size=8):
        self.lang = lang
        self.device = device
        self.batch_size = max(1, batch_size)
        self._model = None
        self._processor = None

    def _load(self):
        if self.lang not in MODELS:
            raise ExtractionError(
                f"TrOCR supports English, Ukrainian and Russian; selected language: {self.lang}. "
                "Select English, Ukrainian or Russian for recognition."
            )
        if self._model is None:
            try:
                if self.device != "cpu":
                    import torch

                    if not torch.cuda.is_available():
                        raise ExtractionError("CUDA was requested but PyTorch CUDA is unavailable")
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel

                name = MODELS[self.lang]
                processor = TrOCRProcessor.from_pretrained(name)
                model = VisionEncoderDecoderModel.from_pretrained(name).eval()
                if self.device != "cpu":
                    model = model.to(self.device)
                self._processor, self._model = processor, model
            except Exception as exc:
                raise ExtractionError(f"Cannot load TrOCR model for {self.lang}: {exc}") from exc

    def prepare_areas(self, areas):
        if areas:
            self._load()

    def analyze_area(self, image, *, kind="text", field_format=None):
        readings = []
        lines = []
        constrained = False
        original = []
        try:
            lines = list(line_crops(image))
            for offset in range(0, len(lines), self.batch_size):
                self._load()
                import torch

                batch = lines[offset:offset + self.batch_size]
                pixels = self._processor(
                    images=batch[0] if len(batch) == 1 else batch, return_tensors="pt"
                ).pixel_values
                if self.device != "cpu":
                    pixels = pixels.to(self.device)
                with torch.inference_mode():
                    tokens = self._model.generate(pixels, max_new_tokens=128, use_cache=True)
                decoded = self._processor.batch_decode(tokens, skip_special_tokens=True)
                if len(decoded) != len(batch):
                    raise ExtractionError("TrOCR returned an unexpected number of lines")
                original.extend(decoded)
                if field_format and field_format != "*" and len(lines) == 1:
                    from .format_decoding import format_token_constraint, has_digit_evidence

                    raw = decoded[0].strip()
                    try:
                        repaired = fit_field_format(raw, field_format)
                    except ExtractionError:
                        repaired = None
                    if repaired is not None:
                        decoded = [repaired]
                    else:
                        constraint = format_token_constraint(
                            field_format, self._processor.tokenizer,
                        )
                        if constraint is not None:
                            with torch.inference_mode():
                                tokens = self._model.generate(
                                    pixels, max_new_tokens=128, num_beams=4, use_cache=True,
                                    prefix_allowed_tokens_fn=constraint,
                                )
                            decoded = self._processor.batch_decode(tokens, skip_special_tokens=True)
                            if len(decoded) != 1 or not re.fullmatch(
                                field_format, decoded[0].strip(),
                            ):
                                raise ExtractionError(
                                    "TrOCR could not complete the field format; review the value"
                                )
                            if not has_digit_evidence(raw, decoded[0]):
                                raise ExtractionError(
                                    "Format-guided OCR changed uncertain digits; review the value"
                                )
                            constrained = True
                readings.extend(text.strip() for text in decoded)
        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError(f"TrOCR recognition failed: {exc}") from exc
        finally:
            for line in lines:
                line.close()
        return LayoutResult("\n".join(readings), {
            "engine": "TrOCR", "model": MODELS.get(self.lang), "language": self.lang,
            "format_guided": constrained,
            "original_readings": original,
        })

    analyze = analyze_area

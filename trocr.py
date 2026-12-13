"""Local TrOCR recognition of cropped lines, with language-specific checkpoints."""

import numpy as np
from PIL import ImageOps

from .errors import ExtractionError
from .paddle import LayoutResult

MODELS = {
    "uk": "Hukyl/trocr-large-rukopys-hw",
    "en": "microsoft/trocr-base-handwritten",
    "ru": "kazars24/trocr-base-handwritten-ru",
}


def remove_clipped_line_fragments(image):
    """Remove groups of tiny edge fragments beyond an otherwise complete line.

    A selection can include the tops of letters from the following row. Unlike
    punctuation, these fragments touch the image edge, are much shorter than
    the main letters and extend well beyond the line's horizontal bounds.
    Keep dots/accents, descenders, and isolated marks conservatively.
    """
    import cv2

    pixels = np.array(image.convert("RGB"))
    ink = (cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY) < 220).astype(np.uint8)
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
    def __init__(self, *, lang="en"):
        self.lang = lang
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
                from transformers import TrOCRProcessor, VisionEncoderDecoderModel

                name = MODELS[self.lang]
                processor = TrOCRProcessor.from_pretrained(name)
                model = VisionEncoderDecoderModel.from_pretrained(name).eval()
                self._processor, self._model = processor, model
            except Exception as exc:
                raise ExtractionError(f"Cannot load TrOCR model for {self.lang}: {exc}") from exc

    def prepare_areas(self, areas):
        if areas:
            self._load()

    def analyze_area(self, image, *, kind="text"):
        readings = []
        try:
            for line in line_crops(image):
                try:
                    self._load()
                    import torch

                    pixels = self._processor(images=line, return_tensors="pt").pixel_values
                    with torch.inference_mode():
                        tokens = self._model.generate(pixels, max_new_tokens=128)
                    readings.append(self._processor.batch_decode(
                        tokens, skip_special_tokens=True
                    )[0].strip())
                finally:
                    line.close()
        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError(f"TrOCR recognition failed: {exc}") from exc
        return LayoutResult("\n".join(readings), {
            "engine": "TrOCR", "model": MODELS.get(self.lang), "language": self.lang,
        })

    analyze = analyze_area

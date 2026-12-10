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


def line_crops(image):
    """Split at substantial blank row gaps and trim excess cell whitespace."""
    rgb = image.convert("RGB")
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
                "Choose PaddleOCR-VL for other languages."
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

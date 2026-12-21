"""Field OCR: direct printed recognition and batched handwriting recognition."""

import os
from time import perf_counter

import numpy as np

from .errors import ExtractionError
from .paddle import (
    LayoutResult,
    PaddleLayout,
    PaddleTextDetector,
    _ensure_standard_streams,
    _prepare_model_cache,
)
from .trocr import TrOCRLayout, line_crops


class FieldRecognizer(PaddleLayout):
    supports_field_format = True

    def __init__(self, *, lang="en", device=None, batch_size=8):
        # Paddle and Torch may have different GPU runtimes. Keep Paddle on CPU;
        # opting into CUDA accelerates the expensive handwriting generator.
        super().__init__(lang=lang, device="cpu")
        device = device or os.environ.get("FORMEXTRACTOR_HANDWRITING_DEVICE", "cpu")
        if device != "cpu" and device != "cuda" and not (
            device.startswith("cuda:") and device[5:].isdigit()
        ):
            raise ExtractionError("Handwriting device must be cpu, cuda, or cuda:N")
        self.handwriting = TrOCRLayout(lang=lang, device=device, batch_size=batch_size)
        self.batch_size = max(1, batch_size)
        self._printed = None
        self.text_detector = PaddleTextDetector()
        self.candidate_threshold = None

    def prepare_areas(self, areas):
        if any(
            (a.kind in ("text", "text_with_digits") or self.candidate_threshold is not None)
            and a.kind != "table" and a.source_type in ("handwritten", "all")
            for a in areas
        ):
            self.handwriting.prepare_areas(areas)

    def _load_printed(self):
        if self._printed is None:
            _ensure_standard_streams()
            _prepare_model_cache()
            from paddleocr import PaddleOCR, TextRecognition

            # Use the pinned PaddleOCR release's own language mapping without
            # constructing its detection/layout pipeline or downloading it.
            _, model = PaddleOCR._get_ocr_model_names(None, self.lang, None)
            if model is None:
                raise ExtractionError(f"No printed OCR model for language: {self.lang}")
            self._printed = TextRecognition(model_name=model, device=self.device)
        return self._printed

    def _printed_text(self, image):
        lines = list(line_crops(image))
        results = []
        try:
            for offset in range(0, len(lines), self.batch_size):
                batch = lines[offset:offset + self.batch_size]
                pixels = [np.asarray(line.convert("RGB"))[:, :, ::-1].copy() for line in batch]
                readings = list(self._load_printed().predict(
                    input=pixels, batch_size=self.batch_size,
                ))
                if len(readings) != len(batch):
                    raise ExtractionError("Printed OCR returned an unexpected number of lines")
                results.extend(readings)
            return LayoutResult("\n".join(r["rec_text"] for r in results), {
                "engine": "PaddleOCR", "language": self.lang,
                "scores": [float(r["rec_score"]) for r in results],
            })
        finally:
            for line in lines:
                line.close()

    def analyze_area(
        self, image, *, kind="text", source_type="printed", original_image=None, field_format=None,
    ):
        started = perf_counter()
        try:
            if self.candidate_threshold is not None and source_type in ("handwritten", "all"):
                from .candidate_scoring import recognize_candidate

                result = recognize_candidate(
                    self.handwriting, image, kind=kind, pattern=field_format,
                    threshold=self.candidate_threshold,
                )
                if kind == 'number':
                    from .digit_ambiguity import recover_four
                    from .leading_one import recover_leading_one
                    from .recognition_types import AREA_FORMATS

                    result = recover_four(
                        self.handwriting, image, result,
                        pattern=field_format or AREA_FORMATS[kind],
                        threshold=self.candidate_threshold,
                    )
                    result = recover_leading_one(
                        self.handwriting, image, result,
                        pattern=field_format or AREA_FORMATS[kind],
                        threshold=self.candidate_threshold,
                    )
            elif kind not in ("text", "text_with_digits"):
                result = super().analyze_area(
                    image, kind=kind, source_type="printed", original_image=original_image,
                )
            elif source_type in ("handwritten", "all"):
                options = {"field_format": field_format} if field_format else {}
                result = self.handwriting.analyze_area(image, **options)
            else:
                result = self._printed_text(image)
            result.data["recognition_seconds"] = perf_counter() - started
            return result
        except ExtractionError:
            raise
        except Exception as exc:
            raise ExtractionError(f"Field recognition failed: {exc}") from exc

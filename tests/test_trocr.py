import sys
from contextlib import nullcontext
from queue import Queue
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from formextractor.errors import ExtractionError
from formextractor.jobs import recognize_worker
from formextractor.trocr import MODELS, TrOCRLayout, line_crops


def test_lines_and_blank():
    with Image.new("RGB", (200, 100), "white") as image:
        assert list(line_crops(image)) == []
        draw = ImageDraw.Draw(image)
        draw.rectangle((30, 10, 90, 30), fill="black")
        draw.rectangle((20, 60, 110, 80), fill="black")
        crops = list(line_crops(image))
        try:
            assert [c.size for c in crops] == [(71, 31), (101, 31)]
        finally:
            for crop in crops:
                crop.close()


@pytest.mark.parametrize("language", ["uk", "en", "ru"])
def test_model_loading_reuse_and_inference(monkeypatch, language):
    loads, calls = [], []
    class Processor:
        @classmethod
        def from_pretrained(cls, name):
            loads.append(("processor", name))
            return cls()

        def __call__(self, *, images, return_tensors):
            calls.append(images.size)
            return SimpleNamespace(pixel_values="pixels")

        def batch_decode(self, tokens, **kwargs):
            assert tokens == [1]
            return ["123"]

    class Model:
        @classmethod
        def from_pretrained(cls, name):
            loads.append(("model", name))
            return cls()

        def eval(self):
            return self

        def generate(self, pixels, **kwargs):
            assert pixels == "pixels"
            return [1]

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        TrOCRProcessor=Processor, VisionEncoderDecoderModel=Model,
    ))
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    layout = TrOCRLayout(lang=language)
    layout.prepare_areas([1])
    with Image.new("RGB", (40, 30), "black") as image:
        for kind in ("text", "number"):
            assert layout.analyze_area(image, kind=kind).area_value(kind=kind) == "123"
    assert len(calls) == 2
    assert loads == [("processor", MODELS[language]), ("model", MODELS[language])]


def test_unsupported_language():
    with pytest.raises(ExtractionError, match="selected language: de"):
        TrOCRLayout(lang="de").prepare_areas([1])


def test_worker_routes_trocr(monkeypatch):
    def recognize(*args, **kwargs):
        assert isinstance(kwargs["layout"], TrOCRLayout)
        assert kwargs["layout"].lang == "uk"
        return SimpleNamespace(model_dump_json=lambda: "result")
    monkeypatch.setattr("formextractor.jobs.recognize_batch", recognize)
    messages = Queue()
    recognize_worker("scan.png", messages, "uk", areas=[], engine="TrOCR")
    assert messages.get_nowait() == ("batch_result", "result")


def test_worker_rejects_unknown_engine():
    messages = Queue()
    recognize_worker("scan.png", messages, engine="unknown")
    assert messages.get_nowait() == ("error", "Unknown OCR engine: unknown")

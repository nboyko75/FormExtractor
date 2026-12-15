import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from formextractor.areas import RecognitionArea
from formextractor.errors import ExtractionError
from formextractor.paddle import LayoutResult, PaddleLayout
from formextractor.recognition import FieldRecognizer
from formextractor.trocr import TrOCRLayout


@pytest.mark.parametrize("kind", ["text", "text_with_digits"])
def test_source_routing_and_numeric_constraints(monkeypatch, kind):
    reader = FieldRecognizer(lang="uk")
    calls = []
    monkeypatch.setattr(reader, "_printed_text", lambda image: LayoutResult("print", {}))
    monkeypatch.setattr(reader.handwriting, "analyze_area", lambda image: LayoutResult("ink", {}))

    def numeric(self, image, **options):
        calls.append(options)
        return LayoutResult("123", {})

    monkeypatch.setattr(PaddleLayout, "analyze_area", numeric)
    with Image.new("RGB", (50, 30)) as image:
        assert reader.analyze_area(image, kind=kind, source_type="printed").markdown == "print"
        assert reader.analyze_area(image, kind=kind, source_type="handwritten").markdown == "ink"
        assert reader.analyze_area(image, kind=kind, source_type="all").markdown == "ink"
        result = reader.analyze_area(image, kind="number", source_type="handwritten")
        assert result.markdown == "123"
        assert calls == [{"kind": "number", "source_type": "printed", "original_image": None}]
        assert result.data["recognition_seconds"] >= 0


def test_printed_and_numeric_jobs_do_not_load_handwriting(monkeypatch):
    reader = FieldRecognizer(lang="de")
    monkeypatch.setattr(reader.handwriting, "prepare_areas", lambda areas: pytest.fail("loaded"))
    reader.prepare_areas([
        RecognitionArea(number=1, page=1, x1=0, y1=0, x2=1, y2=1, source_type="printed"),
        RecognitionArea(number=2, page=1, x1=0, y1=0, x2=1, y2=1, kind="number"),
    ])


def test_printed_lines_batch_and_preserve_order(monkeypatch):
    calls = []
    reader = FieldRecognizer(lang="de")
    def predict(*, input, batch_size):
        calls.append((len(input), batch_size))
        return [{"rec_text": "first", "rec_score": .95}, {"rec_text": "second", "rec_score": .9}]
    reader._printed = SimpleNamespace(predict=predict)
    with Image.new("RGB", (200, 100), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 100, 30), fill="black")
        draw.rectangle((10, 65, 100, 85), fill="black")
        assert reader.analyze_area(image).markdown == "first\nsecond"
    assert calls == [(2, 8)]


def test_trocr_batches_lines_and_moves_tensors_to_gpu(monkeypatch):
    calls = []
    class Pixels:
        def to(self, device):
            calls.append(device)
            return self
    class Processor:
        def __call__(self, *, images, return_tensors):
            calls.append(len(images))
            return SimpleNamespace(pixel_values=Pixels())
        def batch_decode(self, tokens, **options):
            return ["one", "two"]
    reader = TrOCRLayout(device="cuda:0")
    reader._processor = Processor()
    reader._model = SimpleNamespace(generate=lambda pixels, **options: [1, 2])
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))
    with Image.new("RGB", (200, 100), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((10, 10, 100, 30), fill="black")
        draw.rectangle((10, 65, 100, 85), fill="black")
        assert reader.analyze_area(image).markdown == "one\ntwo"
    assert calls == [2, "cuda:0"]


def test_blank_printed_crop_does_not_load_model(monkeypatch):
    reader = FieldRecognizer()
    monkeypatch.setattr(reader, "_load_printed", lambda: pytest.fail("loaded"))
    with Image.new("RGB", (20, 20), "white") as image:
        assert reader.analyze_area(image).markdown == ""


def test_invalid_device_fails_explicitly():
    with pytest.raises(ExtractionError, match="device"):
        FieldRecognizer(device="gpu:0")


def test_unavailable_gpu_fails_before_loading_weights(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False),
    ))
    with pytest.raises(ExtractionError, match="CUDA is unavailable"):
        TrOCRLayout(device="cuda:0").prepare_areas([1])

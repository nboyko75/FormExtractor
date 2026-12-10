import sys
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from formextractor.areas import RecognitionArea, recognize_batch
from formextractor.errors import ExtractionError
from formextractor.paddle import LayoutResult, PaddleLayout


def region(source_type, *, kind="text", number=1):
    return RecognitionArea(
        number=number, page=1, x1=0, y1=0, x2=1, y2=1,
        source_type=source_type, kind=kind,
    )


def fake_model(monkeypatch, output="recognized"):
    loads, calls = [], []

    class Model:
        def __init__(self, **options):
            loads.append(options)

        def predict(self, **options):
            calls.append(options)
            return [{"result": output}]

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(DocVLM=Model))
    return loads, calls


@pytest.mark.parametrize("source_type", ["printed", "handwritten", "all"])
@pytest.mark.parametrize("kind", ["text", "number", "date"])
def test_load_condition_and_reuse(monkeypatch, source_type, kind):
    loads, _ = fake_model(monkeypatch)
    layout = PaddleLayout(lang="uk")
    assert loads == []
    areas = [region(source_type, kind=kind), region("printed", number=2)]
    layout.prepare_areas(areas)
    layout.prepare_areas(areas)
    assert len(loads) == (source_type != "printed")
    if loads:
        assert loads == [{"model_name": "PaddleOCR-VL-0.9B", "device": "cpu"}]


@pytest.mark.parametrize("language", ["uk", "en", "de"])
@pytest.mark.parametrize("source_type", ["handwritten", "all"])
def test_text_uses_selected_language_and_rgb(monkeypatch, language, source_type):
    loads, calls = fake_model(monkeypatch)
    layout = PaddleLayout(lang=language)
    with Image.new("RGB", (90, 30), (10, 40, 180)) as image:
        before = image.tobytes()
        result = layout.analyze_area(image, source_type=source_type)
        np.testing.assert_array_equal(calls[0]["input"]["image"], np.asarray(image))
        assert image.tobytes() == before
    assert len(loads) == 1
    assert f"({language})" in calls[0]["input"]["query"]
    assert ("handwritten text only" in calls[0]["input"]["query"]) == (
        source_type == "handwritten"
    )
    assert result.area_value() == "recognized"
    assert result.data["language"] == language


def test_printed_and_numeric_fields_keep_existing_recognition(monkeypatch):
    loads, calls = fake_model(monkeypatch)
    layout = PaddleLayout()
    expected = LayoutResult("123", {})
    monkeypatch.setattr(layout, "analyze", lambda *a, **kw: expected)
    with Image.new("RGB", (40, 30), "white") as image:
        assert layout.analyze_area(image, source_type="printed") is expected
        assert layout.analyze_area(image, kind="number", source_type="all") is expected
        assert layout.analyze_area(image, kind="date", source_type="handwritten") is expected
        assert layout.analyze_area(image, source_type="all").area_value() == ""
    assert loads == calls == []


def test_load_failure_is_explicit(monkeypatch):
    def fail(**options):
        raise RuntimeError("download failed")

    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(DocVLM=fail))
    layout = PaddleLayout(lang="uk")
    with pytest.raises(ExtractionError, match="uk.*download failed"):
        layout.prepare_areas([region("handwritten")])


def test_batch_prepares_model_and_routes_source_types(monkeypatch, image_path, no_text_detector):
    events = []
    layout = PaddleLayout(lang="uk")
    monkeypatch.setattr(layout, "prepare_areas", lambda areas: events.append(
        ("prepare", [a.source_type for a in areas])
    ))

    def analyze(image, **options):
        events.append(("read", options["source_type"]))
        return LayoutResult("value", {})

    monkeypatch.setattr(layout, "analyze_area", analyze)
    result = recognize_batch(
        str(image_path), [str(image_path)],
        [region("handwritten"), region("printed", number=2), region("all", number=3)],
        "*", layout=layout, text_detector=no_text_detector,
    )
    assert not result.rows[0].error
    assert events == [
        ("prepare", ["handwritten", "printed", "all"]),
        ("read", "handwritten"), ("read", "printed"), ("read", "all"),
    ]

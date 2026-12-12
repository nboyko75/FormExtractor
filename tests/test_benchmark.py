from PIL import Image

from formextractor.benchmark import benchmark
from formextractor.paddle import LayoutResult


def test_benchmark_counts_errors_as_inaccurate_and_reuses_models(monkeypatch, tmp_path):
    constructions = []
    class Reader:
        def __init__(self, **options):
            constructions.append(options)
        def analyze_area(self, image, **options):
            if options["kind"] == "number":
                raise ValueError("uncertain")
            return LayoutResult("correct", {})
    monkeypatch.setattr("formextractor.benchmark.FieldRecognizer", Reader)
    with Image.new("RGB", (80, 40), "white") as image:
        image.save(tmp_path / "crop.png")
    result = benchmark([
        {"image": "crop.png", "expected": "correct"},
        {"image": "crop.png", "expected": "123", "kind": "number"},
    ], tmp_path)
    assert len(constructions) == 1
    assert len(result["readings"]) == 8
    for summary in result["summary"].values():
        assert summary["exact_field_accuracy"] == .5
        assert summary["warm_errors"] == 1
        assert summary["warm_median_seconds"] >= 0

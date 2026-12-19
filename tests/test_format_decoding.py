import json
import os
import re
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex
from PIL import Image

from formextractor.areas import RecognitionArea, recognize_batch
from formextractor.errors import ExtractionError
from formextractor.format_decoding import FormatTokenConstraint, _byte_pattern
from formextractor.paddle import LayoutResult
from formextractor.recognition import FieldRecognizer
from formextractor.trocr import TrOCRLayout

FIXTURES = Path(__file__).parent / "fixtures/table_text_fragments"
CASES = json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("row", CASES["rows"])
def test_saved_cable_values_match_the_compiled_format(row):
    compiled, _ = _byte_pattern(CASES["format"])
    matcher = regex.compile(compiled)
    value = row["expected"].encode("utf-8")
    assert matcher.fullmatch(value)
    for end in range(len(value)):
        assert matcher.fullmatch(value[:end], partial=True)
    assert not matcher.fullmatch(row["previous"].encode("utf-8"))


@pytest.mark.parametrize("pattern,values", [
    (r"^[А-В]{1,2}\d+$", ["А1", "БВ42", "Г1", "А"]),
    (r"(?:AB|CD)[.,]?[0-9]{2}", ["AB.42", "CD12", "AB1", "ABx42"]),
    (r"\AТ[ПС]+?\s\d{1,2}\Z", ["ТП 12", "ТСС 3", "ТП 123", "ТСx3"]),
])
def test_byte_compilation_preserves_character_groups_and_quantifiers(pattern, values):
    compiled, _ = _byte_pattern(pattern)
    for value in values:
        assert bool(regex.fullmatch(compiled, value.encode("utf-8"))) == bool(
            re.fullmatch(pattern, value)
        )


@pytest.mark.parametrize("pattern", [
    "*", ".*", "[^0-9]+", r"(AB)\1", r"(?=AB)AB", r"\bAB", "(?i)abc",
    "(?i:abc)", "[a-z]{129}", r"\w+",
])
def test_unsupported_formats_keep_the_existing_recognition_path(pattern):
    assert _byte_pattern(pattern) is None


def test_token_constraints_handle_partial_utf8_and_only_finish_complete_values():
    compiled, _ = _byte_pattern("ТП [0-9]")
    tokens = {1: b"\xd0", 2: b"\xa2", 3: "П".encode(), 4: b" ", 5: b"3", 6: b"9"}
    constraint = FormatTokenConstraint(regex.compile(compiled), tokens, 99)

    def allowed(*ids):
        return constraint(0, SimpleNamespace(tolist=lambda: [99, *ids]))

    assert allowed() == [1]
    assert allowed(1) == [2]
    assert allowed(1, 2) == [1, 3]
    assert allowed(1, 2, 3) == [4]
    assert allowed(1, 2, 3, 4) == [5, 6]
    assert allowed(1, 2, 3, 4, 5) == [99]
    assert allowed(1, 2, 3, 4, 5, 99) == [99]
    with pytest.raises(ExtractionError, match="Unexpected token"):
        allowed(12345)
    with pytest.raises(ExtractionError, match="No OCR continuation"):
        allowed(5)


def test_digit_evidence_prunes_unsupported_beams_before_generation():
    compiled, _ = _byte_pattern(r'AB \d+x\d+')
    tokens = {1: b'AB ', 2: b'1', 3: b'0', 4: b'2', 5: b'9', 6: b'x'}
    constraint = FormatTokenConstraint(regex.compile(compiled), tokens, 99,
                                       digit_readings=['AC 10 x 2'])

    def allowed(*ids):
        return constraint(0, SimpleNamespace(tolist=lambda: [99, *ids]))

    assert 5 not in allowed(1)
    assert 4 in allowed(1, 2, 3, 6)
    assert allowed(1, 2, 3, 6, 4) == [99]
    # A dead branch terminates, but cannot pass the caller's final evidence check.
    assert allowed(1, 4, 6) == [99]


@pytest.mark.parametrize("reading", ["ТПП 30х2х0,32", "ТПП 30х2х"])
def test_trocr_uses_constraint_and_rejects_truncated_generation(monkeypatch, reading):
    import sys

    constraint = object()
    monkeypatch.setattr("formextractor.format_decoding.format_token_constraint",
                        lambda pattern, tokenizer: constraint)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(inference_mode=nullcontext))

    class Processor:
        tokenizer = object()

        def __call__(self, **kwargs):
            return SimpleNamespace(pixel_values="pixels")

        def batch_decode(self, tokens, **kwargs):
            return ["IIIl 30 х 2х0,32" if tokens == [0] else reading]

    def generate(pixels, **kwargs):
        if "prefix_allowed_tokens_fn" not in kwargs:
            return [0]
        assert kwargs["prefix_allowed_tokens_fn"] is constraint
        assert kwargs["num_beams"] == 4
        return [1]

    reader = TrOCRLayout(lang="uk")
    reader._processor = Processor()
    reader._model = SimpleNamespace(generate=generate)
    with Image.new("RGB", (100, 40), "black") as image:
        if reading.endswith("х"):
            with pytest.raises(ExtractionError, match="could not complete"):
                reader.analyze_area(image, field_format=CASES["format"])
        else:
            result = reader.analyze_area(image, field_format=CASES["format"])
            assert result.markdown == reading
            assert result.data["format_guided"]


def test_table_formats_reach_handwriting_recognition_in_every_row(
    monkeypatch, image_path, no_text_detector,
):
    reader = FieldRecognizer(lang="uk")
    calls = []
    monkeypatch.setattr(reader, "prepare_areas", lambda areas: None)

    def analyze(image, *, field_format):
        calls.append(field_format)
        return LayoutResult(CASES["rows"][len(calls) - 1]["expected"], {})

    monkeypatch.setattr(reader.handwriting, "analyze_area", analyze)
    areas = [
        RecognitionArea(number=1, page=1, kind="table", x1=0, x2=1, y1=0, y2=.875),
        RecognitionArea(number=2, page=1, kind="text_with_digits", format=CASES["format"],
                        x1=0, x2=1, y1=0, y2=.125),
    ]
    result = recognize_batch(str(image_path), [str(image_path)], areas, "*", layout=reader,
                             text_detector=no_text_detector)
    assert result.rows[0].error is None
    assert calls == [CASES["format"]] * 7
    assert [row.values[0] for row in result.tables["Table1"].rows] == [
        row["expected"] for row in CASES["rows"]
    ]


@pytest.mark.skipif(os.environ.get("FORMEXTRACTOR_TEST_CABLE_OCR") != "1",
                    reason="Requires the cached Ukrainian TrOCR model and CPU inference")
def test_saved_cable_crops_with_real_handwriting_model(tmp_path):
    import torch

    previous_threads = torch.get_num_threads()
    torch.set_num_threads(4)
    reader = FieldRecognizer(lang="uk")
    area = RecognitionArea(number=1, page=1, kind="text_with_digits", format=CASES["format"],
                           x1=0, y1=0, x2=1, y2=1)
    results = []
    try:
        for row in CASES["rows"]:
            with Image.open(FIXTURES / row["image"]) as image:
                result = reader.analyze_area(image, kind=area.kind, source_type="handwritten",
                                             field_format=area.format)
            value = area.recognized_value(result)
            results.append({**row, "actual": value, "format_guided": result.data["format_guided"]})
            print(row["image"], value, flush=True)
        (tmp_path / "cable_results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        assert [row["actual"] for row in results] == [row["expected"] for row in results]
        assert all(row["format_guided"] for row in results)
    finally:
        torch.set_num_threads(previous_threads)

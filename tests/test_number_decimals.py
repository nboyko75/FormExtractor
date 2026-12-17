from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

from formextractor.errors import ExtractionError
from formextractor.number_images import decimal_mark_variants
from formextractor.output import clean_recognized_text
from formextractor.paddle import LayoutResult, PaddleLayout

FIXTURES = Path(__file__).parent / "fixtures/decimal_numbers"


@pytest.mark.parametrize("name", [
    "360_comma_0", "731_comma_0", "minus_1_comma_7", "1_comma_6",
    "65_touching_comma_0", "8_touching_comma_5", "65_comma_0",
    "test2_360_comma_0", "test2_800_comma_0",
])
def test_real_comma_geometry_provides_two_retries_without_modifying_crop(name):
    with Image.open(FIXTURES / f"{name}.png") as image:
        before = np.array(image)
        variants = decimal_mark_variants(image)
        assert len(variants) == 2
        assert all(pixels.ndim == 3 and pixels.shape[2] == 3 for _, pixels in variants)
        np.testing.assert_array_equal(image, before)


@pytest.mark.parametrize("punctuation", [None, "high_noise", "comma", "dot", "two_marks"])
def test_decimal_evidence_rejects_integers_noise_and_multiple_marks(punctuation):
    with Image.new("RGB", (130, 55), "white") as image:
        draw = ImageDraw.Draw(image)
        for x in (10, 50, 90):
            draw.rectangle((x, 10, x + 14, 37), outline="black", width=3)
        if punctuation == "high_noise":
            draw.rectangle((35, 4, 38, 7), fill="black")
        elif punctuation == "dot":
            draw.rectangle((35, 33, 38, 36), fill="black")
        elif punctuation in ("comma", "two_marks"):
            draw.rectangle((35, 34, 38, 41), fill="black")
            if punctuation == "two_marks":
                draw.rectangle((75, 34, 78, 41), fill="black")
        assert bool(decimal_mark_variants(image)) == (punctuation in ("comma", "dot"))


@pytest.mark.parametrize("fixture,raw,recovered", [
    ("360_comma_0", "3600", "360.0"),
    ("minus_1_comma_7", "-17", "-1.7"),
    ("1_comma_6", "16", "1.6"),
    ("65_touching_comma_0", "650", "65.0"),
    ("8_touching_comma_5", "85", "8.5"),
    ("test2_360_comma_0", "3600", "360.0"),
    ("test2_800_comma_0", "8000", "800.0"),
])
def test_agreeing_high_confidence_integer_does_not_override_visible_comma(
    monkeypatch, fixture, raw, recovered,
):
    reader = PaddleLayout()
    calls = []
    def analyze(image, *, kind):
        calls.append(image.size)
        text = raw if len(calls) <= 2 else recovered
        return LayoutResult(clean_recognized_text(text, kind=kind), {
            "rec_text": text, "rec_score": .99,
        })
    monkeypatch.setattr(reader, "analyze", analyze)
    with Image.open(FIXTURES / f"{fixture}.png") as image:
        result = reader.analyze_area(image, kind="number")
    assert result.markdown == clean_recognized_text(recovered, kind="number")
    assert len(calls) == 4
    assert result.data["original_number_reading"]["rec_text"] == raw
    assert len(result.data["decimal_readings"]) == 2


@pytest.mark.parametrize("text,score", [("3600", .99), ("360.0", .79), ("380.0", .99)])
def test_unresolved_mark_or_changed_digits_reports_uncertainty(monkeypatch, text, score):
    reader = PaddleLayout()
    monkeypatch.setattr(reader, "analyze", lambda image, **options: LayoutResult(
        clean_recognized_text(text, kind="number"), {"rec_text": text, "rec_score": score},
    ))
    with Image.open(FIXTURES / "360_comma_0.png") as image:
        with pytest.raises(ExtractionError, match="decimal separator"):
            reader._check_number_decimal(image, LayoutResult("3600", {"rec_text": "3600"}))


def test_already_recognized_decimal_is_not_retried(monkeypatch):
    reader = PaddleLayout()
    monkeypatch.setattr(reader, "analyze", lambda *a, **k: pytest.fail("Unexpected retry"))
    correct = LayoutResult("731.0", {"rec_text": "731.0", "rec_score": .92})
    with Image.open(FIXTURES / "731_comma_0.png") as image:
        assert reader._check_number_decimal(image, correct) is correct


@pytest.mark.parametrize("score", [.738, .95, None])
def test_touching_comma_retries_can_replace_only_a_low_confidence_digit(monkeypatch, score):
    reader = PaddleLayout()
    monkeypatch.setattr(reader, "analyze", lambda *a, **k: LayoutResult(
        "800.0", {"rec_text": "800.0", "rec_score": .96},
    ))
    original = LayoutResult("8090", {"rec_text": "8090", "rec_score": score})
    with Image.open(FIXTURES / "test2_800_comma_0.png") as image:
        if score == .738:
            result = reader._check_number_decimal(image, original)
            assert result.markdown == "800.0"
            assert result.data["original_number_reading"] == original.data
            assert len(result.data["decimal_readings"]) == 2
        else:
            with pytest.raises(ExtractionError, match="decimal separator"):
                reader._check_number_decimal(image, original)


@pytest.mark.parametrize("replacement", ["80.0", "8000.0", "-800.0"])
def test_weak_decimal_reading_preserves_digit_count_and_sign(monkeypatch, replacement):
    reader = PaddleLayout()
    monkeypatch.setattr(reader, "analyze", lambda *a, **k: LayoutResult(
        replacement, {"rec_text": replacement, "rec_score": .96},
    ))
    with Image.open(FIXTURES / "test2_800_comma_0.png") as image:
        with pytest.raises(ExtractionError, match="decimal separator"):
            reader._check_number_decimal(
                image, LayoutResult("8090", {"rec_text": "8090", "rec_score": .738}),
            )


def test_disagreeing_decimal_readings_are_not_accepted(monkeypatch):
    reader = PaddleLayout()
    texts = iter(["360.0", "36.00"])
    def analyze(image, **options):
        text = next(texts)
        return LayoutResult(clean_recognized_text(text, kind="number"), {
            "rec_text": text, "rec_score": .99,
        })
    monkeypatch.setattr(reader, "analyze", analyze)
    with Image.open(FIXTURES / "360_comma_0.png") as image:
        with pytest.raises(ExtractionError, match="decimal separator"):
            reader._check_number_decimal(image, LayoutResult("3600", {"rec_text": "3600"}))


@pytest.mark.parametrize("texts,scores,expected", [
    (["1", "1", "1"], [.78, .71, .79], "1"),
    (["1", "7", "1"], [.9, .9, .9], ""),
    (["1", "1", "1"], [.9, .6, .9], ""),
    (["11", "11", "11"], [.9, .9, .9], ""),
])
def test_single_digit_recovery_requires_consistent_scaled_readings(
    monkeypatch, texts, scores, expected,
):
    reader = PaddleLayout()
    responses = iter(zip(texts, scores, strict=True))

    def analyze(image, **options):
        text, score = next(responses)
        return LayoutResult(text, {"rec_text": text, "rec_score": score})

    monkeypatch.setattr(reader, "analyze", analyze)
    with Image.open(FIXTURES / "single_1.png") as image:
        result = reader._recover_single_digit(image, LayoutResult("", {}))
    assert result.markdown == expected


def test_decimal_recovery_can_recover_an_empty_reading(monkeypatch):
    reader = PaddleLayout()
    monkeypatch.setattr(reader, "analyze", lambda *a, **k: LayoutResult(
        "65.0", {"rec_text": "65.0", "rec_score": .95},
    ))
    with Image.open(FIXTURES / "65_comma_0.png") as image:
        assert reader._check_number_decimal(image, LayoutResult("", {})).markdown == "65.0"

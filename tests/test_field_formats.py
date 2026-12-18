import pytest

from formextractor.areas import RecognitionArea, recognize_batch
from formextractor.errors import ExtractionError
from formextractor.field_formats import fit_field_format
from formextractor.paddle import LayoutResult


@pytest.mark.parametrize("kind,pattern,raw,expected", [
    ("integer", None, "O12", "012"),
    ("number", None, "12", "12"),
    ("number", None, "-12,5", "-12.5"),
    ("number", None, "O12", "12"),
    ("number", None, "1O2", "102"),
    ("integer", None, "QЧд", "049"),
    ("text_with_digits", "[0Q][A-Z]", "Oa", "0A"),
    ("number", None, "−I2,S", "-12.5"),
    ("date", None, "O1.O2.2O26", "01.02.2026"),
    ("text_with_digits", r"[A-Z]{2}[0-9]{3}", "A8O1S", "AB015"),
    ("number", r"[0-9]+,[0-9]{2}", "12,SO", "12,50"),
    ("text_with_digits", "*", "O1S", "O1S"),
    ("text_with_digits", r"(ТПП|КСПП|КСП3П)\s(\d?\d)х(\d)х(\d+([.,]\d+)?)",
     "TПП 3Oх2xO,32", "ТПП 30х2х0,32"),
    ("text_with_digits", r"КСП3П [0-9]+х[0-9]+", "KCПЗП 1×4", "КСП3П 1х4"),
    ("text_with_digits", r"(ТПП|КСПП|КСП3П)\s(\d?\d)х(\d)х(\d+([.,]\d+)?)",
     "ТПП 30 х 2 + 0,32", "ТПП 30х2х0,32"),
    ("text_with_digits", r"(ТПП|КСПП|КСП3П)\s(\d?\d)х(\d)х(\d+([.,]\d+)?)",
     "ТПП 30 х 2 70, 4", "ТПП 30х2х0,4"),
])
def test_format_guided_corrections_reach_batch_results(
    image_path, no_text_detector, kind, pattern, raw, expected,
):
    selected = RecognitionArea(number=1, page=1, kind=kind, format=pattern,
                               x1=0, y1=0, x2=1, y2=1)

    class OCR:
        def analyze(self, image, **kwargs):
            return LayoutResult(raw, {})

    result = recognize_batch(str(image_path), [str(image_path)], [selected], "*",
                             layout=OCR(), text_detector=no_text_detector)
    assert result.rows[0].error is None
    assert result.rows[0].values == [expected]


def test_ambiguous_corrections_are_not_guessed():
    with pytest.raises(ExtractionError, match="Ambiguous"):
        fit_field_format("0", "[Oo]")
    assert fit_field_format("O", "[Oo]") == "O"
    assert fit_field_format("AB12", "[A-Z]{2}[0-9]{3}") is None
    assert fit_field_format("3600", r"[0-9]+([.,][0-9]+)?") == "3600"
    assert fit_field_format("8000", r"[0-9]+[.,][0-9]+") is None
    with pytest.raises(ExtractionError, match="Ambiguous"):
        fit_field_format("×", "[xх]")


def test_invalid_calendar_date_is_not_repaired_into_a_different_date():
    selected = RecognitionArea(number=1, page=1, kind="date", x1=0, y1=0, x2=1, y2=1)
    with pytest.raises(ExtractionError):
        selected.recognized_value(LayoutResult("31.O2.2O26", {}))


def test_correction_search_is_bounded():
    with pytest.raises(ExtractionError, match="Too many"):
        fit_field_format("0" * 100, "[Oo]+")


def test_similarity_ranking_and_threshold():
    # Both candidates satisfy the format, but O resembles 0 more than Q.
    assert fit_field_format("O", "[0Q]") == "0"
    assert fit_field_format("Q", "[0-9]", min_similarity=0.85) == "0"
    assert fit_field_format("Q", "[0-9]", min_similarity=0.90) is None
    assert fit_field_format("O", "[0-9]", min_similarity=0.96) is None
    assert fit_field_format("?", "[0-9]") is None
    assert fit_field_format("", "[0-9]") is None
    assert fit_field_format("5", "[0-9]", min_similarity=1) == "5"


@pytest.mark.parametrize("threshold", [0, -0.1, 1.1, float("nan")])
def test_invalid_similarity_threshold(threshold):
    with pytest.raises(ValueError, match="threshold"):
        fit_field_format("O", "[0-9]", min_similarity=threshold)


@pytest.mark.parametrize("raw,pattern,expected", [
    ("abO", "[A-Z]{2}[0-9]", "AB0"),
    ("QЧд", "[0-9]{3}", "049"),
    ("oS", "(?i)o[0-9]", "o5"),
    ("oS", "(?i:o)[0-9]", "o5"),
    ("Ж O", r"\w\d", "Ж0"),
])
def test_ranked_correction_validates_the_entire_format(raw, pattern, expected):
    assert fit_field_format(raw, pattern) == expected


def test_separator_repairs_do_not_create_digits_or_remove_signs():
    assert fit_field_format("1х2", r"[0-9]+") is None
    assert fit_field_format("+12", r"[0-9]+") is None
    assert fit_field_format("ТПП 30х2х032", r"ТПП \d+х\d+х\d+,\d+") is None


def test_unreadable_characters_remain_batch_errors(image_path, no_text_detector):
    selected = RecognitionArea(number=1, page=1, kind="integer", x1=0, y1=0, x2=1, y2=1)

    class OCR:
        def analyze(self, image, **kwargs):
            return LayoutResult("1?2", {})

    result = recognize_batch(str(image_path), [str(image_path)], [selected], "*",
                             layout=OCR(), text_detector=no_text_detector)
    assert result.rows[0].values == [None]
    assert "does not match format" in result.rows[0].error


@pytest.mark.parametrize("value", ["-12", "12.5", "12,5"])
def test_integer_rejects_signed_and_fractional_values(value):
    area = RecognitionArea(number=1, page=1, kind="integer", x1=0, y1=0, x2=1, y2=1)
    with pytest.raises(ExtractionError):
        area.recognized_value(LayoutResult(value, {}))


def test_regex_reference_covers_all_interface_languages():
    from formextractor.localization import Translator
    from formextractor.regex_help import LABELS
    from formextractor.settings import LANGUAGES

    assert set(LABELS) == set(LANGUAGES)
    for language, labels in LABELS.items():
        assert len(labels) == 11 and all(labels)
        assert Translator(language)("area_type_integer") == labels[1]

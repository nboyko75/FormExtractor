import pytest

from formextractor.areas import (
    BatchResult,
    RecognitionArea,
    main_areas,
    name_table_areas,
    recognize_batch,
)
from formextractor.errors import ExtractionError
from formextractor.paddle import LayoutResult


def region(number, kind="text", **bounds):
    return RecognitionArea(number=number, page=1, kind=kind, source_type="all",
                           **({"x1": 0.1, "x2": 0.9, "y1": 0.1, "y2": 0.9} | bounds))


def test_full_containment_and_names():
    table = region(1, "table")
    field = region(2, y2=0.3)
    crossing = region(3, x2=1)
    other_page = region(4).model_copy(update={"page": 2})
    areas = [table, field, crossing, other_page]
    name_table_areas(areas)
    assert field.name == "Table1.Area1"
    assert main_areas(areas) == [crossing, other_page]


def test_table_requires_first_row(image_path):
    with pytest.raises(ExtractionError, match="first row"):
        recognize_batch(str(image_path), [str(image_path)], [region(1, "table")], "*")


def test_repeated_rows_and_partial_last_row(image_path, no_text_detector):
    class OCR:
        def __init__(self):
            self.calls = 0

        def analyze(self, image):
            self.calls += 1
            return LayoutResult(str(self.calls), {})

    ocr = OCR()
    areas = [region(1, "table", y2=0.85),
             region(2, x2=0.4, y2=0.3), region(3, x1=0.5, y2=0.3)]
    progress = []
    table_updates = []
    result = recognize_batch(str(image_path), [str(image_path)], areas, "*",
                             layout=ocr, text_detector=no_text_detector,
                             on_row=progress.append,
                             on_table=lambda name, table: table_updates.append(
                                 (ocr.calls, name, table)))
    assert result.columns == []
    assert all(row.values == [] for row in progress)
    assert [row.values for row in result.tables["Table1"].rows] == [
        ["1", "2"], ["3", "4"], ["5", "6"]]
    assert table_updates[0][0:2] == (1, "Table1")
    assert table_updates[0][2].rows[0].values == ["1", None]
    assert table_updates[-1][2] == result.tables["Table1"]
    assert ocr.calls == 6
    assert BatchResult.model_validate_json(result.model_dump_json()) == result

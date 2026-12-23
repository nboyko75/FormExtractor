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


def test_custom_format_is_applied_to_every_table_row(image_path, no_text_detector):
    class OCR:
        def __init__(self):
            self.values = iter(["AB", "A3", "CD"])

        def analyze(self, image, *, kind):
            return LayoutResult(next(self.values), {})

    areas = [region(1, "table", y2=0.85),
             region(2, "text_with_digits", y2=0.3, format="[A-Z]{2}")]
    result = recognize_batch(str(image_path), [str(image_path)], areas, "*",
                             layout=OCR(), text_detector=no_text_detector)
    assert [row.values for row in result.tables["Table1"].rows] == [["AB"], [None], ["CD"]]
    assert "Row2" in result.rows[0].error
    assert "does not match format" in result.rows[0].error


def test_table_requires_first_row(image_path):
    with pytest.raises(ExtractionError, match="first row"):
        recognize_batch(str(image_path), [str(image_path)], [region(1, "table")], "*")


def test_repeated_rows_and_partial_last_row(image_path, no_text_detector):
    class OCR:
        def __init__(self):
            self.calls = 0

        def analyze(self, image, *, kind):
            self.calls += 1
            return LayoutResult(str(self.calls), {})

    ocr = OCR()
    areas = [region(1, "table", y2=0.85),
             region(2, "text_with_digits", x2=0.4, y2=0.3),
             region(3, "text_with_digits", x1=0.5, y2=0.3)]
    progress = []
    table_updates = []
    sections = []
    result = recognize_batch(str(image_path), [str(image_path)], areas, "*",
                             layout=ocr, text_detector=no_text_detector,
                             on_section=lambda name: sections.append((ocr.calls, name)),
                             on_row=progress.append,
                             on_table=lambda name, table: table_updates.append(
                                 (ocr.calls, name, table)))
    assert sections == [(index, "Table1") for index in range(6)]
    assert result.columns == []
    assert all(row.values == [] for row in progress)
    assert [row.values for row in result.tables["Table1"].rows] == [
        ["1", "2"], ["3", "4"], ["5", "6"]]
    assert table_updates[0][0:2] == (1, "Table1")
    assert table_updates[0][2].rows[0].values == ["1", None]
    assert table_updates[-1][2] == result.tables["Table1"]
    assert ocr.calls == 6
    assert BatchResult.model_validate_json(result.model_dump_json()) == result


def test_table_crops_include_one_mm_of_source_below_each_row_and_have_row_names(
    tmp_path, no_text_detector, monkeypatch,
):
    import numpy as np
    from PIL import Image, ImageDraw

    from formextractor import areas as area_module

    source = tmp_path / "margin.png"
    with Image.new("RGB", (100, 200), "white") as image:
        draw = ImageDraw.Draw(image)
        for y in (64, 104):
            draw.rectangle((35, y, 45, y + 2), fill="black")
        image.save(source, dpi=(254, 254))  # Ten pixels per millimetre.

    class OCR:
        def __init__(self):
            self.crops = []

        def prepare_areas(self, areas):
            self.names = [area.name for area in areas]

        def analyze(self, image):
            self.crops.append(np.asarray(image).copy())
            return LayoutResult("value", {})

    ocr = OCR()
    saved_names = []
    save = area_module._save_area_image

    def capture_save(destination, crops, *, names=None):
        saved_names.extend(names.values())
        save(destination, crops, names=names)

    monkeypatch.setattr(area_module, "_save_area_image", capture_save)
    fields = [region(1, "table", y2=.5), region(2, y2=.3),
              region(3, x1=.01, x2=.09, y1=.75, y2=.8)]
    result = recognize_batch(str(source), [str(source)], fields, "*", layout=ocr,
                             text_detector=no_text_detector, save_areas=True)
    assert result.rows[0].error is None
    assert ocr.names == [None, "Table1.Area1", "Table1.Area1.Row2"]
    assert saved_names == ["Area3", "Table1.Area1", "Table1.Area1.Row2"]
    assert ocr.crops[0].shape[0] == 10  # Regular areas get no extra margin.
    for crop in ocr.crops[1:]:
        assert 50 <= crop.shape[0] <= 51  # PNG resolution metadata is rounded.
        assert np.any(crop[44:47] < 128)  # Actual source ink, not white padding.
    assert fields[1].y2 == .3  # Margin must not alter row pitch or saved definitions.

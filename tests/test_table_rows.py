import pytest
from PIL import Image, ImageDraw

from formextractor.areas import RecognitionArea, recognize_batch
from formextractor.paddle import LayoutResult
from formextractor.table_rows import ruled_field_rows


def ruled_table(*, rule_color="black", background="white", rule_width=2):
    image = Image.new("RGB", (600, 700), background)
    draw = ImageDraw.Draw(image)
    boundaries = [200, 240, 292, 339, 390, 435, 475, 518]
    for y in [100, 150, *boundaries]:
        draw.line((30, y, 570, y), fill=rule_color, width=rule_width)
    for x in (30, 270, 570):
        draw.line((x, 100, x, 518), fill=rule_color, width=rule_width)
    for index, (top, bottom) in enumerate(zip(boundaries, boundaries[1:], strict=False)):
        draw.text((80, (top + bottom) / 2 - 4), str(index + 1), fill="purple")
    table = RecognitionArea(number=1, page=1, kind="table", source_type="all",
                            x1=28 / 600, x2=575 / 600, y1=98 / 700, y2=524 / 700)
    # Overdrawn first-row selections previously produced cumulative row drift.
    fields = [RecognitionArea(number=index + 2, page=1, source_type="all",
                              x1=left / 600, x2=right / 600, y1=195 / 700, y2=248 / 700)
              for index, (left, right) in enumerate(((28, 275), (267, 574)))]
    return image, table, fields, boundaries


@pytest.mark.parametrize("rule_color,background", [
    ("black", "white"), ("#b9b9b9", "white"), ("#b9b9b9", "#dddddd"),
])
def test_variable_rows_follow_grid_and_clip_neighboring_columns(rule_color, background):
    image, table, fields, boundaries = ruled_table(rule_color=rule_color, background=background)
    try:
        rows = ruled_field_rows(image, table, fields)
        assert len(rows) == 7
        for row, top, bottom in zip(rows, boundaries[:-1], boundaries[1:], strict=True):
            for field in row:
                assert field["y1"] * 700 == pytest.approx(top)
                assert field["y2"] * 700 == pytest.approx(bottom + 2)
            assert row[0]["x1"] * 600 == pytest.approx(30)
            assert row[0]["x2"] * 600 == pytest.approx(272)
            assert row[1]["x1"] * 600 == pytest.approx(270)
    finally:
        image.close()


def test_intentional_first_row_insets_are_preserved():
    image, table, fields, boundaries = ruled_table()
    fields = [field.model_copy(update={"y1": 208 / 700, "y2": 232 / 700}) for field in fields]
    try:
        rows = ruled_field_rows(image, table, fields)
        assert rows is not None
        for row, top, bottom in zip(rows, boundaries[:-1], boundaries[1:], strict=True):
            assert .15 < (row[0]["y1"] * 700 - top) / (bottom - top) < .25
            assert .75 < (row[0]["y2"] * 700 - top) / (bottom - top) < .85
    finally:
        image.close()


@pytest.mark.parametrize("blank,cutoff", [(True, False), (False, True)])
def test_unverified_ruling_falls_back(blank, cutoff):
    image, table, fields, _ = ruled_table()
    try:
        if blank:
            ImageDraw.Draw(image).rectangle((0, 0, 600, 700), fill="white")
        if cutoff:
            table = table.model_copy(update={"y2": 600 / 700})
        assert ruled_field_rows(image, table, fields) is None
    finally:
        image.close()


def test_batch_uses_all_seven_detected_rows(tmp_path, no_text_detector):
    image, table, fields, _ = ruled_table()
    path = tmp_path / "table.png"
    image.save(path)
    image.close()
    class Capture:
        def __init__(self):
            self.sizes = []
        def analyze(self, image):
            self.sizes.append(image.size)
            return LayoutResult(str(len(self.sizes)), {})
    reader = Capture()
    result = recognize_batch(str(path), [str(path)], [table, *fields], "*",
                             layout=reader, text_detector=no_text_detector)
    rows = result.tables["Table1"].rows
    assert len(rows) == 7
    assert all(row.error is None for row in rows)
    assert [row.values for row in rows] == [[str(2 * i + 1), str(2 * i + 2)] for i in range(7)]
    assert len({height for _, height in reader.sizes}) > 3


@pytest.mark.parametrize("rule_color", ["black", "#b9b9b9"])
@pytest.mark.parametrize("rule_width", [1, 2, 5])
def test_new_table_creates_first_row_text_areas(rule_color, rule_width):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from formextractor.area_editor import AreaEditor

    image, table, _, _ = ruled_table(rule_color=rule_color, rule_width=rule_width)
    # Tall handwritten strokes inside the row must not become column borders.
    for x in (100, 350):
        ImageDraw.Draw(image).line((x, 110, x, 140), fill="purple", width=2)
    changed = Mock()
    canvas = Mock()
    canvas.canvasx.side_effect = lambda x: x
    canvas.canvasy.side_effect = lambda y: y
    editor = AreaEditor(canvas, changed, page_image=lambda: image)
    editor.image_box = (0, 0, 600, 700)
    editor.page = 3
    editor.set_mode("add", "table")
    try:
        editor.press(SimpleNamespace(x=table.x2 * 600, y=table.y2 * 700))
        editor.release(SimpleNamespace(x=table.x1 * 600, y=table.y1 * 700))
        assert [area.kind for area in editor.areas] == ["table", "text", "text"]
        assert [area.name for area in editor.areas] == [
            "Table1", "Table1.Area1", "Table1.Area2"]
        assert [area.number for area in editor.areas] == [1, 2, 3]
        for area in editor.areas[1:]:
            assert area.page == 3
            assert area.y1 * 700 == pytest.approx(100 - (rule_width - 1) // 2)
            assert area.y2 * 700 == pytest.approx(150 + rule_width // 2 + 1)
        for area, left, right in zip(editor.areas[1:], (30, 270), (270, 570), strict=True):
            assert area.x1 * 600 == pytest.approx(left - (rule_width - 1) // 2)
            assert area.x2 * 600 == pytest.approx(right + rule_width // 2 + 1)
        # Both neighboring cells include their shared border.
        assert editor.areas[1].x2 > editor.areas[2].x1
        changed.assert_called_once()
    finally:
        image.close()


def test_first_row_cells_without_ruling():
    from formextractor.table_rows import first_row_cells

    image, table, _, _ = ruled_table()
    try:
        ImageDraw.Draw(image).rectangle((0, 0, 600, 700), fill="white")
        assert first_row_cells(image, table) == []
    finally:
        image.close()

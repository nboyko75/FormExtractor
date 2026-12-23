import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw

from formextractor import paddle as paddle_adapter
from formextractor.areas import RecognitionArea, area_image_path, recognize_batch
from formextractor.date_images import date_part_variants
from formextractor.field_images import pen_stroke_mask, remove_area_borders
from formextractor.paddle import LayoutResult, PaddleLayout


def test_pen_filter_keeps_connected_faint_strokes_and_rejects_isolated_colour_noise():
    with Image.new("RGB", (100, 70), "white") as image:
        draw = ImageDraw.Draw(image)
        # A pale loop top and descender extend well beyond the saturated ink.
        draw.ellipse((25, 10, 50, 45), outline=(185, 180, 190), width=3)
        draw.line((25, 26, 25, 35), fill=(120, 80, 180), width=3)
        draw.line((25, 35, 25, 58), fill=(185, 180, 190), width=3)
        draw.line((2, 62, 95, 62), fill="black", width=2)
        draw.point((80, 10), fill=(120, 80, 180))
        pixels = np.asarray(image)
        mask = pen_stroke_mask(pixels)
        assert mask is not None
        faint = np.all(pixels == (185, 180, 190), axis=2)
        assert np.all(mask[faint])
        assert not mask[10, 80]
        assert not mask[62].any()


def test_border_cleanup_preserves_coloured_digit_near_crop_edge():
    with Image.new("RGB", (100, 70), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.line((8, 3, 8, 65), fill=(120, 80, 180), width=3)
        original = np.asarray(image)
        with remove_area_borders(image) as cleaned:
            np.testing.assert_array_equal(np.asarray(cleaned), original)


@pytest.mark.parametrize("grid", [False, True])
def test_removes_cell_and_table_rules_without_changing_geometry_or_inner_text(grid):
    with Image.new("RGB", (320, 120), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((3, 3, 316, 116), outline="black", width=3)
        draw.text((25, 25), "Dundee 12/05/1989", fill="black")
        if grid:
            draw.line((3, 60, 316, 60), fill="black", width=3)
            draw.line((160, 3, 160, 116), fill="black", width=3)
        original = np.asarray(image).copy()
        with remove_area_borders(image) as cleaned:
            pixels = np.asarray(cleaned)
            assert cleaned.size == image.size
            assert np.all(pixels[2:7, 20:300] > 240)
            assert np.all(pixels[113:118, 20:300] > 240)
            assert np.all(pixels[15:105, 2:7] > 240)
            assert np.all(pixels[15:105, 312:318] > 240)
            np.testing.assert_array_equal(pixels[20:45, 20:150], original[20:45, 20:150])
            if grid:
                assert np.all(pixels[58:63, 20:300] > 240)
                assert np.all(pixels[15:105, 158:163] > 240)
        np.testing.assert_array_equal(np.asarray(image), original)


def test_removes_slanted_open_box_edges_and_keeps_descender_beyond_bottom_rule():
    with Image.new("RGB", (300, 100), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.line((2, 5, 299, 10), fill="black", width=3)
        draw.line((2, 80, 299, 85), fill="black", width=3)
        draw.line((2, 5, 2, 80), fill="black", width=3)
        draw.line((150, 65, 135, 94), fill="black", width=3)
        with remove_area_borders(image) as cleaned:
            pixels = np.asarray(cleaned)
            assert np.all(pixels[2:14, 30:120] > 240)
            assert np.all(pixels[76:89, 30:120] > 240)
            assert np.any(pixels[90:96, 132:141] < 128)
            # The stroke must still cross the former rule, not split into two.
            for y in range(75, 89):
                assert np.any(pixels[y, 132:153] < 180)


@pytest.mark.parametrize("mode,color", [("RGB", "white"), ("RGB", "black"), ("RGB", "red"),
                                        ("L", 255), ("L", 0)])
def test_uniform_area_is_preserved(mode, color):
    with Image.new(mode, (200, 60), color) as image, remove_area_borders(image) as cleaned:
        np.testing.assert_array_equal(np.asarray(cleaned), np.asarray(image.convert("RGB")))


def test_unboxed_digits_slashes_and_minus_sign_are_preserved():
    with Image.new("RGB", (300, 100), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.line((145, 15, 145, 85), fill="black", width=3)  # A long handwritten 1.
        draw.line((200, 20, 170, 80), fill="black", width=3)
        draw.line((35, 50, 65, 50), fill="black", width=3)
        with remove_area_borders(image) as cleaned:
            np.testing.assert_array_equal(np.asarray(cleaned), np.asarray(image))


@pytest.mark.parametrize("filename", ["f0065_00.png", "f0251_00.png"])
def test_sample_city_rules_removed_without_clipping_handwriting(filename):
    path = Path(__file__).parent / "data" / "text_fields" / filename
    with Image.open(path) as image, remove_area_borders(image) as cleaned:
        pixels = np.asarray(cleaned)
        assert cleaned.size == image.size
        # Empty right-hand portion of the top border and central writing.
        assert np.mean(pixels[:16, 200:280]) > 250
        np.testing.assert_array_equal(pixels[20:60, 20:280], np.asarray(image)[20:60, 20:280])


@pytest.mark.parametrize("kind,value", [("text", "Dundee"), ("number", "123"),
                                        ("date", "01.02.2026")])
def test_batch_recognizes_and_saves_cleaned_areas_for_every_type(
    tmp_path, no_text_detector, kind, value
):
    source = tmp_path / "boxed.png"
    with Image.new("RGB", (300, 100), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((3, 3, 296, 96), outline="black", width=3)
        draw.text((30, 40), "Value", fill="black")
        image.save(source)
    before = source.read_bytes()
    received = []

    class OCR:
        def analyze(self, image, *, kind="text"):
            received.append(np.asarray(image).copy())
            assert np.all(received[-1][2:7, 20:280] > 240)
            return LayoutResult(value, {})

    result = recognize_batch(
        str(source), [str(source)],
        [RecognitionArea(number=1, page=1, kind=kind, x1=0, y1=0, x2=1, y2=1)], "*",
        layout=OCR(), text_detector=no_text_detector, save_areas=True,
    )
    assert result.rows[0].error is None
    assert result.rows[0].values == [value]
    with Image.open(area_image_path(source)) as saved:
        np.testing.assert_array_equal(np.asarray(saved), received[0])
    assert source.read_bytes() == before


def test_date_fallback_retains_box_geometry_but_primary_ocr_receives_clean_pixels(monkeypatch):
    path = Path(__file__).parent / "data" / "date_slashes" / "f0303_00.png"
    adapter = PaddleLayout()
    predictor = SimpleNamespace(config={"PostProcess": {"name": "CTCLabelDecode"}}, post_op=None)
    seen = []

    class Recognizer:
        paddlex_predictor = predictor

        def predict(self, input):
            seen.append(input.copy())
            return [{"rec_text": "08105189", "rec_score": .95}]

    monkeypatch.setattr(paddle_adapter, "_CharacterLimitedDecoder", lambda *args: None)
    monkeypatch.setattr(paddle_adapter, "_prepare_model_cache", lambda: None)
    monkeypatch.setitem(sys.modules, "paddleocr", SimpleNamespace(TextRecognition=object))
    adapter._value_recognizer = Recognizer()
    with Image.open(path) as original, remove_area_borders(original) as cleaned:
        def recover(image, data):
            assert image is original
            assert len(date_part_variants(image)) == 2
            return LayoutResult("08.09.1989", data)

        monkeypatch.setattr(adapter, "_recover_slash_date", recover)
        result = adapter.analyze_area(cleaned, kind="date", original_image=original)
        assert result.markdown == "08.09.1989"
        assert len(seen) == 4
        for pixels in seen[:2]:
            np.testing.assert_array_equal(pixels, np.asarray(cleaned)[:, :, ::-1])
        for pixels in seen[2:]:
            np.testing.assert_array_equal(pixels, np.asarray(original.convert("RGB"))[:, :, ::-1])


@pytest.mark.parametrize("source_type", ["handwritten", "printed", "all"])
def test_test2_printed_zero_fringe_is_not_recovered_as_handwriting(source_type):
    from formextractor.area_matching import AreaTemplate, PageMatcher

    path = Path(__file__).parent / "fixtures" / "printed_zero" / "test2_area1.png"
    with Image.open(path) as image:
        original = np.asarray(image).copy()
        area = RecognitionArea(number=1, page=1, kind="date", x1=0, y1=0, x2=1, y2=1)
        template = AreaTemplate(image, area)
        with PageMatcher(image).crop(template, source_type=source_type) as crop:
            pixels = np.asarray(crop)
            assert crop.size == image.size
            if source_type != "handwritten":
                np.testing.assert_array_equal(pixels, original)
            else:
                # The printed 20 ends before x=338. Its gray right-hand arc
                # used to survive the recovery pass next to handwritten 25.
                assert np.any(original[28:52, 328:338] < 180)
                assert np.all(pixels[28:52, 328:338] == 255)
                channels = original.astype(np.int16)
                pen = ((channels[:, :, 2] - channels[:, :, 1] > 40)
                       & (channels[:, :, 2] - channels[:, :, 0] > 10)
                       & (channels[:, :, 1] < 210))
                assert pen[:, 340:].sum() > 100
                np.testing.assert_array_equal(pixels[pen], original[pen])
        np.testing.assert_array_equal(np.asarray(image), original)


def test_pen_recovery_keeps_neutral_faint_stroke_but_excludes_print_fringe():
    with Image.new("RGB", (100, 70), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.line((50, 15, 50, 50), fill=(120, 80, 180), width=3)
        draw.line((50, 50, 50, 57), fill=(185, 185, 185), width=3)
        # Gray antialiasing is close enough to be recovered, but belongs to
        # the dark printed stroke rather than to the adjacent pen stroke.
        draw.line((43, 15, 43, 45), fill=(185, 185, 185), width=3)
        draw.line((42, 15, 42, 45), fill=(60, 60, 60), width=1)
        mask = pen_stroke_mask(np.asarray(image))
        assert mask[15:58, 50].all()
        assert not mask[15:46, 41:45].any()

import numpy as np
from PIL import Image, ImageDraw

from formextractor.area_matching import AreaTemplate, PageMatcher
from formextractor.areas import RecognitionArea
from formextractor.field_images import intersecting_bottom_border, pen_stroke_mask


def test_crossing_bottom_rule_is_removed_before_pen_selection_hides_it():
    with Image.new('RGB', (240, 80), 'white') as image:
        draw = ImageDraw.Draw(image)
        draw.line((0, 65, 239, 65), fill='black', width=3)
        draw.line((110, 45, 100, 74), fill=(120, 80, 180), width=4)
        before = np.array(image)
        area = RecognitionArea(number=1, page=1, x1=0, y1=0, x2=1, y2=1)
        template = AreaTemplate(image, area)
        matcher = PageMatcher(image)
        with matcher.crop(template, source_type='handwritten',
                          remove_bottom_border=True) as cleaned:
            pixels = np.array(cleaned)
            assert cleaned.size == image.size
            assert np.all(pixels[63:68, :90] == 255)
            pen = np.all(before == (120, 80, 180), axis=2)
            np.testing.assert_array_equal(pixels[pen], before[pen])
            assert np.any(pixels[70:75, 95:110] < 200)
            np.testing.assert_array_equal(pixels[45:60, 95:115], before[45:60, 95:115])
        np.testing.assert_array_equal(image, before)


def test_unboxed_handwriting_and_nonintersecting_rule_are_not_targeted():
    with Image.new('RGB', (240, 80), 'white') as image:
        draw = ImageDraw.Draw(image)
        draw.line((110, 20, 100, 45), fill=(120, 80, 180), width=4)
        assert not intersecting_bottom_border(np.array(image)).any()
        draw.line((0, 65, 239, 65), fill='black', width=3)
        assert not intersecting_bottom_border(np.array(image)).any()


def test_small_coloured_minus_beside_digit_is_preserved_but_remote_speck_is_not():
    with Image.new('RGB', (160, 70), 'white') as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((70, 15, 75, 50), fill=(120, 80, 180))
        draw.rectangle((50, 32, 59, 32), fill=(120, 80, 180))
        draw.rectangle((5, 3, 14, 3), fill=(120, 80, 180))
        selected = pen_stroke_mask(np.asarray(image))
        assert selected[32, 50:60].all()
        assert not selected[3, 5:15].any()
    with Image.new('RGB', (80, 40), 'white') as image:
        ImageDraw.Draw(image).rectangle((10, 10, 19, 10), fill=(120, 80, 180))
        assert pen_stroke_mask(np.asarray(image)) is None


def test_desaturated_stroke_connected_to_pen_survives_without_neutral_grid():
    with Image.new('RGB', (160, 80), 'white') as image:
        draw = ImageDraw.Draw(image)
        draw.line((0, 60, 159, 60), fill=(160, 160, 160), width=3)
        draw.line((70, 20, 70, 59), fill=(120, 80, 180), width=5)
        draw.line((62, 45, 70, 38), fill=(210, 210, 210), width=3)
        draw.rectangle((10, 20, 20, 40), fill=(210, 210, 210))
        pixels = np.asarray(image)
        mask = pen_stroke_mask(pixels)
        assert mask[44, 63]
        assert not mask[60, :50].any()
        assert not mask[20:41, 10:21].any()

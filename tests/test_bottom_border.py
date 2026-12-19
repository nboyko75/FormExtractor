import numpy as np
from PIL import Image, ImageDraw

from formextractor.area_matching import AreaTemplate, PageMatcher
from formextractor.areas import RecognitionArea
from formextractor.field_images import intersecting_bottom_border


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
            assert np.all(pixels[63:68] == 255)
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

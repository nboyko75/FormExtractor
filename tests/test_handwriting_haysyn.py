"""Blue numeric handwriting must survive missed and misclassified detections."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from formextractor.area_matching import AreaTemplate, PageMatcher
from formextractor.areas import RecognitionArea
from formextractor.field_images import remove_area_borders
from formextractor.text_regions import TextRegions


@pytest.mark.parametrize("number", [2, 6, 11, 12])
@pytest.mark.parametrize("turns", range(4))
@pytest.mark.parametrize("detected", [False, True])
def test_numeric_pen_strokes_survive_wrong_detector_mask(number, turns, detected):
    path = Path(__file__).parent / "data/text_fields/haysyn" / f"raw_{number}.png"
    with Image.open(path) as page:
        area = RecognitionArea(number=1, page=1, x1=0, y1=0, x2=1, y2=1)
        template = AreaTemplate(page, area)
        original = np.asarray(page).astype(int)
        blue = (original[:, :, 2] - original[:, :, 1] > 60) & (original[:, :, 1] < 190)
        black = original.max(axis=2) < 100
        with page.rotate(turns * 90, expand=True) as rotated:
            mask = np.zeros((rotated.height, rotated.width), np.uint8)
            # A stray classified fragment previously caused all remaining ink
            # to be erased, even if the detector missed the actual value.
            if detected:
                mask[:4, :4] = 64
            matcher = PageMatcher(rotated, text_regions=TextRegions([], mask))
            with matcher.crop(template, source_type="handwritten") as crop:
                with remove_area_borders(crop) as cleaned:
                    result = np.asarray(cleaned)
                    assert np.mean(result[blue].min(axis=1) < 210) > 0.95
                    if black.any():
                        assert np.mean(result[black].min(axis=1) > 240) > 0.95
            with matcher.crop(template, source_type="all") as crop:
                np.testing.assert_array_equal(np.asarray(crop), original)

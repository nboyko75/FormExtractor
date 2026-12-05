"""Keep the reported area 4 handwriting without its printed SSN label."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from formextractor.area_matching import AreaTemplate, PageMatcher, PageTemplate
from formextractor.areas import RecognitionArea, recognize_batch
from formextractor.paddle import LayoutResult
from formextractor.text_regions import classify_text_regions

DATA = Path(__file__).parent / "data/text_fields"
BOX = (15, 40, 118, 108)


def sample():
    with Image.open(DATA / "r0005_00_numbers.png") as image:
        source = image.convert("RGB")
    polygons = np.array(json.loads(
        (DATA / "r0005_00_numbers-polygons.json").read_text(encoding="utf-8")
    ), dtype=np.float32)
    width, height = source.size
    x1, y1, x2, y2 = BOX
    area = RecognitionArea(
        number=4, page=1, kind="text", source_type="handwritten",
        x1=(x1 + .25) / width, y1=(y1 + .25) / height,
        x2=(x2 - .25) / width, y2=(y2 - .25) / height,
    )
    return source, polygons, area


def assert_label_removed_and_value_kept(original, cropped):
    x, y, _, _ = BOX
    # Compare ink away from the few strokes touching the printed baseline.
    for left, top, right, bottom, label in (
        (20, 48, 110, 62, True), (30, 75, 110, 98, False),
    ):
        ink = original[top:bottom, left:right, 0] < 128
        retained = cropped[top-y:bottom-y, left-x:right-x, 0] < 128
        assert ink.sum() > 300
        fraction = np.count_nonzero(ink & retained) / ink.sum()
        assert (fraction < .03 if label else fraction > .98), (label, fraction)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_joined_partial_heading_is_removed_in_handwritten_area(turns, reverse):
    source, polygons, area = sample()
    with source:
        original = np.asarray(source).copy()
        width, height = source.size
        for _ in range(turns):
            polygons = np.stack((polygons[:, :, 1], width - 1 - polygons[:, :, 0]), axis=2)
            width, height = height, width
        with source.rotate(90 * turns, expand=True) as rotated:
            regions = classify_text_regions(rotated, polygons[::-1] if reverse else polygons)
            matcher = PageMatcher(rotated, text_regions=regions)
            reference = PageTemplate(source)
            matcher.alignments[reference] = ((4 - turns) % 4, None)
            template = AreaTemplate(source, area, reference=reference)
            with matcher.crop(template, source_type="handwritten") as selected:
                assert_label_removed_and_value_kept(original, np.asarray(selected))
            with matcher.crop(template, source_type="printed") as selected:
                # The same label is still available to explicitly printed areas.
                printed = np.asarray(selected)
                ink = original[48:62, 20:110, 0] < 128
                retained = printed[8:22, 5:95, 0] < 128
                assert np.count_nonzero(ink & retained) / ink.sum() > .98


def test_filtered_area_is_saved_and_sent_to_ocr(tmp_path):
    source, polygons, area = sample()
    path = tmp_path / "r0005_00.png"
    with source:
        source.save(path)
        original = np.asarray(source).copy()

    class Detector:
        def detect(self, image):
            return polygons

        def detect_regions(self, image):
            return classify_text_regions(image, polygons)

    received = []

    class OCR:
        def analyze(self, image):
            received.append(np.asarray(image).copy())
            return LayoutResult("A11", {})

    result = recognize_batch(
        str(path), [str(path)], [area], "*.png",
        layout=OCR(), text_detector=Detector(), save_areas=True,
    )
    assert result.rows[0].error is None
    assert len(received) == 1
    assert_label_removed_and_value_kept(original, received[0])
    with Image.open(tmp_path / "areas/r0005_00_areas.png") as saved:
        np.testing.assert_array_equal(np.asarray(saved), received[0])

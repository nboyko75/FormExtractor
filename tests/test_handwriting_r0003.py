"""Keep all six handwritten number fields while removing noisy bold headings."""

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
BOXES = [
    (50, 26, 158, 115),
    (151, 34, 238, 107),
    (235, 38, 382, 113),
    (35, 108, 167, 185),
    (149, 102, 243, 189),
    (233, 106, 395, 191),
]


def sample():
    with Image.open(DATA / "r0003_00_numbers.png") as image:
        source = image.convert("RGB")
    polygons = np.array(
        json.loads((DATA / "r0003_00_numbers-polygons.json").read_text(encoding="utf-8")),
        dtype=np.float32,
    )
    width, height = source.size
    areas = [
        RecognitionArea(
            number=number,
            page=1,
            kind="text" if number in (4, 7) else "number",
            source_type="handwritten",
            x1=(x1 + 0.25) / width,
            y1=(y1 + 0.25) / height,
            x2=(x2 - 0.25) / width,
            y2=(y2 - 0.25) / height,
        )
        for number, (x1, y1, x2, y2) in enumerate(BOXES, 4)
    ]
    return source, polygons, areas


def assert_ink_selection(original, cropped, index, *, printed=False):
    x, y, right, _ = BOXES[index]
    # Measure the bodies away from strokes touching headings and cell rules.
    heading = (54, 63) if index < 3 else (118, 130)
    body = (84, 100) if index < 3 else (145, 168)
    for (top, bottom), label in ((heading, True), (body, False)):
        if printed and not label:
            continue  # Uncertain pen strokes remain available to either source type.
        left = max(x + 10, 70)
        end = min(right - 8, 305 if index < 3 else 340) if label else right - 8
        ink = original[top:bottom, left:end, 0] < 128
        retained = cropped[top - y : bottom - y, left - x : end - x, 0] < 128
        assert ink.sum() > 100
        fraction = np.count_nonzero(ink & retained) / ink.sum()
        keep = label if printed else not label
        assert fraction > 0.98 if keep else fraction < 0.03, (index + 4, label, fraction)


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_noisy_headings_are_removed_from_all_six_areas(turns, reverse):
    source, polygons, areas = sample()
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
            for index, area in enumerate(areas):
                template = AreaTemplate(source, area, reference=reference)
                for source_type in ("handwritten", "printed"):
                    with matcher.crop(template, source_type=source_type) as selected:
                        assert_ink_selection(
                            original,
                            np.asarray(selected),
                            index,
                            printed=source_type == "printed",
                        )


def test_all_six_saved_areas_match_filtered_ocr_input(tmp_path):
    source, polygons, areas = sample()
    path = tmp_path / "r0003_00.png"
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
        def analyze(self, image, *, kind="text"):
            received.append(np.asarray(image).copy())
            return LayoutResult("42", {})

    result = recognize_batch(
        str(path),
        [str(path)],
        areas,
        "*.png",
        layout=OCR(),
        text_detector=Detector(),
        save_areas=True,
    )
    assert result.rows[0].error is None
    assert len(received) == 6
    with Image.open(tmp_path / "areas/r0003_00_areas.png") as saved:
        saved_pixels = np.asarray(saved)
        top = 0
        for index, crop in enumerate(received):
            assert_ink_selection(original, crop, index)
            np.testing.assert_array_equal(
                saved_pixels[top : top + crop.shape[0], : crop.shape[1]],
                crop,
            )
            top += crop.shape[0]

from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from formextractor.area_matching import AreaTemplate, PageMatcher, PageTemplate
from formextractor.areas import RecognitionArea, recognize_batch
from formextractor.paddle import LayoutResult, PaddleTextDetector
from formextractor.text_regions import TextRegions, classify_text_regions

DATA = Path(__file__).parent / "data"


def polygon(box):
    x1, y1, x2, y2 = box
    return np.float32([[x1, y1], [x2, y1], [x2, y2], [x1, y2]])


@pytest.mark.parametrize(
    "name",
    [
        "text_fields/f0065_00.png",
        "text_fields/f0251_00.png",
        "date_slashes/f0047_00.png",
        "date_slashes/f0128_00.png",
    ],
)
@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_real_black_handwriting_is_selected_independently_of_orientation(name, turns):
    with Image.open(DATA / name) as source, source.convert("RGB") as rgb:
        with rgb.rotate(90 * turns, expand=True) as image:
            result = classify_text_regions(
                image, [polygon((0, 0, image.width - 1, image.height - 1))]
            )
            assert result.excluded
            assert np.count_nonzero(result.handwriting) > 100


@pytest.mark.parametrize("text", ["DATE OF BIRTH", "Name:", "PRINTED VALUE", "Los Angeles"])
@pytest.mark.parametrize("colour", ["black", "blue"])
def test_regular_print_is_kept_as_an_anchor_without_becoming_handwriting(text, colour):
    with Image.new("RGB", (350, 70), "white") as image:
        ImageDraw.Draw(image).text(
            (10, 10), text, fill=colour, font=ImageFont.load_default(size=24)
        )
        result = classify_text_regions(image, [polygon((0, 0, 349, 69))])
        assert not result.excluded
        assert not np.any(result.handwriting)


def form():
    page = Image.new("RGB", (640, 360), "white")
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=24)
    draw.rectangle((10, 10, 625, 345), outline="black", width=2)
    draw.line((10, 180, 625, 180), fill="black", width=2)
    draw.line((250, 10, 250, 180), fill="black", width=2)
    draw.line((420, 180, 420, 345), fill="black", width=2)
    draw.text((30, 90), "CITY NAME", fill="black", font=font)
    draw.text((35, 235), "PRINTED VALUE", fill="black", font=font)
    with Image.open(DATA / "text_fields/f0251_00.png") as handwriting:
        page.paste(handwriting, (280, 65))
        box = (280, 65, 280 + handwriting.width - 1, 65 + handwriting.height - 1)
    regions = [polygon((25, 85, 220, 125)), polygon((30, 230, 245, 270)), polygon(box)]
    areas = [
        RecognitionArea(number=1, page=1, x1=0, y1=0, x2=1, y2=0.5),
        RecognitionArea(number=2, page=1, x1=0, y1=0.5, x2=1, y2=1),
    ]
    return page, regions, areas


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_handwriting_preference_is_per_area_and_follows_alignment(angle):
    page, polygons, areas = form()
    reference = PageTemplate(page, text_regions=classify_text_regions(page, polygons))
    transform = cv2.getRotationMatrix2D((320, 180), angle, 1)
    transform[:, 2] += (200, 320)
    pixels = cv2.warpAffine(np.asarray(page), transform, (1040, 1000), borderValue=(255, 255, 255))
    regions = [cv2.transform(region[None], transform)[0] for region in polygons]
    with Image.fromarray(pixels) as target:
        matcher = PageMatcher(target, text_regions=classify_text_regions(target, regions))
        for area in areas:
            template = AreaTemplate(page, area, reference=reference)
            with matcher.crop(template, prefer_handwriting=True) as crop:
                pixels = np.asarray(crop)
                if area.number == 1:
                    assert pixels[85:125, 25:220].min() > 240  # Printed heading removed.
                    assert np.count_nonzero(pixels[65:150, 280:580] < 100) > 100
                else:
                    assert pixels[50:90, 30:245].min() < 100  # Print-only area still read.
    page.close()


@pytest.mark.parametrize("perspective", [False, True])
def test_handwriting_mask_uses_the_same_geometric_transform_as_the_crop(perspective):
    page, polygons, areas = form()
    reference = PageTemplate(page, text_regions=classify_text_regions(page, polygons))
    if perspective:
        transform = cv2.getPerspectiveTransform(
            polygon((0, 0, 639, 359)),
            np.float32([[45, 40], [705, 60], [680, 440], [60, 400]]),
        )
        warp, map_points = cv2.warpPerspective, cv2.perspectiveTransform
    else:
        transform = cv2.getRotationMatrix2D((320, 180), 13, 1)
        transform[:, 2] += (80, 100)
        warp, map_points = cv2.warpAffine, cv2.transform
    pixels = warp(np.asarray(page), transform, (800, 600), borderValue=(255, 255, 255))
    regions = [map_points(region[None], transform)[0] for region in polygons]
    with Image.fromarray(pixels) as target:
        matcher = PageMatcher(target, text_regions=classify_text_regions(target, regions))
        # Isolate mask transport from registration's confidence/ambiguity checks.
        matcher.alignments[reference] = (None, transform)
        template = AreaTemplate(page, areas[0], reference=reference)
        with matcher.crop(template, prefer_handwriting=True) as crop:
            with crop.resize((640, 180)) as normalized:
                pixels = np.asarray(normalized)
                assert pixels[85:125, 25:220].min() > 240
                assert np.count_nonzero(pixels[65:150, 280:580] < 100) > 100
    page.close()


@pytest.mark.parametrize("colour", [False, True])
def test_print_and_handwriting_in_one_detector_box_are_separated(colour):
    with Image.new("RGB", (640, 110), "white") as image:
        ImageDraw.Draw(image).text(
            (10, 40), "PRINTED LABEL", fill="black", font=ImageFont.load_default(size=24)
        )
        with Image.open(DATA / "text_fields/f0065_00.png") as sample:
            from formextractor.field_images import remove_area_borders

            with remove_area_borders(sample) as cleaned:
                pixels = np.asarray(cleaned).copy()
                if colour:
                    pixels[:, :, 2] = 255
                with Image.fromarray(pixels) as ink:
                    image.paste(ink, (310, 25))
        regions = classify_text_regions(image, [polygon((0, 0, 639, 109))])
        assert not np.any(regions.handwriting[:, :220])
        assert np.count_nonzero(regions.handwriting[:, 310:]) > 100


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_scanned_heading_does_not_leak_through_overlapping_handwriting_box(turns, reverse):
    # Actual detector polygons from the reported name field. The handwriting
    # box overlaps the bottom of the printed instruction, including joined ink.
    polygons = [
        np.float32([[9, 24], [789, 19], [789, 61], [9, 66]]),
        np.float32([[23, 2], [657, 0], [657, 29], [23, 32]]),
    ]
    with Image.open(DATA / "text_fields/r0000_00_name.png") as source:
        pixels = np.asarray(source)
        height, width = pixels.shape[:2]
        for _ in range(turns):
            polygons = [np.column_stack((p[:, 1], width - 1 - p[:, 0])) for p in polygons]
            height, width = width, height
        with Image.fromarray(np.rot90(pixels, turns)) as image:
            result = classify_text_regions(image, polygons[::-1] if reverse else polygons)
        mask = np.rot90(result.handwriting, -turns)
        # The heading is removed, while the handwritten body and punctuation
        # survive; avoid the few pixels where the two lines physically touch.
        ink = np.min(pixels, axis=2) < 128
        assert not np.any(ink[10:24, 30:640] & (mask[10:24, 30:640] != 0))
        body = ink[33:62, 10:790]
        assert np.count_nonzero(body & (mask[33:62, 10:790] != 0)) / body.sum() > 0.98


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("handwritten", [False, True])
def test_stacked_lines_in_one_box_are_classified_separately(turns, handwritten):
    with Image.new("RGB", (700, 150), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.text(
            (10, 5), "Your first name and initial (also give spouse name and initial)",
            fill="black", font=ImageFont.load_default(size=16),
        )
        if handwritten:
            from formextractor.field_images import remove_area_borders

            with Image.open(DATA / "text_fields/f0251_00.png") as sample:
                with remove_area_borders(sample) as cleaned:
                    image.paste(cleaned, (10, 35))
        else:
            draw.text(
                (10, 45), "PRINTED VALUE", fill="black", font=ImageFont.load_default(size=30)
            )
        with image.rotate(90 * turns, expand=True) as rotated:
            regions = classify_text_regions(
                rotated, [polygon((0, 0, rotated.width - 1, rotated.height - 1))]
            )
        mask = np.rot90(regions.handwriting, -turns)
        assert not np.any(mask[:30])
        if handwritten:
            ink = np.min(np.asarray(image), axis=2) < 128
            assert np.count_nonzero(ink[35:] & (mask[35:] != 0)) / ink[35:].sum() > 0.98
        else:
            assert not np.any(mask)


def test_printed_labels_can_locate_an_area_without_graphics():
    with Image.new("RGB", (350, 80), "white") as source:
        ImageDraw.Draw(source).text(
            (20, 20), "PRINTED VALUE", fill="black", font=ImageFont.load_default(size=24)
        )
        region = polygon((10, 10, 300, 60))
        area = RecognitionArea(number=1, page=1, x1=0, y1=0, x2=1, y2=1)
        template = AreaTemplate(source, area, text_regions=classify_text_regions(source, [region]))
        with Image.new("RGB", (600, 220), "white") as target:
            target.paste(source, (125, 70))
            matcher = PageMatcher(
                target, text_regions=classify_text_regions(target, [region + (125, 70)])
            )
            with matcher.crop(template, prefer_handwriting=True) as found:
                np.testing.assert_array_equal(np.asarray(found), np.asarray(source))


@pytest.mark.parametrize("kind", ["text", "number", "date"])
def test_batch_filters_all_area_types_and_saves_the_same_pixels(tmp_path, kind):
    page, polygons, areas = form()
    path = tmp_path / "form.png"
    page.save(path)
    page.close()
    areas[0].kind = kind
    received = []

    class Detector:
        def detect(self, image):
            pytest.fail("Batch must use classified text regions when available")

        def detect_regions(self, image):
            return classify_text_regions(image, polygons)

    class OCR:
        def analyze(self, image, *, kind="text"):
            received.append(np.asarray(image).copy())
            if len(received) == 1:
                assert np.asarray(image)[85:125, 25:220].min() == 255
            return LayoutResult(
                {"text": "Los Angeles", "number": "42", "date": "06.04.2026"}[kind], {}
            )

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
    assert (
        result.rows[0].values[0]
        == {"text": "Los Angeles", "number": "42", "date": "06.04.2026"}[kind]
    )
    assert received[1][50:90, 30:245].min() < 100
    with Image.open(tmp_path / "areas" / "form_areas.png") as saved:
        np.testing.assert_array_equal(np.asarray(saved), np.vstack(received))


def test_table_borders_survive_overlapping_text_exclusion():
    with Image.new("RGB", (400, 300), "white") as page:
        draw = ImageDraw.Draw(page)
        draw.rectangle((30, 30, 370, 270), outline="black", width=2)
        draw.line((30, 120, 370, 120), fill="black", width=2)
        draw.line((140, 30, 140, 270), fill="black", width=2)
        excluded = [polygon((100, 100, 180, 140))]
        regions = TextRegions(excluded, np.zeros((300, 400), np.uint8))
        template = PageTemplate(page, text_regions=regions)
        assert template.mask[120, 130] == 255
        assert template.mask[110, 140] == 255
        assert template.mask[110, 110] == 0


def test_detection_classifies_once_without_recognizing_text(monkeypatch):
    page, polygons, _ = form()
    detector = PaddleTextDetector()
    calls = []
    monkeypatch.setattr(detector, "detect", lambda image: calls.append(image.size) or polygons)
    result = detector.detect_regions(page)
    assert calls == [page.size]
    assert np.any(result.handwriting)
    assert len(result.excluded) == 1
    page.close()

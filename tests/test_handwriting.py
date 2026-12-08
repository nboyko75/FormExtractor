import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from formextractor.area_matching import AreaTemplate, PageMatcher, PageTemplate
from formextractor.areas import RecognitionArea, recognize_batch
from formextractor.field_images import remove_area_borders
from formextractor.paddle import LayoutResult, PaddleTextDetector
from formextractor.text_regions import TextRegions, classify_text_regions

DATA = Path(__file__).parent / "data"


NUMBER_BOXES = [
    (50, 26, 158, 115), (151, 34, 238, 107), (235, 38, 382, 113),
    (35, 108, 167, 185), (149, 102, 243, 189), (233, 106, 395, 191),
]


def reported_numbers(name="r0001"):
    with Image.open(DATA / f"text_fields/{name}_00_numbers.png") as source:
        image = source.convert("RGB")
    polygons = np.array(json.loads(
        (DATA / f"text_fields/{name}_00_numbers-polygons.json").read_text(encoding="utf-8")
    ), dtype=np.float32)
    return image, polygons


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_regular_numbers_and_undetected_strokes_survive_without_headings(turns, reverse):
    source, polygons = reported_numbers()
    with source:
        original = np.asarray(source)
        width, height = source.size
        for _ in range(turns):
            polygons = np.stack((polygons[:, :, 1], width - 1 - polygons[:, :, 0]), axis=2)
            width, height = height, width
        with source.rotate(90 * turns, expand=True) as rotated:
            regions = classify_text_regions(rotated, polygons[::-1] if reverse else polygons)
        mask = np.rot90(regions.crop_mask(), -turns)
        for index, (x1, _, x2, _) in enumerate(NUMBER_BOXES):
            # Body strips avoid the few strokes physically touching a heading.
            y1, y2 = (80, 98) if index < 3 else (142, 165)
            ink = np.min(original[y1:y2, x1:x2], axis=2) < 128
            kept = mask[y1:y2, x1:x2] >= 32
            assert ink.sum() > 200
            assert np.count_nonzero(ink & kept) / ink.sum() > 0.98
        # The detector misses the end of 7626 and the start of A57 entirely.
        for x1, y1, x2, y2 in [(320, 68, 380, 98), (35, 140, 55, 165)]:
            ink = np.min(original[y1:y2, x1:x2], axis=2) < 128
            assert ink.sum() > 30
            assert np.all(mask[y1:y2, x1:x2][ink] >= 32)
        for x1, y1, x2, y2 in [(67, 50, 295, 63), (63, 112, 340, 125)]:
            ink = np.min(original[y1:y2, x1:x2], axis=2) < 128
            kept = mask[y1:y2, x1:x2] >= 32
            assert np.count_nonzero(ink & kept) / ink.sum() < 0.03


def test_reported_six_number_crops_are_saved_as_sent_to_recognition(tmp_path):
    source, polygons = reported_numbers()
    path = tmp_path / "numbers.png"
    with source:
        source.save(path)
        original = np.asarray(source).copy()
        width, height = source.size
    areas = [
        RecognitionArea(
            number=n, page=1, kind="text" if n in (4, 7) else "number",
            x1=x1 / width, y1=y1 / height, x2=x2 / width, y2=y2 / height,
        )
        for n, (x1, y1, x2, y2) in enumerate(NUMBER_BOXES, 4)
    ]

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
        str(path), [str(path)], areas, "*.png",
        layout=OCR(), text_detector=Detector(), save_areas=True,
    )
    assert result.rows[0].error is None
    assert len(received) == 6
    with Image.open(tmp_path / "areas/numbers_areas.png") as saved:
        y = 0
        for index, crop in enumerate(received):
            np.testing.assert_array_equal(
                np.asarray(saved)[y:y + crop.shape[0], :crop.shape[1]], crop
            )
            _, top, _, _ = areas[index].pixel_box(width, height)
            body_top, body_bottom = (80, 98) if index < 3 else (142, 165)
            assert np.count_nonzero(crop[body_top - top:body_bottom - top, :, 0] < 128) > 200
            heading_top, heading_bottom = (50, 63) if index < 3 else (112, 125)
            left, _, right, _ = areas[index].pixel_box(width, height)
            heading_right = min(right - 8, 295 if index < 3 else 340)
            label = original[heading_top:heading_bottom, left + 17:heading_right, 0] < 128
            kept = crop[heading_top - top:heading_bottom - top, 17:heading_right - left, 0] < 128
            assert label.sum() > 100
            assert np.count_nonzero(label & kept) / label.sum() < .03
            y += crop.shape[0]


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_explicit_handwriting_removes_label_from_short_uncertain_ssn(turns, reverse):
    source, polygons = reported_numbers()
    with source:
        # A detector may split the number at a cell divider. A51 alone has too
        # few characters to establish handwriting style; the user's source type
        # still requires removing the independently classified printed heading.
        polygons[5] = polygon((50, 65, 157, 104))
        width, height = source.size
        area = RecognitionArea(
            number=4, page=1, kind="text", source_type="handwritten",
            x1=50 / width, y1=26 / height, x2=158 / width, y2=115 / height,
        )
        for _ in range(turns):
            polygons = np.stack((polygons[:, :, 1], width - 1 - polygons[:, :, 0]), axis=2)
            width, height = height, width
        with source.rotate(90 * turns, expand=True) as rotated:
            regions = classify_text_regions(rotated, polygons[::-1] if reverse else polygons)
            matcher = PageMatcher(rotated, text_regions=regions)
            reference = PageTemplate(source)
            matcher.alignments[reference] = ((4 - turns) % 4, None)
            template = AreaTemplate(source, area, reference=reference)
            with matcher.crop(template, source_type=area.source_type) as selected:
                pixels = np.asarray(selected)
        original = np.asarray(source)[26:115, 50:158]
        # Ignore the cell's left rule and right dotted divider when measuring
        # handwriting; neither belongs in the short value's classification.
        body = original[54:72, 8:-8, 0] < 128
        assert body.sum() > 200
        assert np.count_nonzero(body & (pixels[54:72, 8:-8, 0] < 128)) / body.sum() > .98
        label = original[24:37, 17:, 0] < 128
        assert label.sum() > 200
        assert np.count_nonzero(label & (pixels[24:37, 17:, 0] < 128)) / label.sum() < .03


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_joined_bold_ssn_heading_is_removed_without_erasing_digits(turns, reverse):
    source, polygons = reported_numbers("r0000")
    with source:
        original = np.asarray(source)
        width, height = source.size
        for _ in range(turns):
            polygons = np.stack((polygons[:, :, 1], width - 1 - polygons[:, :, 0]), axis=2)
            width, height = height, width
        with source.rotate(90 * turns, expand=True) as rotated:
            regions = classify_text_regions(rotated, polygons[::-1] if reverse else polygons)
        mask = np.rot90(regions.crop_mask(), -turns)
        # The heading visible in the screenshot's first result row has only
        # six joined components, despite containing several printed words.
        label = original[56:70, 55:290, 0] < 128
        assert label.sum() > 1000
        assert np.count_nonzero(label & (mask[56:70, 55:290] >= 32)) / label.sum() < .03
        body = original[82:102, 65:320, 0] < 128
        assert body.sum() > 1000
        assert np.count_nonzero(body & (mask[82:102, 65:320] >= 32)) / body.sum() > .98


def reported_header():
    with Image.open(DATA / "text_fields/r0004_00_header.png") as source:
        image = source.convert("RGB")
    polygons = np.array(json.loads(
        (DATA / "text_fields/r0004_00_header-polygons.json").read_text(encoding="utf-8")
    ), dtype=np.float32)
    return image, polygons


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_uncertain_spouse_number_survives_handwriting_selection(tmp_path, turns, reverse):
    with Image.open(DATA / "text_fields/r0006_00_spouse.png") as file:
        source = file.convert("RGB")
    polygons = np.array(json.loads(
        (DATA / "text_fields/r0006_00_spouse-polygons.json").read_text(encoding="utf-8")
    ), dtype=np.float32)
    width, height = source.size
    for _ in range(turns):
        polygons = np.stack((polygons[:, :, 1], width - 1 - polygons[:, :, 0]), axis=2)
        width, height = height, width
    regions = polygons[::-1] if reverse else polygons
    with source, source.rotate(90 * turns, expand=True) as rotated:
        path = tmp_path / "spouse.png"
        rotated.save(path)
        pixels = np.asarray(rotated)
        areas = []
        boxes = []
        # The three separately selected portions of the spouse's number.
        for number, (left, right) in enumerate([(10, 120), (120, 205), (205, 340)], 1):
            points = polygon((left, 10, right, 85))
            width, height = source.size
            for _ in range(turns):
                points = np.column_stack((points[:, 1], width - points[:, 0]))
                width, height = height, width
            x1, y1 = points.min(axis=0)
            x2, y2 = points.max(axis=0)
            area = RecognitionArea(
                number=number, page=1, kind="text" if number == 1 else "number",
                x1=x1 / width, y1=y1 / height, x2=x2 / width, y2=y2 / height,
            )
            areas.append(area)
            boxes.append(area.pixel_box(width, height))

        class Detector:
            def detect(self, image):
                return regions

            def detect_regions(self, image):
                return classify_text_regions(image, regions)

        received = []

        class OCR:
            def analyze(self, image, *, kind="text"):
                received.append(np.asarray(image).copy())
                return LayoutResult("42", {})

        result = recognize_batch(
            str(path), [str(path)], areas, "*.png",
            layout=OCR(), text_detector=Detector(), save_areas=True,
        )
        assert result.rows[0].error is None
        for box, crop in zip(boxes, received, strict=True):
            x1, y1, x2, y2 = box
            with Image.fromarray(pixels[y1:y2, x1:x2]) as raw, remove_area_borders(raw) as cleaned:
                original = np.rot90(np.asarray(cleaned), -turns)
            actual = np.rot90(crop, -turns)
            # Ignore the heading and bottom rule; retain each digit group's ink.
            body = np.min(original[32:65], axis=2) < 128
            kept = np.min(actual[32:65], axis=2) < 128
            assert body.sum() > 300
            assert np.count_nonzero(body & kept) / body.sum() > 0.95
        with Image.open(tmp_path / "areas/spouse_areas.png") as saved:
            y = 0
            for crop in received:
                np.testing.assert_array_equal(
                    np.asarray(saved)[y:y + crop.shape[0], :crop.shape[1]], crop
                )
                y += crop.shape[0]


@pytest.mark.parametrize("perspective", [False, True])
@pytest.mark.parametrize("has_handwriting", [False, True])
@pytest.mark.parametrize("prefer_handwriting", [False, True])
@pytest.mark.parametrize("source_type", [None, "handwritten", "printed", "all"])
def test_uncertain_ink_follows_alignment_and_explicit_source_type(
    perspective, has_handwriting, prefer_handwriting, source_type
):
    with Image.new("RGB", (180, 80), "white") as source:
        draw = ImageDraw.Draw(source)
        for left, right in [(10, 40), (60, 90), (110, 150)]:
            draw.rectangle((left, 20, right, 50), fill="black")
        handwriting = np.zeros((80, 180), np.uint8)
        uncertain = np.zeros_like(handwriting)
        uncertain[20:51, 60:91] = uncertain[20:51, 110:151] = 255
        if has_handwriting:
            handwriting[20:51, 60:91] = 255
        if perspective:
            transform = cv2.getPerspectiveTransform(
                polygon((0, 0, 179, 79)),
                np.float32([[35, 40], [270, 60], [250, 180], [50, 150]]),
            )
            warp = cv2.warpPerspective
        else:
            transform = cv2.getRotationMatrix2D((90, 40), 17, 1.3)
            transform[:, 2] += (65, 65)
            warp = cv2.warpAffine
        pixels = warp(np.asarray(source), transform, (320, 240), borderValue=(255, 255, 255))
        regions = TextRegions(
            [], warp(handwriting, transform, (320, 240), flags=cv2.INTER_NEAREST),
            warp(uncertain, transform, (320, 240), flags=cv2.INTER_NEAREST),
        )
        with Image.fromarray(pixels) as target:
            matcher = PageMatcher(target, text_regions=regions)
            reference = PageTemplate(source)
            matcher.alignments[reference] = (None, transform)
            area = RecognitionArea(number=1, page=1, x1=0, y1=0, x2=1, y2=1)
            template = AreaTemplate(source, area, reference=reference)
            with matcher.crop(
                template, prefer_handwriting=prefer_handwriting, source_type=source_type
            ) as crop:
                with crop.resize(source.size) as normalized:
                    result = np.asarray(normalized)
            assert result[30:40, 120:140].max() < 10  # Uncertain value survives.
            handwriting_body = result[30:40, 70:80]
            if source_type == "printed" and has_handwriting:
                assert handwriting_body.min() > 245
            else:
                assert handwriting_body.max() < 10
            printed = result[30:40, 20:30]
            if (
                source_type not in ("printed", "all")
                and (prefer_handwriting or source_type == "handwritten")
                and (has_handwriting or source_type == "handwritten")
            ):
                assert printed.min() > 245
            else:
                assert printed.max() < 10  # Automatic preference needs style evidence.


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("reverse", [False, True])
def test_regular_cursive_survives_beside_scanned_bold_labels(turns, reverse):
    source, polygons = reported_header()
    with source:
        pixels = np.asarray(source)
        width, height = source.size
        for _ in range(turns):
            polygons = np.stack((polygons[:, :, 1], width - 1 - polygons[:, :, 0]), axis=2)
            width, height = height, width
        with Image.fromarray(np.rot90(pixels, turns)) as rotated:
            regions = classify_text_regions(rotated, polygons[::-1] if reverse else polygons)
        selected = np.rot90(regions.handwriting, -turns) != 0
        ink = np.min(pixels, axis=2) < 128
        # Name, street, and city bodies, excluding the few strokes touching print.
        for box in [(15, 45, 655, 69), (15, 110, 315, 141), (20, 180, 360, 210)]:
            x1, y1, x2, y2 = box
            body = ink[y1:y2, x1:x2]
            assert np.count_nonzero(body & selected[y1:y2, x1:x2]) / body.sum() > 0.98
        # Bold address instructions must not replace the handwritten street.
        heading = ink[85:100, 35:880]
        assert np.count_nonzero(heading & selected[85:100, 35:880]) / heading.sum() < 0.02


def test_reported_name_and_address_are_preserved_in_saved_areas(tmp_path):
    source, polygons = reported_header()
    path = tmp_path / "header.png"
    with source:
        source.save(path)
    areas = [
        RecognitionArea(number=n, page=1, x1=0, y1=y1 / 220, x2=1, y2=y2 / 220)
        for n, (y1, y2) in enumerate([(0, 75), (75, 145), (145, 220)], 1)
    ]

    class Detector:
        def detect(self, image):
            return polygons

        def detect_regions(self, image):
            return classify_text_regions(image, polygons)

    received = []

    class OCR:
        def analyze(self, image):
            received.append(np.asarray(image).copy())
            return LayoutResult("captured", {})

    result = recognize_batch(
        str(path), [str(path)], areas, "*.png",
        layout=OCR(), text_detector=Detector(), save_areas=True,
    )
    assert result.rows[0].error is None
    with Image.open(tmp_path / "areas/header_areas.png") as saved:
        pixels = np.asarray(saved)
        np.testing.assert_array_equal(pixels, np.vstack(received))
        for y1, y2, right in [(45, 69, 655), (110, 141, 315), (180, 210, 360)]:
            assert np.count_nonzero(pixels[y1:y2, 20:right, 0] < 128) > 800
        assert np.count_nonzero(pixels[85:100, 35:880, 0] < 128) < 20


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


@pytest.mark.parametrize("kind", ["text", "number", "date"])
def test_batch_source_type_selects_print_or_handwriting_for_each_area(tmp_path, kind):
    page, polygons, base_areas = form()
    path = tmp_path / "mixed.png"
    with page:
        page.save(path)
    # Alternate sources on the same rectangle to catch filtering leaking from
    # one selection to the next; every area still uses the same page alignment.
    sources = ["handwritten", "printed", "handwritten", "all"]
    areas = [
        base_areas[0].model_copy(update={"number": n, "kind": kind, "source_type": source})
        for n, source in enumerate(sources, 1)
    ]

    class Detector:
        def detect(self, image):
            return polygons

        def detect_regions(self, image):
            return classify_text_regions(image, polygons)

    received = []

    class OCR:
        def analyze(self, image, *, kind="text"):
            pixels = np.asarray(image).copy()
            received.append(pixels)
            label = pixels[85:125, 25:220]
            writing = pixels[85:125, 300:550]
            if sources[len(received) - 1] == "printed":
                assert label.min() < 100
                assert np.count_nonzero(writing < 128) < 10
            elif sources[len(received) - 1] == "all":
                assert label.min() < 100
                assert np.count_nonzero(writing < 128) > 300
            else:
                assert label.min() == 255
                assert np.count_nonzero(writing < 128) > 300
            return LayoutResult({"text": "value", "number": "42", "date": "06.04.2026"}[kind], {})

    result = recognize_batch(
        str(path), [str(path)], areas, "*.png",
        layout=OCR(), text_detector=Detector(), save_areas=True,
    )
    assert result.rows[0].error is None
    assert [area.source_type for area in type(result).model_validate_json(
        result.model_dump_json()
    ).areas] == sources
    np.testing.assert_array_equal(received[0], received[2])
    with Image.open(tmp_path / "areas/mixed_areas.png") as saved:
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

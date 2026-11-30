from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from formextractor.area_matching import AreaTemplate, PageMatcher, PageTemplate
from formextractor.areas import RecognitionArea
from formextractor.form_alignment import RuledPage

SCAN_DATA = Path(__file__).parent / "data" / "form_alignment"


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
def test_independent_scans_share_alignment_for_all_header_fields(turns, monkeypatch):
    with (
        Image.open(SCAN_DATA / "template.png") as source_file,
        Image.open(SCAN_DATA / "target.png") as target_file,
        Image.open(SCAN_DATA / "template-mask.png") as source_mask,
        Image.open(SCAN_DATA / "target-mask.png") as target_mask,
        source_file.convert("RGB") as source,
        target_file.convert("RGB") as target,
        target.rotate(90 * turns, expand=True) as rotated,
    ):
        reference = PageTemplate(source)
        reference.mask = np.asarray(source_mask)
        matcher = PageMatcher(rotated)
        matcher.mask = np.rot90(np.asarray(target_mask), turns).copy()
        matcher.has_text = True
        def no_local_match(template):
            pytest.fail("All fields must use the verified shared page alignment")

        monkeypatch.setattr(matcher, "_feature_crop", no_local_match)
        monkeypatch.setattr(matcher, "_template_crop", no_local_match)
        boxes = [
            (175, 94, 587, 127), (175, 127, 587, 158), (175, 158, 587, 186),
            (375, 72, 468, 95), (495, 72, 583, 95), (586, 73, 624, 95),
            (582, 95, 720, 126), (582, 126, 720, 157),
        ]
        for number, (x1, y1, x2, y2) in enumerate(boxes, 1):
            area = RecognitionArea(
                number=number, page=1, x1=x1 / 784, y1=y1 / 1000,
                x2=x2 / 784, y2=y2 / 1000,
            )
            with matcher.crop(AreaTemplate(source, area, reference=reference)) as crop:
                assert np.count_nonzero(np.asarray(crop) < 128) > 10
        assert len(matcher.alignments) == 1
        _, actual = matcher.alignments[reference]
        # Corresponding printed frame corners, checked visually on both scans.
        landmarks = np.float32([
            [155, 94], [584, 94], [155, 183], [584, 183],
            [65, 495], [717, 495], [66, 943], [716, 943],
        ])
        expected = np.float32([
            [162, 80], [599, 93], [159, 171], [596, 183],
            [59, 486], [723, 505], [47, 942], [708, 961],
        ])
        landmarks *= (source.width / 784, source.height / 1000)
        expected *= (target.width / 776, target.height / 1000)
        width, height = target.size
        for _ in range(turns):
            expected = np.column_stack((expected[:, 1], width - 1 - expected[:, 0]))
            width, height = height, width
        mapped = cv2.transform(landmarks[None], actual)[0]
        assert np.linalg.norm(mapped - expected, axis=1).max() < 9


@pytest.mark.parametrize("kind", ["blank", "unrelated", "partial", "masked"])
def test_scan_verification_rejects_unverified_page_structure(kind, monkeypatch):
    from types import SimpleNamespace

    rng = np.random.default_rng(451)
    source = np.full((800, 600), 255, np.uint8)
    for _ in range(1000):
        x, y = rng.integers((10, 10), (580, 780))
        cv2.rectangle(source, (x, y), (x + 8, y + 5), 0, -1)
    target = source.copy()
    mask = np.full_like(source, 255)
    if kind == "blank":
        source[:] = target[:] = 255
    elif kind == "unrelated":
        target[:] = 255
        for _ in range(1000):
            x, y = rng.integers((10, 10), (580, 780))
            cv2.rectangle(target, (x, y), (x + 8, y + 5), 0, -1)
    elif kind == "partial":
        # Most of the page agrees, but a different bottom-right section does not.
        target[400:, 300:] = np.rot90(target[400:, 300:], 2)
    else:
        # Identical excluded handwriting and mask boundaries are not evidence.
        mask[source == 0] = 0
    with (
        Image.fromarray(source).convert("RGB") as source_image,
        Image.fromarray(target).convert("RGB") as target_image,
    ):
        reference = PageTemplate(source_image)
        matcher = PageMatcher(target_image)
        reference.mask = matcher.mask = mask
        # Exercise structural verification even if feature matching proposed
        # a pose from a shared portion of a different form.
        reference.features = ([], None)
        reference.ruled_page = SimpleNamespace(align=lambda target: None)
        matcher.ruled_page = SimpleNamespace()
        monkeypatch.setattr(
            matcher, "_feature_transform", lambda *args, **kwargs: np.eye(2, 3)
        )
        assert matcher._page_alignment(reference) is None


def ruled_form(changed=False):
    """Repetitive fields, with no distinctive graphics to provide SIFT anchors."""
    page = Image.new("RGB", (600, 800), "white")
    draw = ImageDraw.Draw(page)
    draw.line((40, 90, 280, 90), fill="black", width=2)
    draw.line((350, 60, 560, 60), fill="black", width=2)
    draw.line((350, 110, 560, 110), fill="black", width=2)
    draw.rectangle((40, 150, 560, 390), outline="black", width=2)
    draw.line((230, 150, 230, 390), fill="black", width=2)
    draw.line((410, 150, 410, 390), fill="black", width=2)
    draw.line((410, 190, 560, 190), fill="black", width=2)
    draw.line((410, 230, 560, 230), fill="black", width=2)
    draw.rectangle((40, 410, 560, 740), outline="black", width=2)
    for x in (125, 270, 360, 470):
        draw.line((x, 410, x, 740), fill="black", width=2)
    for y in range(450, 740, 35):
        draw.line((40, y, 560, y), fill="black", width=2)
    boxes = [(55, 465 + 35 * n, 110, 482 + 35 * n) for n in range(8)]
    for index, (x1, y1, _x2, _y2) in enumerate(boxes):
        draw.text(
            (x1 + 2, y1 + 2),
            f"{'NEW' if changed else 'OLD'} {index}",
            fill="blue" if changed else "black",
        )
    regions = np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]] for x1, y1, x2, y2 in boxes])
    return page, regions


def photograph(page, regions, corners, size):
    transform = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [599, 0], [599, 799], [0, 799]]), np.float32(corners)
    )
    pixels = cv2.warpPerspective(np.asarray(page), transform, size, borderValue=(45, 55, 40))
    polygons = cv2.perspectiveTransform(regions.reshape(1, -1, 2), transform).reshape(-1, 4, 2)
    return Image.fromarray(pixels), polygons, transform


@pytest.mark.parametrize("turns", [0, 1, 2, 3])
@pytest.mark.parametrize("cropped, shaded", [(False, False), (True, False), (True, True)])
def test_photographed_grid_keeps_all_changed_fields_aligned(turns, cropped, shaded, monkeypatch):
    page, regions = ruled_form()
    changed, _ = ruled_form(changed=True)
    source, source_regions, source_transform = photograph(
        page, regions, [(70, 80), (697, 55), (730, 920), (90, 940)], (800, 1000)
    )
    target, target_regions, target_transform = photograph(
        changed,
        regions,
        [(-8, -40), (620, -30), (590, 810), (-15, 800)]
        if cropped
        else [(110, 120), (755, 165), (690, 915), (65, 960)],
        (600, 800) if cropped else (850, 1050),
    )
    if shaded:
        # Brightness thresholding must not discard the darker header's ruling.
        brightness = np.linspace(0.65, 1.0, target.height)[:, None, None]
        pixels = (np.asarray(target) * brightness).astype(np.uint8)
        target.close()
        target = Image.fromarray(pixels)
    rotated = target.rotate(90 * turns, expand=True)
    rotation = np.eye(3)
    width, height = target.size
    for _ in range(turns):
        rotation = np.array([[0, 1, 0], [-1, 0, width - 1], [0, 0, 1]]) @ rotation
        width, height = height, width
    target_regions = cv2.perspectiveTransform(target_regions.reshape(1, -1, 2), rotation)
    matcher = PageMatcher(rotated, text_regions=target_regions.reshape(-1, 4, 2))
    if not cropped:

        def unexpected_fallback(reference):
            pytest.fail("A successful existing alignment must not use the cropped-form fallback")

        monkeypatch.setattr(matcher, "_cropped_form_alignment", unexpected_fallback)
    reference = PageTemplate(source, text_regions=source_regions)
    expected_transform = rotation @ target_transform @ np.linalg.inv(source_transform)
    for index, polygon in enumerate(source_regions):
        x1, y1 = polygon.min(axis=0) - 3
        x2, y2 = polygon.max(axis=0) + 3
        area = RecognitionArea(
            number=index + 1,
            page=1,
            x1=x1 / source.width,
            y1=y1 / source.height,
            x2=x2 / source.width,
            y2=y2 / source.height,
        )
        template = AreaTemplate(source, area, reference=reference)
        with matcher.crop(template) as crop:
            # The new blue values survive; the old template pixels cannot pass.
            rgb = np.asarray(crop).astype(float)
            assert (rgb[:, :, 2] - rgb[:, :, 0]).max() > 100
    assert len(matcher.alignments) == 1
    _, actual = matcher.alignments[reference]
    assert actual.shape == (3, 3)
    if cropped:
        assert matcher.ruled_page.quad is None
    actual_points = cv2.perspectiveTransform(source_regions.reshape(1, -1, 2), actual)
    expected_points = cv2.perspectiveTransform(source_regions.reshape(1, -1, 2), expected_transform)
    assert np.linalg.norm(actual_points - expected_points, axis=2).max() < 3
    for image in (page, changed, source, target, rotated):
        image.close()


@pytest.mark.parametrize("kind", ["blank", "unrelated", "symmetric"])
def test_paper_outline_alone_or_ambiguous_ruling_cannot_establish_alignment(kind):
    page, regions = ruled_form()
    other = Image.new("RGB", page.size, "white")
    draw = ImageDraw.Draw(other)
    if kind == "unrelated":
        for x in range(60, 560, 60):
            draw.line((x, 40, x, 760), fill="black", width=2)
        for y in range(40, 761, 60):
            draw.line((60, y, 540, y), fill="black", width=2)
    elif kind == "symmetric":
        for x in range(60, 541, 80):
            draw.line((x, 80, x, 720), fill="black", width=2)
        for y in range(80, 721, 80):
            draw.line((60, y, 540, y), fill="black", width=2)
        page.close()
        page = other.copy()
    corners = [(70, 80), (697, 55), (730, 920), (90, 940)]
    source, _, _ = photograph(page, regions, corners, (800, 1000))
    target, _, _ = photograph(other, regions, corners, (800, 1000))
    gray = cv2.cvtColor(np.asarray(source), cv2.COLOR_RGB2GRAY)
    target_gray = cv2.cvtColor(np.asarray(target), cv2.COLOR_RGB2GRAY)
    mask = np.full(gray.shape, 255, np.uint8)
    assert RuledPage(gray, mask).align(RuledPage(target_gray, mask)) is None
    for image in (page, other, source, target):
        image.close()


@pytest.mark.parametrize("kind", ["blank", "unrelated", "symmetric", "text"])
def test_ruling_fallback_rejects_missing_unrelated_or_ambiguous_structure(kind):
    page, regions = ruled_form()
    other = Image.new("RGB", page.size, "white")
    draw = ImageDraw.Draw(other)
    if kind in ("unrelated", "symmetric"):
        for x in range(60, 541, 80):
            draw.line((x, 80, x, 720), fill="black", width=2)
        for y in range(80, 721, 80):
            draw.line((60, y, 540, y), fill="black", width=2)
    elif kind == "text":
        # Long strokes inside detected text must not become ruling anchors.
        for polygon in regions:
            x1, y1 = polygon[0]
            x2, y2 = polygon[2]
            draw.line((x1 + 2, y1 + 4, x2 - 2, y1 + 4), fill="black", width=2)
    if kind == "symmetric":
        page.close()
        page = other.copy()
    reference = PageTemplate(page, text_regions=regions)
    matcher = PageMatcher(other, text_regions=regions)
    reference.ruled_page = RuledPage(reference.gray, reference.mask)
    matcher.ruled_page = RuledPage(matcher.gray, matcher.mask)
    assert matcher._cropped_form_alignment(reference) is None
    page.close()
    other.close()

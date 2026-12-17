"""Conservative decimal-mark evidence and OCR retries for numeric fields."""

import cv2
import numpy as np
from PIL import Image

from .field_images import field_image_variants


def decimal_mark_variants(image: Image.Image) -> list[tuple[str, np.ndarray]]:
    """Locate a low separator and retry its normalized ink at two resolutions."""
    for erosion in (1, 2, 3, 4):
        variants = _decimal_mark_variants(image, erosion)
        if variants:
            return variants
    return []


def _decimal_mark_variants(image: Image.Image, erosion: int):
    """Normalize a separate low comma/dot to a clear dot between digit bodies.

    Never infer a decimal from the number of digits. Require exactly one small
    low ink component between substantial characters, with a clear horizontal
    gap for a dot. Multiple marks and ambiguous geometry abstain.
    """
    gray = np.asarray(image.convert("L"))
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    # Thin bridges can join a handwritten comma to the preceding digit.
    # Erosion is used for locating the mark only; OCR retains the original ink.
    ink = cv2.erode(ink, np.ones((erosion, erosion), np.uint8))
    _, labels, stats, centers = cv2.connectedComponentsWithStats(ink, 8)
    components = stats[1:]
    if len(components) < 3:
        return []
    tallest = float(components[:, 3].max())
    bodies = [i for i in range(1, len(stats))
              if stats[i, 3] >= tallest * .6 and stats[i, 4] >= 8]
    if len(bodies) < 2:
        return []
    body_height = float(np.median(stats[bodies, 3]))
    baseline = float(np.median(stats[bodies, 1] + stats[bodies, 3]))
    body_area = float(np.median(stats[bodies, 4]))
    candidates = []
    for index, (_x, y, w, h, area) in enumerate(stats[1:], 1):
        if not (
            max(3, body_area * .015) <= area <= body_area * .4
            and 2 <= w <= body_height * .5
            and 2 <= h <= body_height * .65
            and y >= baseline - body_height * .4
            and baseline - body_height * .2 <= y + h <= baseline + body_height * .65
        ):
            continue
        left = [i for i in bodies if centers[i, 0] < centers[index, 0]]
        right = [i for i in bodies if centers[i, 0] > centers[index, 0]]
        if not left or not right:
            continue
        gap_left = max(stats[i, 0] + stats[i, 2] for i in left)
        gap_right = min(stats[i, 0] for i in right)
        if not 3 <= gap_right - gap_left <= body_height:
            continue
        if not gap_left - body_height * .3 <= centers[index, 0] <= gap_right:
            continue
        candidates.append((index, gap_left, gap_right))
    if len(candidates) != 1:
        return []
    index, left, right = candidates[0]
    normalized = gray.copy()
    # Remove the comma component including its antialiased fringe. Exclude all
    # other ink components so a neighbouring handwritten one remains intact.
    mark = cv2.dilate((labels == index).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    normalized[mark & ((labels == 0) | (labels == index))] = 255
    radius = max(1, min(round(body_height * .12), (right - left - 1) // 2))
    center = (round((left + right - 1) / 2), round(baseline - radius - 1))
    cv2.circle(normalized, center, radius, 0, -1)
    with Image.fromarray(normalized) as prepared:
        variants = field_image_variants(prepared)
    if len(variants) != 2:
        return []
    # Match the faint pen and the normalized dot's contrast. A black dot beside
    # pale gray digits biases the grayscale recognizer toward punctuation.
    binary = variants[1][1]
    with Image.fromarray(binary) as prepared:
        with prepared.resize(tuple(max(1, round(side * .5)) for side in prepared.size)) as small:
            return [("decimal_binary", binary), ("decimal_half_size", np.array(small))]

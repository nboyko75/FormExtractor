"""Visible decimal evidence at the end of a formatted text line."""

import re

import cv2
import numpy as np


def trailing_decimal_places(image):
    """Count separate final glyphs after a low comma, including a joined comma.

    A loop with a short tail on its lower right can be a zero touching a comma.
    A descending tail on the left (a nine), an isolated tail, and multiple
    possible marks are deliberately inconclusive.
    """
    gray = np.asarray(image.convert("L"))
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(ink)
    substantial = [i for i in range(1, len(stats)) if stats[i, 3] >= 10 and stats[i, 4] >= 20]
    if len(substantial) < 3:
        return None
    height = float(np.median(stats[substantial, 3]))
    baseline = float(np.median(stats[substantial, 1] + stats[substantial, 3]))
    right_edge = max(stats[i, 0] + stats[i, 2] for i in substantial)
    left_edge = min(stats[i, 0] for i in substantial)
    minimum_x = left_edge + (right_edge - left_edge) * .6
    candidates = []
    for i, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (x > minimum_x and 2 <= w <= height * .45 and 2 <= h <= height * .5
            and 3 <= area <= height * height * .15
            and baseline - height * .3 <= y < baseline + height * .3):
            candidates.append((float(centers[i, 0]), y, i))

    contours, hierarchy = cv2.findContours(ink, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is not None:
        for index, contour in enumerate(contours):
            parent = hierarchy[0, index, 3]
            if parent < 0 or cv2.contourArea(contour) < height * height * .05:
                continue
            hx, hy, hw, hh = cv2.boundingRect(contour)
            x, y, w, h = cv2.boundingRect(contours[parent])
            if x < minimum_x or hh < height * .35 or hw < height * .2:
                continue
            tail_top = hy + hh + max(1, round(height * .2))
            tail = ink[tail_top:y + h, x:x + w]
            tail_x = x
            right_fraction = .75
            # A preceding glyph can touch the zero above its baseline. Its
            # separate lower stroke must not widen or shift the comma tail.
            # Split only when a blank column separates it from the loop's tail.
            if (w > height and hx - x > height * .5
                and not np.any(tail[:, hx - x - 1])):
                tail = tail[:, hx - x:]
                tail_x = hx
                right_fraction = .7
            ys, xs = np.nonzero(tail)
            if (not len(xs) or not height * .15 <= len(tail) <= height * .65
                or np.mean(xs) + tail_x < hx + hw * right_fraction
                or xs.max() - xs.min() > height * .45):
                continue
            label = labels[y + h // 2, x + w // 2]
            candidates.append((float(np.mean(xs) + tail_x), tail_top, int(label)))

    plausible = []
    for mark_x, mark_y, mark_label in candidates:
        right = [i for i in substantial if stats[i, 0] > mark_x and stats[i, 3] >= height * .6]
        if not right:
            continue
        right.sort(key=lambda i: stats[i, 0])
        if stats[right[0], 0] - mark_x > height:
            continue
        # Each fractional digit must have its own substantial ink component.
        # Overlapping/fragmented bodies cannot establish the decimal position.
        if any(stats[i, 2] > height * 1.25 for i in right):
            continue
        if any(stats[a, 0] + stats[a, 2] >= stats[b, 0] for a, b in zip(right, right[1:])):
            continue
        left = [i for i in substantial if centers[i, 0] < mark_x and i != mark_label]
        if not left or mark_y < min(stats[i, 1] + stats[i, 3] for i in right) - height * .5:
            continue
        plausible.append((mark_x, len(right)))
    if not plausible:
        return None
    if max(x for x, _ in plausible) - min(x for x, _ in plausible) > height * .3:
        return None
    counts = {count for _, count in plausible}
    return counts.pop() if len(counts) == 1 else None


def restore_trailing_decimal(value, pattern, image):
    """Insert a format-allowed mark only where the image establishes its position."""
    suffix = re.search(r"[0-9]+$", value)
    if suffix is None or (suffix.start() and value[suffix.start() - 1] in ".,"):
        return value
    places = trailing_decimal_places(image)
    if places is None or places >= len(suffix[0]):
        return value
    position = len(value) - places
    choices = [value[:position] + mark + value[position:] for mark in ",."
               if re.fullmatch(pattern, value[:position] + mark + value[position:])]
    return choices[0] if choices else value

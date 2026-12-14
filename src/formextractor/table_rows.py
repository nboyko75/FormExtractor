"""Locate repeated field rows from the template's visible table ruling."""

from contextlib import closing
from pathlib import Path

import cv2
import numpy as np

from .documents import iter_pages
from .errors import ExtractionError


def _rule_ink(image):
    # Preview downsampling can leave thin borders lighter than a fixed cutoff.
    # Compare with the local paper shade to retain faint ruling on shaded scans.
    with image.convert("L") as gray:
        return cv2.adaptiveThreshold(
            np.asarray(gray), 1, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV, 31, 10,
        )


def _rules(ink, *, horizontal, coverage=.45):
    length = ink.shape[1] if horizontal else ink.shape[0]
    kernel = (max(12, round(length * .15)), 1) if horizontal else (
        1, max(12, round(length * .15))
    )
    lines = cv2.morphologyEx(
        ink, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel)
    )
    scores = lines.mean(axis=1 if horizontal else 0)
    pixels = np.flatnonzero(scores >= coverage)
    return [float(np.average(group, weights=scores[group])) for group in
            np.split(pixels, np.flatnonzero(np.diff(pixels) > 3) + 1) if len(group)]


def first_row_cells(image, table):
    """Find first-row cell interiors from visible ruling in a new table."""
    width, height = image.size
    x1 = max(0, int(table.x1 * width) - 2)
    y1 = max(0, int(table.y1 * height) - 2)
    x2 = min(width, round(table.x2 * width) + 2)
    y2 = min(height, round(table.y2 * height) + 2)
    if min(x2 - x1, y2 - y1) < 12:
        return []
    with image.crop((x1, y1, x2, y2)) as crop:
        ink = _rule_ink(crop)
    rows = _rules(ink, horizontal=True)
    if len(rows) < 2:
        return []
    top, bottom = rows[:2]
    if bottom - top < 5:
        return []
    # A cell border spans nearly the entire row; handwritten stems do not.
    columns = _rules(ink[round(top):round(bottom) + 1], horizontal=False, coverage=.8)
    cells = []
    for left, right in zip(columns, columns[1:], strict=False):
        bounds = {
            "x1": max(table.x1, (x1 + left + 2) / width),
            "x2": min(table.x2, (x1 + right - 2) / width),
            "y1": max(table.y1, (y1 + top + 2) / height),
            "y2": min(table.y2, (y1 + bottom - 2) / height),
        }
        if bounds["x2"] > bounds["x1"] and bounds["y2"] > bounds["y1"]:
            cells.append(bounds)
    return cells


def ruled_field_rows(image, table, fields):
    """Return normalized field boxes per row, or None for unverified ruling.

    The user's first-row boxes identify the data band, excluding table headers.
    Each subsequent row follows its own pair of rules, never accumulated pitch.
    Slightly overdrawn selections are clipped inside their cell's borders.
    """
    if not fields:
        return None
    width, height = image.size
    top = min(field.y1 for field in fields) * height
    bottom = max(field.y2 for field in fields) * height
    pitch = bottom - top
    x1 = max(0, int(table.x1 * width) - 2)
    x2 = min(width, round(table.x2 * width) + 2)
    y1 = max(0, int(table.y1 * height) - 2)
    y2 = min(height, round(table.y2 * height) + 2)
    if min(x2 - x1, y2 - y1) < 20 or pitch < 4:
        return None
    with image.crop((x1, y1, x2, y2)) as crop:
        ink = _rule_ink(crop)
    rules = [value + y1 for value in _rules(ink, horizontal=True)]
    center = (top + bottom) / 2
    first = next((index for index in range(len(rules) - 1)
                  if rules[index] < center < rules[index + 1]), None)
    if first is None:
        return None
    first_top, first_bottom = rules[first:first + 2]
    if max(abs(first_top - top), abs(first_bottom - bottom)) > pitch * .5:
        return None
    boundaries = rules[first:]
    if len(boundaries) < 3 or any(np.diff(boundaries) < max(5, pitch * .25)):
        return None
    # Only use a complete grid extending to the selected table's lower edge.
    # Partial/missing evidence keeps the historical unruled-table behavior.
    if abs(boundaries[-1] - table.y2 * height) > pitch * .5:
        return None
    data_ink = ink[max(0, round(first_top - y1)):]
    columns = [value + x1 for value in _rules(data_ink, horizontal=False)]
    rows = []
    for row_top, row_bottom in zip(boundaries, boundaries[1:], strict=False):
        boxes = []
        for field in fields:
            fractions = [np.clip((y * height - first_top) / (first_bottom - first_top), 0, 1)
                         for y in (field.y1, field.y2)]
            left, right = field.x1 * width, field.x2 * width
            tolerance = max(3, (right - left) * .12)
            if columns:
                near_left = min(columns, key=lambda x: abs(x - left))
                near_right = min(columns, key=lambda x: abs(x - right))
                if abs(near_left - left) <= tolerance:
                    left = max(left, near_left + 2)
                if abs(near_right - right) <= tolerance:
                    right = min(right, near_right - 2)
            new_top = max(row_top + 2, row_top + fractions[0] * (row_bottom - row_top))
            new_bottom = min(row_bottom - 2, row_top + fractions[1] * (row_bottom - row_top))
            if right <= left or new_bottom <= new_top:
                return None
            boxes.append({"x1": left / width, "x2": right / width,
                          "y1": new_top / height, "y2": new_bottom / height})
        rows.append(boxes)
    return rows


def template_table_rows(source, groups):
    """Inspect each required template page once, without loading OCR models."""
    found = {}
    numbers = sorted({table.page for table, _ in groups})
    try:
        with closing(iter_pages(Path(source), pages=",".join(map(str, numbers)))) as pages:
            for page in pages:
                for table, fields in groups:
                    if table.page == page.number:
                        rows = ruled_field_rows(page.image, table, fields)
                        if rows is not None:
                            found[table.number] = rows
    except ExtractionError:
        # The normal recognition path reports missing/unreadable template pages.
        return {}
    return found

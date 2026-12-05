"""Conservative visual separation of handwriting and printed form labels.

Paddle's detector supplies geometry, not a handwriting class. These heuristics
use ink colour and character regularity; ambiguous regions stay unclassified.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .errors import ExtractionError
from .field_images import remove_area_borders


@dataclass
class TextRegions:
    excluded: list[np.ndarray]
    handwriting: np.ndarray
    uncertain: np.ndarray | None = None

    def crop_mask(self):
        """Encode uncertain ink separately from evidence of handwriting.

        Both travel with the RGB pixels through registration. Leave a wide gap
        between levels so interpolation cannot promote uncertain ink to a
        positive handwriting classification.
        """
        if self.uncertain is None:
            return self.handwriting
        return np.maximum(self.handwriting, np.where(self.uncertain != 0, 64, 0).astype(np.uint8))


def _polygon(value):
    points = np.asarray(value, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 3 or not np.isfinite(points).all():
        raise ExtractionError("Invalid text detection polygon")
    return points


def _style(ink):
    """Classify sufficiently populated words; never infer style from OCR confidence."""
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    components = stats[1:count]
    if not len(components):
        return "unknown"
    tallest = components[:, cv2.CC_STAT_HEIGHT].max()
    components = components[
        (components[:, cv2.CC_STAT_HEIGHT] >= max(4, tallest * 0.35))
        & (components[:, cv2.CC_STAT_AREA] >= 6)
        & (components[:, cv2.CC_STAT_WIDTH] < components[:, cv2.CC_STAT_HEIGHT] * 8)
    ]
    if len(components) < 4:
        return "unknown"
    x, y, width, height, area = components.T.astype(float)
    typical = np.median(height)
    # Remove scan skew before comparing character alignment. Use the more
    # regular edge so both upright and upside-down text have the same decision.
    residuals = []
    for edge in (y, y + height):
        trend = np.polyval(np.polyfit(x + width / 2, edge, 1), x + width / 2)
        residual = np.abs(edge - trend)
        regular = residual <= max(2, np.median(residual) * 2.5)
        if np.count_nonzero(regular) >= 4:
            trend = np.polyval(
                np.polyfit((x + width / 2)[regular], edge[regular], 1), x + width / 2
            )
        residuals.append(np.median(np.abs(edge - trend)) / typical)
    alignment = min(residuals)
    variation = np.std(height) / typical
    levels = []
    for size in sorted(height):
        if not levels or size - levels[-1] > max(1.5, typical * 0.04):
            levels.append(size)
    # Joined pen strokes can have a very regular baseline and letter heights.
    # Their sparse ink distinguishes them from the dense joined characters in
    # scanned bold labels; regularity alone must not turn cursive into print.
    density = np.median(area / (width * height))
    cursive = width.max() > typical * 2 and (variation > 0.25 or density < 0.45)
    # Regular handwritten digits can share a baseline and height just like
    # print. Broad, sparse pen strokes still distinguish that population.
    cursive |= (
        density < 0.45 and np.median(width / height) > 0.9 and width.max() > typical * 1.5
    )
    # Bold scanned labels often have joined letters, leaving fewer components
    # and a less regular silhouette than clean typeset text.
    if density > 0.55 and len(components) >= 5 and alignment < 0.075 and variation < 0.2:
        return "printed"
    # Bold labels can join into only six character groups. Their uniform
    # heights and dense ink remain print evidence despite a noisy baseline.
    if density > 0.6 and len(components) >= 6 and alignment < 0.15 and variation < 0.2:
        return "printed"
    # At small scan sizes, rounding and joined letters can shift a bold
    # heading's fitted edge by up to two pixels. Keep the density/population
    # requirements so this tolerance does not classify sparse pen strokes.
    if (
        density > 0.6 and len(components) >= 8
        and alignment < max(0.15, 2 / typical) and variation < 0.35
    ):
        return "printed"
    # Partially detected bold headings can join into a few uneven groups.
    # Dense ink and a regular baseline still identify print; sparse cursive
    # must remain eligible as handwriting.
    if (
        density > 0.55 and len(components) >= 7 and alignment < 0.12
        and variation < 0.26 and not cursive
    ):
        return "printed"
    # Scanned print has more than three exact character heights because of
    # broken edges and joined letters. A long, regularly aligned population is
    # stronger evidence than counting those noisy height levels alone.
    if (
        len(components) >= 12
        and alignment < (0.075 if density > 0.55 else 0.06)
        and variation < 0.2
        and np.percentile(width, 80) < typical * 2
        and not cursive
    ):
        return "printed"
    if (
        (alignment > 0.065 and variation > 0.2)
        or (len(levels) >= 4 and variation > 0.12)
        or (len(levels) >= 5 and variation > 0.1)
        or cursive
    ):
        return "handwriting"
    joined_print = variation < 0.1 and width.max() < typical * 2.5
    if (
        alignment < 0.06
        and variation < 0.35
        and len(levels) <= 3
        and (width.max() < typical * 1.5 or joined_print)
    ):
        return "printed"
    return "unknown"


def _word_styles(ink):
    """Separate a heading and value when the detector merged them across a gap."""
    columns = np.flatnonzero(np.any(ink, axis=0))
    rows = np.flatnonzero(np.any(ink, axis=1))
    if not len(columns) or not len(rows):
        return []
    breaks = np.flatnonzero(np.diff(columns) > max(5, (rows[-1] - rows[0]) * 0.6)) + 1
    groups = np.split(columns, breaks)
    return [
        (int(group[0]), int(group[-1] + 1), _style(ink[:, group[0] : group[-1] + 1]))
        for group in groups
    ]


def _text_lines(ink):
    """Split stacked text without cutting ascenders, descenders, or pen strokes.

    Detector boxes may contain a small printed heading above a handwritten
    value. Classifying their combined character heights makes the heading look
    handwritten too. Group component centres, then assign whole components
    (including punctuation) to each line; a white gap is not required.
    """
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    substantial = np.flatnonzero(
        (stats[1:, cv2.CC_STAT_HEIGHT] >= 4) & (stats[1:, cv2.CC_STAT_AREA] >= 6)
        & (stats[1:, cv2.CC_STAT_WIDTH] < stats[1:, cv2.CC_STAT_HEIGHT] * 8)
    ) + 1
    if len(substantial) < 8:
        return [ink]
    # Bounding-box centres are independent of stroke thickness and ink density.
    middle = stats[:, cv2.CC_STAT_TOP] + stats[:, cv2.CC_STAT_HEIGHT] / 2
    typical = np.median(stats[substantial, cv2.CC_STAT_HEIGHT])
    remaining = substantial[np.argsort(middle[substantial])]
    line_centres = []
    while len(remaining) >= 4:
        positions = middle[remaining]
        radius = max(2, typical * 0.3)
        left = np.searchsorted(positions, positions - radius, side="left")
        right = np.searchsorted(positions, positions + radius, side="right")
        densest = int(np.argmax(right - left))
        if right[densest] - left[densest] < 4:
            break
        centre = np.median(positions[left[densest]:right[densest]])
        line_centres.append(centre)
        remaining = remaining[np.abs(middle[remaining] - centre) > typical * 0.9]
    if len(line_centres) < 2:
        return [ink]
    baselines = np.sort(line_centres)
    # Capitals and lowercase letters within one handwritten line can have
    # different centres. Require separation relative to both lines' heights.
    while len(baselines) > 1:
        assignment = np.argmin(np.abs(middle[substantial, None] - baselines), axis=1)
        heights = np.array([
            np.median(stats[substantial[assignment == index], cv2.CC_STAT_HEIGHT])
            for index in range(len(baselines))
        ])
        close = np.flatnonzero(np.diff(baselines) < np.maximum(heights[:-1], heights[1:]) * 0.7)
        if not len(close):
            break
        index = int(close[0])
        members = substantial[(assignment == index) | (assignment == index + 1)]
        baselines[index] = np.median(middle[members])
        baselines = np.delete(baselines, index + 1)
    if len(baselines) < 2:
        return [ink]
    membership = np.argmin(np.abs(middle[:, None] - baselines), axis=1)
    return [
        np.where((labels != 0) & (membership[labels] == index), ink, 0)
        for index in range(len(baselines))
    ]


def classify_text_regions(image: Image.Image, polygons) -> TextRegions:
    """Keep printed anchors, mask variable text, and record handwriting pixels.

    Colour is only used inside detected text. A coloured portion mixed with
    neutral print is isolated at pixel level, so a shared detection box does
    not send the printed heading to recognition along with the pen strokes.
    """
    rgb = np.asarray(image.convert("RGB"))
    handwriting = np.zeros(rgb.shape[:2], np.uint8)
    uncertain = np.zeros_like(handwriting)
    printed = np.zeros_like(handwriting)
    excluded = []
    for value in polygons:
        polygon = _polygon(value)
        box = cv2.boxPoints(cv2.minAreaRect(polygon))
        lengths = np.linalg.norm(np.roll(box, -1, axis=0) - box, axis=1)
        box = np.roll(box, -int(np.argmax(lengths)), axis=0)
        width = max(1, round(np.linalg.norm(box[1] - box[0])))
        height = max(1, round(np.linalg.norm(box[2] - box[1])))
        if min(width, height) < 4:
            excluded.append(polygon)
            continue
        destination = np.float32([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        transform = cv2.getPerspectiveTransform(box, destination)
        pixels = cv2.warpPerspective(rgb, transform, (width, height), borderValue=(255, 255, 255))
        with Image.fromarray(pixels) as field, remove_area_borders(field) as cleaned:
            gray = cv2.cvtColor(np.asarray(cleaned), cv2.COLOR_RGB2GRAY)
        _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        chroma = pixels.max(axis=2).astype(int) - pixels.min(axis=2).astype(int)
        coloured = (chroma > 45) & (gray < 210) & (ink != 0)
        selected = np.zeros_like(ink)
        uncertain_ink = np.zeros_like(ink)
        printed_ink = np.zeros_like(ink)
        # Require actual strokes, not isolated colour noise or scanner fringes.
        count, labels, stats, _ = cv2.connectedComponentsWithStats(coloured.astype(np.uint8), 8)
        valid = [i for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 8]
        coloured = np.isin(labels, valid) if valid else np.zeros_like(coloured)
        inverse = np.linalg.inv(transform)

        def preserve_nearby(part, inverse=inverse):
            # Detectors sometimes omit the first letter or final digits of a
            # line. Keep neighbouring ink along that line as uncertain, without
            # admitting unrelated labels/rules above and below it.
            points = cv2.findNonZero(part)
            if points is None:
                return
            x, y, w, h = cv2.boundingRect(points)
            margin = max(1, round(h * 0.05))
            region = np.float32([
                [x - h * 2, y - margin], [x + w + h * 2, y - margin],
                [x + w + h * 2, y + h + margin], [x - h * 2, y + h + margin],
            ])
            mapped = cv2.perspectiveTransform(region[None], inverse)[0]
            cv2.fillPoly(uncertain, [np.rint(mapped).astype(np.int32)], 255)

        def exclude(part, inverse=inverse):
            points = cv2.findNonZero(part)
            if points is None:
                return
            x, y, w, h = cv2.boundingRect(points)
            region = np.float32([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
            excluded.append(cv2.perspectiveTransform(region[None], inverse)[0])

        lines = _text_lines(ink)
        for line in lines:
            neutral = line.copy()
            neutral[coloured] = 0
            line_colour = coloured & (line != 0)
            words = _word_styles(line)
            styles = {style for _, _, style in words}
            if {"printed", "handwriting"} <= styles:
                for left, right, style in words:
                    if style == "printed":
                        printed_ink[:, left:right] |= line[:, left:right]
                        continue
                    part = np.zeros_like(line)
                    part[:, left:right] = line[:, left:right]
                    exclude(part)
                    if style == "handwriting":
                        selected |= part
                        preserve_nearby(part)
                    else:
                        uncertain_ink |= part
            elif line_colour.sum() >= 12 and _style(neutral) == "printed":
                selected[line_colour] = 255
                printed_ink |= neutral
                # The neutral part of this line remains a printed anchor.
                contours, _ = cv2.findContours(
                    line_colour.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                )
                for contour in contours:
                    part = np.zeros_like(line)
                    cv2.drawContours(part, [contour], -1, 255, cv2.FILLED)
                    exclude(part)
            else:
                # Distinct pen colour is evidence, but regular coloured print
                # must still be treated as print. Black ink uses the shape test.
                style = _style(line)
                if style == "printed":
                    printed_ink |= line
                    continue
                if len(lines) == 1:
                    excluded.append(polygon)
                else:
                    exclude(line)
                if (
                    style == "handwriting"
                    or line_colour.sum() >= max(12, np.count_nonzero(line) * 0.4)
                ):
                    selected[line != 0] = 255
                    preserve_nearby(line)
                else:
                    uncertain_ink |= line
        for mask, target in (
            (selected, handwriting), (uncertain_ink, uncertain), (printed_ink, printed)
        ):
            if not np.any(mask):
                continue
            # Retain antialiased pen edges without admitting distant print.
            mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
            restored = cv2.warpPerspective(
                mask, inverse, image.size, flags=cv2.INTER_NEAREST
            )
            target |= restored
    # Clear resampling fringes without expanding into dark pen strokes that
    # touch a printed heading. Apply once after combining all detections.
    fringe = cv2.dilate(printed, np.ones((3, 3), np.uint8))
    printed |= np.where(rgb.min(axis=2) >= 128, fringe, 0).astype(np.uint8)
    # A handwriting box can overlap the bottom of a printed heading. The
    # heading's classified ink must not re-enter through that second box.
    handwriting[printed != 0] = 0
    uncertain[printed != 0] = 0
    return TextRegions(excluded, handwriting, uncertain)


def table_border_mask(gray):
    """Recover long intersecting rules even where text boxes overlap a grid."""
    result = np.zeros_like(gray)
    lines = cv2.createLineSegmentDetector().detect(gray)[0]
    if lines is None:
        return result
    minimum = max(24, max(gray.shape) * 0.04)
    segments = [line for line in lines[:, 0] if np.linalg.norm(line[2:] - line[:2]) >= minimum]
    # Only crossing/joining lines qualify; underlines and long pen strokes alone
    # cannot restore masked text as matching evidence.
    for index, line in enumerate(segments):
        start, end = line[:2], line[2:]
        direction = end - start
        length = np.linalg.norm(direction)
        for other in segments[index + 1 :]:
            other_direction = other[2:] - other[:2]
            matrix = np.column_stack((direction, -other_direction))
            if abs(np.linalg.det(matrix)) < length * np.linalg.norm(other_direction) * 0.7:
                continue
            first, second = np.linalg.solve(matrix, other[:2] - start)
            tolerance = 5 / min(length, np.linalg.norm(other_direction))
            if -tolerance <= first <= 1 + tolerance and -tolerance <= second <= 1 + tolerance:
                for edge in (line, other):
                    cv2.line(
                        result,
                        tuple(np.rint(edge[:2]).astype(int)),
                        tuple(np.rint(edge[2:]).astype(int)),
                        255,
                        3,
                    )
    # Restrict restoration to actual dark rule pixels, not their neighbourhood.
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return cv2.bitwise_and(result, ink)

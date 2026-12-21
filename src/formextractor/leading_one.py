"""Verify a short leading pen stroke independently of the remaining number."""

import re

import cv2
import numpy as np
from PIL import Image

from .errors import ExtractionError
from .output import clean_recognized_text
from .paddle import LayoutResult
from .trocr import remove_clipped_line_fragments


def leading_stroke_splits(image):
    """Locate a short, narrow leading stroke; return at most three nearby cuts."""
    rgb = remove_clipped_line_fragments(image, numeric=True)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    bodies = [s for s in stats[1:] if s[3] >= 12 and s[4] >= 20]
    if not bodies:
        return rgb, []
    height = float(np.median([s[3] for s in bodies]))
    baseline = float(np.median([s[1] + s[3] for s in bodies]))
    left = min(s[0] for s in bodies)
    right = max(s[0] + s[2] for s in bodies)
    if right - left < height * 1.5:
        return rgb, []
    choices = []
    for cut in range(left + max(3, round(height * .15)),
                     left + max(4, round(height * .4))):
        _, _, parts, _ = cv2.connectedComponentsWithStats(ink[:, left:cut])
        if len(parts) < 2:
            continue
        x, y, w, h, area = max(parts[1:], key=lambda s: s[4])
        if (area >= 12 and height * .5 <= h <= height * .9 and h >= w * 2
                and y + h <= baseline - height * .1):
            choices.append((int(np.count_nonzero(ink[:, cut])), cut))
    return rgb, [cut for _, cut in sorted(choices)[:3]]


def recover_leading_one(reader, image, result, *, pattern, threshold):
    """Require two nearby splits reading 1 plus the unchanged suffix."""
    from .candidate_scoring import recognize_candidate

    value = result.markdown
    # Limit this fallback to weak positive multi-digit readings. A confidently
    # read number, a sign, or an existing leading one retains its usual path.
    if (not re.fullmatch(r'[2-9][0-9]+(?:[.,][0-9]+)?', value)
            or result.data.get('candidate_probability', 1) >= .3
            or not re.fullmatch(pattern, '1' + value)):
        return result
    rgb, cuts = leading_stroke_splits(image)
    evidence = []
    with Image.fromarray(rgb) as cleaned:
        for cut in cuts:
            try:
                with cleaned.crop((0, 0, cut, cleaned.height)) as prefix:
                    first = recognize_candidate(reader, prefix, kind='number', pattern=r'[0-9]+',
                                                threshold=threshold)
                if first.markdown != '1' or first.data['candidate_probability'] < .3:
                    continue
                with cleaned.crop((cut, 0, cleaned.width, cleaned.height)) as suffix:
                    rest = recognize_candidate(reader, suffix, kind='number', pattern=pattern,
                                               threshold=threshold)
                if clean_recognized_text(rest.markdown, kind='number') != clean_recognized_text(
                    value, kind='number',
                ):
                    continue
            except ExtractionError:
                continue
            evidence.append({'cut': cut, 'prefix': first.markdown, 'suffix': rest.markdown,
                             'prefix_probability': first.data['candidate_probability']})
            if len(evidence) == 2:
                return LayoutResult('1' + value, {
                    'engine': 'TrOCR', 'recognition_method': 'verified_leading_stroke',
                    'whole_field_reading': result.markdown,
                    'whole_field_diagnostics': result.data,
                    'leading_stroke_readings': evidence,
                })
    return result

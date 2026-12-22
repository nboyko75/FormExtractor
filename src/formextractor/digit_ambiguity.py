"""Conservative contrast retry for an isolated handwritten four/seven ambiguity."""

from PIL import ImageOps

from .errors import ExtractionError
from .paddle import LayoutResult


def _four_readings(data):
    # Cyrillic che is a common raw reading of an open handwritten four. Count
    # beam support before format repair merges these readings into one value.
    return sum(raw.strip() in ('4', 'ч', 'Ч')
               for raw in data.get('original_readings', []))


def recover_four(reader, image, result, *, pattern, threshold):
    """Retry an ambiguous 7 only when raw readings also support a four."""
    from .candidate_scoring import recognize_candidate

    values = {item['text'] for item in result.data.get('candidate_scores', [])}
    support = _four_readings(result.data)
    weak_four = (
        support == 1
        and 0 < result.data.get('candidate_confidence', 1) <= .75
    )
    if result.markdown != '7' or values != {'4', '7'} or not (support >= 2 or weak_four):
        return result
    try:
        with image.convert('L') as gray, ImageOps.autocontrast(gray) as contrasted:
            retry = recognize_candidate(reader, contrasted, kind='number', pattern=pattern,
                                        threshold=threshold)
    except ExtractionError:
        return result
    retry_support = _four_readings(retry.data)
    # With only one original four reading, require increased raw support and
    # a scored win against seven. Do not trust a singleton's confidence of one.
    competing_four = (
        weak_four and retry_support >= 2
        and {item['text'] for item in retry.data.get('candidate_scores', [])} == {'4', '7'}
    )
    strong_four = support >= 2 and retry_support >= 3
    if retry.markdown != '4' or not (strong_four or competing_four):
        return result
    return LayoutResult('4', {
        **retry.data,
        'recognition_method': 'four_seven_contrast_retry',
        'original_diagnostics': result.data,
        'original_value': result.markdown,
    })

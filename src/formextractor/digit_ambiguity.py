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
    """Retry only a 7 competing with 4 and supported by two raw four readings."""
    from .candidate_scoring import recognize_candidate

    values = {item['text'] for item in result.data.get('candidate_scores', [])}
    if result.markdown != '7' or values != {'4', '7'} or _four_readings(result.data) < 2:
        return result
    try:
        with image.convert('L') as gray, ImageOps.autocontrast(gray) as contrasted:
            retry = recognize_candidate(reader, contrasted, kind='number', pattern=pattern,
                                        threshold=threshold)
    except ExtractionError:
        return result
    # A singleton's relative confidence is always one. Require raw beam
    # agreement as well, rather than treating that confidence as certainty.
    if retry.markdown != '4' or _four_readings(retry.data) < 3:
        return result
    return LayoutResult('4', {
        **retry.data,
        'recognition_method': 'four_seven_contrast_retry',
        'original_diagnostics': result.data,
        'original_value': result.markdown,
    })

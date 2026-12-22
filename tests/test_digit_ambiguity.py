import pytest
from PIL import Image

from formextractor.digit_ambiguity import recover_four
from formextractor.errors import ExtractionError
from formextractor.paddle import LayoutResult


def reading(value, raw, values=('4', '7'), confidence=.71):
    return LayoutResult(value, {
        'original_readings': raw,
        'candidate_scores': [{'text': text} for text in values],
        'candidate_confidence': confidence,
    })


@pytest.mark.parametrize('raw,values,confidence', [
    (['7', '7.', '+', '7-'], ('7',), 1),
    (['7', '+', '1', '2'], ('1', '2', '7'), .9998),
    (['7', '4'], ('4', '7'), .95),
    (['7'], ('4', '7'), .71),
])
def test_other_sevens_do_not_retry(monkeypatch, raw, values, confidence):
    monkeypatch.setattr('formextractor.candidate_scoring.recognize_candidate',
                        lambda *a, **kw: pytest.fail('Unexpected retry'))
    original = reading('7', raw, values, confidence)
    with Image.new('L', (20, 20)) as image:
        assert recover_four(None, image, original, pattern='[0-9]+', threshold=.5) is original


@pytest.mark.parametrize('retry,expected', [
    (reading('4', ['ч', '4', '7', 'у']), '4'),
    (reading('4', ['4', '7', 't', 'у']), '7'),
    (reading('4', ['ч', '4'], ('4',), 1), '7'),
    (reading('4', ['ч', 'Ч', '4'], ('4',), 1), '7'),
    (reading('7', ['ч', '4', '7']), '7'),
])
def test_weak_four_requires_increased_support_and_competition(monkeypatch, retry, expected):
    original = reading('7', ['7', 't', '4', 'у'])
    calls = []

    def recognize(reader, image, **options):
        calls.append(options)
        return retry

    monkeypatch.setattr('formextractor.candidate_scoring.recognize_candidate', recognize)
    with Image.new('L', (20, 20)) as image:
        result = recover_four(None, image, original, pattern='[0-9]+', threshold=.5)
    assert result.markdown == expected
    assert calls == [{'kind': 'number', 'pattern': '[0-9]+', 'threshold': .5}]
    if expected == '4':
        assert result.data['original_value'] == '7'
        assert result.data['original_diagnostics'] is original.data
    else:
        assert result is original


def test_existing_strong_support_recovery_is_preserved(monkeypatch):
    original = reading('7', ['7', '4', 'ч'])
    retry = reading('4', ['4', 'ч', 'Ч'], ('4',), 1)
    monkeypatch.setattr('formextractor.candidate_scoring.recognize_candidate',
                        lambda *a, **kw: retry)
    with Image.new('L', (20, 20)) as image:
        assert recover_four(None, image, original, pattern='[0-9]+', threshold=.5).markdown == '4'


def test_retry_failure_preserves_original(monkeypatch):
    def fail(*args, **kwargs):
        raise ExtractionError('No valid candidate')

    monkeypatch.setattr('formextractor.candidate_scoring.recognize_candidate', fail)
    original = reading('7', ['7', '4'])
    with Image.new('L', (20, 20)) as image:
        assert recover_four(None, image, original, pattern='[0-9]+', threshold=.5) is original

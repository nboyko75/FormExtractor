import math
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from formextractor.candidate_scoring import candidate_confidences, select_candidate
from formextractor.errors import ExtractionError
from formextractor.settings import candidate_threshold, load_candidate_threshold, update_settings


def test_selects_most_likely_value_with_minimum_relative_confidence():
    candidates = [('high', math.log(.8)), ('medium', math.log(.4)), ('low', math.log(.02))]
    assert select_candidate(candidates, .5)[0] == 'high'
    assert select_candidate([('tiny', -1000), ('smaller', -1100)], .01)[0] == 'tiny'
    assert select_candidate([('1', math.log(.99))], .5)[0] == '1'


def test_confidence_equality_is_accepted_but_ambiguous_candidates_abstain():
    assert select_candidate([('a', -10), ('b', -10)], .5)[0] == 'a'
    with pytest.raises(ExtractionError, match='minimum confidence'):
        select_candidate([('a', -10), ('b', -10)], .6)
    with pytest.raises(ExtractionError):
        select_candidate([], .5)


def test_decimal_aliases_do_not_split_confidence_or_gain_votes():
    scores = [('75,0', math.log(.8)), ('75.0', math.log(.4)), ('175,0', math.log(.2))]
    confidence = candidate_confidences(scores)
    assert confidence['75,0'] == confidence['75.0'] == pytest.approx(.8)
    assert confidence['175,0'] == pytest.approx(.2)
    assert select_candidate(scores, .8)[0] == '75,0'


def test_threshold_error_reports_best_reading_and_both_confidence_values():
    with pytest.raises(ExtractionError) as error:
        select_candidate([('other', math.log(.4)), ('best', math.log(.6))], .8)
    message = str(error.value)
    assert "Nearest result: 'best'" in message
    assert 'Candidate confidence: 0.6' in message
    assert 'Required minimum confidence: 0.8' in message


def test_threshold_error_without_scores_reports_unavailable_result():
    with pytest.raises(ExtractionError) as error:
        select_candidate([('invalid', math.nan)], .5)
    assert 'Nearest result: unavailable' in str(error.value)
    assert 'Required minimum confidence: 0.5' in str(error.value)


def test_nonfinite_scores_never_supply_confidence():
    scores = [('nan', math.nan), ('infinite', math.inf), ('impossible', -math.inf)]
    with pytest.raises(ExtractionError, match='minimum confidence'):
        select_candidate(scores, .5)
    assert select_candidate([*scores, ('valid', -1000)], .9)[0] == 'valid'


@pytest.mark.parametrize('scores,expected', [
    ([('1', -0.009024930354034948)], '1'),
    ([('9', -0.005253857976751284)], '9'),
    ([('10', -0.0018733200635887826)], '10'),
    ([('3', -0.00914752317742282), ('33', -10.97598092073317)], '3'),
    ([('5', -0.00028927154783474205)], '5'),
    ([('5', -0.001074034210197074)], '5'),
    ([('5', -2.5865685676096914), ('6', -0.37438999751264096)], '6'),
    ([('5', -6.967141103550044), ('6', -0.0022942849729026085)], '6'),
    ([('7', -0.0005169280149888457)], '7'),
    ([('3', -0.00791345873207207)], '3'),
])
def test_test2_numeric_readings_are_not_rejected_or_replaced_by_weaker_beams(scores, expected):
    # Actual unmasked TrOCR scores from Test2_areas.png, Table1.Area1/Area2.
    assert select_candidate(scores, .5)[0] == expected


@pytest.mark.parametrize('text,pattern,ambiguous', [
    ('AB 20x2x032', r'AB \d+x\d+x\d+([.,]\d+)?', True),
    ('AB 10x2x04', r'AB \d+x\d+x\d+([.,]\d+)?', True),
    ('AB 1x4x09', r'AB \d+x\d+x\d+([.,]\d+)?', True),
    ('AB 20x2x0,32', r'AB \d+x\d+x\d+([.,]\d+)?', False),
    ('AB 20x2x32', r'AB \d+x\d+x\d+([.,]\d+)?', False),
    ('ID 0032', r'ID \d{4}', False),
    ('ID 0032', '*', False),
])
def test_format_retry_does_not_silently_drop_a_possible_decimal(text, pattern, ambiguous):
    from formextractor.candidate_scoring import _ambiguous_trailing_decimal

    assert _ambiguous_trailing_decimal(text, pattern) == ambiguous


@pytest.mark.parametrize('value', [0, .009, .901, 1, float('nan'), float('inf'), True])
def test_threshold_rejects_invalid_values(value):
    with pytest.raises(ValueError):
        candidate_threshold(value)


def test_settings_threshold_defaults_and_roundtrip(tmp_path):
    path = tmp_path / 'settings.json'
    assert load_candidate_threshold(path) == .5
    for value in [.01, .5, .9]:
        update_settings({'candidate_threshold': value}, path)
        assert load_candidate_threshold(path) == value
    update_settings({'candidate_threshold': 'bad'}, path)
    assert load_candidate_threshold(path) == .5


def test_recognizer_scores_valid_complete_candidates(monkeypatch):
    from PIL import Image

    from formextractor.candidate_scoring import recognize_candidate

    class Sequence:
        def __init__(self, ids):
            self.ids = ids

        def tolist(self):
            return self.ids

    class Processor:
        tokenizer = SimpleNamespace(eos_token_id=2)

        def __call__(self, **kwargs):
            return SimpleNamespace(pixel_values=SimpleNamespace(to=lambda device: 'pixels'))

        def batch_decode(self, tokens, **kwargs):
            return ['75,0', '175,0', 'bad', '999']

    def generate(**kwargs):
        assert kwargs['num_beams'] == kwargs['num_return_sequences'] == 4
        return [Sequence([0, 1, 2]), Sequence([0, 1, 2]),
                Sequence([0, 1, 2]), Sequence([0, 1])]

    reader = SimpleNamespace(_load=lambda: None, device='cpu', _processor=Processor(),
                             _model=SimpleNamespace(encoder=lambda **kwargs: 'encoded',
                                                    generate=generate))
    probabilities = {'75,0': .8, '75.0': .4, '175,0': .1, '175.0': .2}
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setattr('formextractor.candidate_scoring.score_text',
                        lambda model, processor, encoded, text, device:
                        math.log(probabilities[text]))
    with Image.new('RGB', (100, 40), 'black') as image:
        result = recognize_candidate(reader, image, kind='number', pattern=None, threshold=.5)
    assert result.markdown == '75,0'
    assert result.data['candidate_probability'] == pytest.approx(.8)
    assert result.data['candidate_confidence'] == pytest.approx(.8)
    assert len(result.data['candidate_scores']) == 4


@pytest.mark.parametrize('guided,eos,expected', [
    ('AB 12x2x0,4', True, 'AB 12x2x0,4'),
    ('AB 19x2x0,4', True, None),
    ('AB 12x2x0,4', False, None),
    ('AB 12x2x04', True, None),
])
def test_candidate_retry_uses_format_but_requires_complete_digit_evidence(
    monkeypatch, guided, eos, expected,
):
    from PIL import Image

    from formextractor.candidate_scoring import recognize_candidate

    constraint = object()
    calls = []

    class Processor:
        tokenizer = SimpleNamespace(eos_token_id=2)

        def __call__(self, **kwargs):
            return SimpleNamespace(pixel_values=SimpleNamespace(to=lambda device: 'pixels'))

        def batch_decode(self, tokens, **kwargs):
            return [guided if len(calls) == 2 else 'AC 12 x 2 x 0,4'] * 4

    def generate(**kwargs):
        calls.append(kwargs)
        complete = len(calls) == 1 or eos
        return [SimpleNamespace(tolist=lambda: [0, 1, 2] if complete else [0, 1])] * 4

    reader = SimpleNamespace(_load=lambda: None, device='cpu', _processor=Processor(),
                             _model=SimpleNamespace(encoder=lambda **kwargs: 'encoded',
                                                    generate=generate))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(inference_mode=nullcontext))
    monkeypatch.setattr('formextractor.candidate_scoring.format_token_constraint',
                        lambda pattern, tokenizer, **options: constraint)
    scored = []

    def score(model, processor, encoded, text, device):
        assert encoded == 'encoded'
        scored.append(text)
        return math.log(.1 if '.' in text else .2)

    monkeypatch.setattr('formextractor.candidate_scoring.score_text', score)
    with Image.new('RGB', (100, 40), 'black') as image:
        options = dict(kind='text_with_digits', pattern=r'AB \d+x\d+x\d+([.,]\d+)?',
                       threshold=.5)
        if expected:
            result = recognize_candidate(reader, image, **options)
            assert result.markdown == expected
            assert result.data['format_guided']
            assert len(scored) == 2
        else:
            decimal_error = guided.endswith('x04')
            message = 'decimal separator' if decimal_error else 'matches the field format'
            with pytest.raises(ExtractionError, match=message):
                recognize_candidate(reader, image, **options)
            assert len(scored) == 1
            if not decimal_error:
                assert scored == ['AC 12 x 2 x 0,4']
    assert len(calls) == 2
    assert calls[1]['prefix_allowed_tokens_fn'] is constraint

import math
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from formextractor.candidate_scoring import candidate_confidences, select_candidate
from formextractor.errors import ExtractionError
from formextractor.settings import candidate_threshold, load_candidate_threshold, update_settings


def test_highest_comparison_confidence_wins():
    scores = [('high', math.log(.8)), ('medium', math.log(.4)), ('low', math.log(.02))]
    assert select_candidate(scores, .5)[0] == 'high'
    assert select_candidate([('tiny', -1000), ('smaller', -1100)], .01)[0] == 'tiny'


def test_ties_and_empty_candidates_abstain_but_single_candidate_is_accepted():
    for scores in ([('a', -10), ('b', -10)], []):
        with pytest.raises(ExtractionError, match='comparison_confidence'):
            select_candidate(scores, .5)
    assert select_candidate([('only', -10)], .5)[0] == 'only'


def test_threshold_is_inclusive_and_nonfinite_scores_are_excluded():
    scores = [('a', math.log(.8)), ('b', math.log(.2)), ('invalid', float('nan'))]
    assert select_candidate(scores, .8)[0] == 'a'
    with pytest.raises(ExtractionError, match='at or above'):
        select_candidate(scores, .9)


def test_decimal_aliases_share_comparison_confidence():
    scores = [('75,0', math.log(.8)), ('75.0', math.log(.4)), ('175,0', math.log(.2))]
    confidence = candidate_confidences(scores)
    assert confidence['75,0'] == confidence['75.0'] == pytest.approx(.8)
    assert select_candidate(scores, .5)[0] == '75,0'
    assert select_candidate([('75,0', -1), ('75.0', -1)], .5)[0] == '75,0'


def test_threshold_error_includes_nearest_and_threshold():
    with pytest.raises(ExtractionError) as error:
        select_candidate([('a', -10), ('b', -10)], .4)
    assert "Nearest result: 'a'" in str(error.value)
    assert 'Candidate confidence: 0.5' in str(error.value)
    assert 'Comparison confidence threshold: 0.4' in str(error.value)


def test_decimal_variants_preserve_initials():
    from formextractor.candidate_scoring import _format_candidates

    assert _format_candidates(['Smith A.B.'], '[^0-9]+', 'text') == {'Smith A.B.'}
    assert _format_candidates(['8, 5'], r'[0-9]+[.,][0-9]+', 'number') == {'8,5', '8.5'}


def test_visible_decimal_is_restored_without_changing_digits():
    from pathlib import Path

    from PIL import Image

    from formextractor.text_decimal import restore_trailing_decimal
    from formextractor.trocr import remove_clipped_line_fragments

    path = Path(__file__).parent / 'fixtures/table_text_fragments/row4.png'
    with Image.open(path) as image, Image.fromarray(remove_clipped_line_fragments(image)) as crop:
        pattern = r'AB \d+x\d+x\d+([.,]\d+)?'
        assert restore_trailing_decimal('AB 20x2x032', pattern, crop) == 'AB 20x2x0,32'
        assert restore_trailing_decimal('ID 0032', r'ID \d{4}', crop) == 'ID 0032'


def test_numeric_crop_discards_clipped_previous_row_but_retains_sign_and_decimal():
    import numpy as np
    from PIL import Image, ImageDraw

    from formextractor.trocr import remove_clipped_line_fragments

    with Image.new('RGB', (120, 70), 'white') as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((50, 0, 58, 5), fill='black')  # clipped previous row
        draw.rectangle((40, 20, 49, 55), fill='black')
        draw.rectangle((70, 20, 79, 55), fill='black')
        draw.rectangle((20, 35, 30, 37), fill='black')  # minus
        draw.rectangle((58, 55, 60, 60), fill='black')  # comma
        before = np.array(image)
        cleaned = remove_clipped_line_fragments(image, numeric=True)
        assert np.all(cleaned[:6] == 255)
        np.testing.assert_array_equal(cleaned[20:], before[20:])
        np.testing.assert_array_equal(image, before)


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
    assert result.data['comparison_confidence'] == pytest.approx(.8)
    assert len(result.data['candidate_scores']) == 4


@pytest.mark.parametrize('guided,eos,expected', [
    ('AB 12x2x0,4', True, 'AB 12x2x0,4'),
    (['AB 12x2x04', 'AB 12x2x0,4'], True, 'AB 12x2x0,4'),
    ('AB 19x2x0,4', True, None),
    ('AB 12x2x0,4', False, None),
    ('AB 12x2x04', True, None),
])
def test_candidate_retry_uses_format_but_requires_complete_digit_evidence(
    monkeypatch, guided, eos, expected,
):
    from PIL import Image

    from formextractor.candidate_scoring import recognize_candidate

    monkeypatch.setattr('formextractor.candidate_scoring.select_candidate',
                        lambda scores, threshold: max(scores, key=lambda item: item[1]))
    constraint = object()
    calls = []

    class Processor:
        tokenizer = SimpleNamespace(eos_token_id=2)

        def __call__(self, **kwargs):
            return SimpleNamespace(pixel_values=SimpleNamespace(to=lambda device: 'pixels'))

        def batch_decode(self, tokens, **kwargs):
            if len(calls) == 2 and isinstance(guided, list):
                return guided * 2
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
            assert len(scored) == (3 if isinstance(guided, list) else 2)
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

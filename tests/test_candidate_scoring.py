import math
import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from formextractor.candidate_scoring import select_candidate
from formextractor.errors import ExtractionError
from formextractor.settings import candidate_threshold, load_candidate_threshold, update_settings


def test_selects_minimum_below_threshold_not_maximum():
    candidates = [('high', math.log(.8)), ('medium', math.log(.4)), ('low', math.log(.02))]
    assert select_candidate(candidates, .5)[0] == 'low'
    assert select_candidate([('tiny', -1000), ('smaller', -1100)], .01)[0] == 'smaller'


def test_equality_and_no_eligible_candidate_are_errors():
    with pytest.raises(ExtractionError, match='below the threshold'):
        select_candidate([('equal', math.log(.5)), ('above', math.log(.8))], .5)
    with pytest.raises(ExtractionError):
        select_candidate([], .5)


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
                        lambda model, processor, encoded, text, device: math.log(probabilities[text]))
    with Image.new('RGB', (100, 40), 'black') as image:
        result = recognize_candidate(reader, image, kind='number', pattern=None, threshold=.5)
    assert result.markdown == '175,0'
    assert result.data['candidate_probability'] == pytest.approx(.1)
    assert len(result.data['candidate_scores']) == 4

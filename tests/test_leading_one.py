from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw

from formextractor.leading_one import leading_stroke_splits, recover_leading_one
from formextractor.paddle import LayoutResult


def test_real_short_stroke_is_separable_without_inventing_one_in_suffix():
    root = Path(__file__).parent / 'fixtures/leading_one'
    with Image.open(root / '175.png') as image:
        assert leading_stroke_splits(image)[1][:2] == [122, 123]
    with Image.open(root / '75.png') as image:
        assert leading_stroke_splits(image)[1] == []


def test_stroke_geometry_rejects_minus_full_height_stroke_and_blank():
    for stroke in ('minus', 'full', 'blank'):
        with Image.new('RGB', (160, 80), 'white') as image:
            draw = ImageDraw.Draw(image)
            if stroke != 'blank':
                draw.rectangle((65, 20, 80, 60), fill='black')
                draw.rectangle((100, 20, 115, 60), fill='black')
                box = (30, 37, 48, 40) if stroke == 'minus' else (35, 20, 39, 60)
                draw.rectangle(box, fill='black')
            assert leading_stroke_splits(image)[1] == []


@pytest.mark.parametrize('prefix,suffix,probability,cuts,recovered', [
    ('1', '75.0', .7, [20, 21], True),
    ('1', '75,0', .7, [20, 21], True),
    ('1', '75.0', .7, [20], False),
    ('7', '75.0', .7, [20, 21], False),
    ('1', '15.0', .7, [20, 21], False),
    ('1', '75.0', .1, [20, 21], False),
])
def test_recovery_requires_two_prefix_readings_and_unchanged_suffix(
    monkeypatch, prefix, suffix, probability, cuts, recovered,
):
    import numpy as np

    original = LayoutResult('75,0', {'candidate_probability': .1})
    monkeypatch.setattr('formextractor.leading_one.leading_stroke_splits',
                        lambda image: (np.asarray(image), cuts))

    def recognize(reader, image, **options):
        first = image.width < 50
        return LayoutResult(prefix if first else suffix, {'candidate_probability': probability})

    monkeypatch.setattr('formextractor.candidate_scoring.recognize_candidate', recognize)
    with Image.new('RGB', (100, 50), 'white') as image:
        result = recover_leading_one(SimpleNamespace(), image, original,
                                     pattern=r'[0-9]+[.,][0-9]', threshold=.5)
    assert result.markdown == ('175,0' if recovered else '75,0')
    if recovered:
        assert len(result.data['leading_stroke_readings']) == 2
        assert result.data['whole_field_reading'] == '75,0'
        assert 'candidate_probability' not in result.data
    else:
        assert result is original


@pytest.mark.parametrize('value,probability,pattern', [
    ('175.0', .1, r'[0-9]+[.,][0-9]'),
    ('-75.0', .1, r'-?[0-9]+[.,][0-9]'),
    ('75.0', .9, r'[0-9]+[.,][0-9]'),
    ('75.0', .1, r'[0-9]{2}[.,][0-9]'),
])
def test_recovery_keeps_signs_existing_one_confident_values_and_format(
    monkeypatch, value, probability, pattern,
):
    def unexpected(image):
        raise AssertionError('Recovery should not run')

    monkeypatch.setattr('formextractor.leading_one.leading_stroke_splits', unexpected)
    original = LayoutResult(value, {'candidate_probability': probability})
    assert recover_leading_one(None, None, original, pattern=pattern, threshold=.5) is original

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from formextractor.text_decimal import restore_trailing_decimal, trailing_decimal_places
from formextractor.trocr import remove_clipped_line_fragments


@pytest.mark.parametrize('row,places', [(1, None), (2, None), (3, None), (4, 2),
                                       (5, None), (6, None), (7, 1)])
def test_test2_description_decimal_positions(row, places):
    path = Path(__file__).parent / f'fixtures/table_text_fragments/row{row}.png'
    with Image.open(path) as image:
        with Image.fromarray(remove_clipped_line_fragments(image)) as cleaned:
            assert trailing_decimal_places(cleaned) == places


def test_joined_zero_comma_preserves_digits_and_respects_format():
    path = Path(__file__).parent / 'fixtures/table_text_fragments/row7.png'
    with Image.open(path) as image:
        with Image.fromarray(remove_clipped_line_fragments(image)) as cleaned:
            value = 'КСПП3П 1х4х09'
            pattern = r'КСПП3П \dх\dх\d+([.,]\d+)?'
            assert restore_trailing_decimal(value, pattern, cleaned) == 'КСПП3П 1х4х0,9'
            assert restore_trailing_decimal(value, r'КСПП3П \dх\dх\d+', cleaned) == value
            for separator in ',.':
                punctuated = f'КСПП3П 1х4х0{separator}9'
                assert restore_trailing_decimal(punctuated, pattern, cleaned) == punctuated
            # The final nine's descender alone is not evidence of a comma.
            ImageDraw.Draw(cleaned).rectangle((234, 39, 241, 48), fill='white')
            assert trailing_decimal_places(cleaned) is None
            assert restore_trailing_decimal(value, pattern, cleaned) == value

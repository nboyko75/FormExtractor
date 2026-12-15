from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageOps

from formextractor.trocr import line_crops, remove_clipped_line_fragments

SAMPLE = Path(__file__).parent / "data/text_fields/haysyn/area4_name.png"


@pytest.mark.parametrize("row,main_top", [(1, 11), (2, 20), (3, 20), (4, 21),
                                         (5, 16), (6, 7), (7, 13)])
def test_table_description_does_not_recognize_top_fragments_as_a_line(row, main_top):
    path = Path(__file__).parent / f"fixtures/table_text_fragments/row{row}.png"
    with Image.open(path) as image:
        before = np.array(image)
        after = remove_clipped_line_fragments(image)
        np.testing.assert_array_equal(after[main_top:], before[main_top:])
        np.testing.assert_array_equal(image, before)
        lines = list(line_crops(image))
        try:
            assert len(lines) == 1
            assert lines[0].width > 200
        finally:
            for line in lines:
                line.close()


@pytest.mark.parametrize("symbol", ["+", "-"])
def test_leading_sign_on_text_baseline_is_preserved(symbol):
    with Image.new("RGB", (260, 60), "white") as image:
        draw = ImageDraw.Draw(image)
        draw.line((5, 30, 20, 30), fill="black", width=3)
        if symbol == "+":
            draw.line((12, 23, 12, 37), fill="black", width=3)
        for x in range(35, 240, 25):
            draw.rectangle((x, 15, x + 15, 45), outline="black", width=3)
        np.testing.assert_array_equal(remove_clipped_line_fragments(image), np.asarray(image))


@pytest.mark.parametrize("flip", [False, True])
def test_reported_name_keeps_letters_and_dots_but_removes_other_row(flip):
    with Image.open(SAMPLE) as source:
        image = ImageOps.flip(source) if flip else source.copy()
    with image:
        before = np.array(image)
        after = remove_clipped_line_fragments(image)
        # The complete name, initials, dots and descenders are untouched.
        np.testing.assert_array_equal(after[:, :1000], before[:, :1000])
        assert np.asarray(Image.fromarray(after).convert("L"))[:, 1000:].min() >= 220
        np.testing.assert_array_equal(np.asarray(image), before)
        lines = list(line_crops(image))
        try:
            assert len(lines) == 1
            assert 330 < lines[0].width < 400
        finally:
            for line in lines:
                line.close()


@pytest.mark.parametrize("marks", ["dots", "ellipsis", "letters", "short", "multiline"])
def test_legitimate_edge_ink_is_preserved(marks):
    with Image.new("RGB", (250, 60), "white") as image:
        draw = ImageDraw.Draw(image)
        if marks != "short":
            for x in (10, 40, 70):
                top, bottom = (30, 59) if marks == "multiline" else (15, 49)
                draw.rectangle((x, top, x + 15, bottom), fill="black")
        if marks == "dots":
            for x in (16, 46, 76):
                draw.rectangle((x, 0, x + 3, 3), fill="black")
        elif marks == "ellipsis":
            for x in (130, 138, 146):
                draw.rectangle((x, 57, x + 2, 59), fill="black")
        elif marks == "letters":
            for x in (130, 170):
                draw.ellipse((x, 25, x + 20, 59), outline="black", width=3)
        elif marks == "short":
            draw.rectangle((200, 54, 205, 59), fill="black")
        else:
            draw.rectangle((100, 0, 115, 24), fill="black")
            draw.rectangle((170, 56, 180, 59), fill="black")
            draw.rectangle((230, 56, 240, 59), fill="black")
        np.testing.assert_array_equal(remove_clipped_line_fragments(image), np.asarray(image))

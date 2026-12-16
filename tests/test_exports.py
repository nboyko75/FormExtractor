import csv
import io

import pytest

from formextractor.areas import BatchResult, BatchRow, RecognitionArea, batch_text
from formextractor.exports import delimited_text, export_contents, export_rows
from formextractor.localization import Translator


@pytest.mark.parametrize("area_name", [None, "Total | amount"])
def test_export_edited_table_preserves_escaped_cells_and_empty_columns(area_name):
    result = BatchResult(
        source="scan.png",
        language="en",
        file_mask="*",
        areas=[RecognitionArea(number=n, page=1, x1=0, y1=0, x2=1, y2=1) for n in (1, 2)],
        columns=[1, 2],
        rows=[BatchRow(file="scan.png", values=["pipe | and slash \\", "original"])],
    )
    tr = Translator()
    result.areas[0].name = area_name
    header = ["File", area_name or "Area 1", "Area 2"]
    assert export_rows(result, batch_text(result, tr), tr)[0] == header
    text = batch_text(result, tr).replace("original", "reviewed")
    rows = export_rows(result, text, tr)
    assert rows == [header, ["scan.png", "pipe | and slash \\", "reviewed"]]
    assert list(csv.reader(io.StringIO(delimited_text(rows, ",")))) == rows
    assert export_rows(result, "|File|Area 1|Area 2|\n|---|---|---|\n|scan.png||done|\n", tr) == [
        ["File", "Area 1", "Area 2"],
        ["scan.png", "", "done"],
    ]


@pytest.mark.parametrize("suffix", [".txt", ".json", ".xlsx"])
def test_export_error_report_includes_table_errors_without_duplicates(tmp_path, suffix):
    result = BatchResult(
        source="scan.png", language="en", file_mask="*", areas=[], columns=[],
        rows=[
            BatchRow(file="scan.png", values=[], error="Area 1: unreadable\nTry again"),
            BatchRow(file="good.png", values=[]),
        ],
    )
    table = result.model_copy(deep=True)
    table.rows.append(BatchRow(file="інший.png", values=[], error="Area 2: no match"))
    result.tables["Table1"] = table
    destination = tmp_path / f"reviewed.scan{suffix}"
    contents = export_contents(result, destination, Translator())
    assert destination in contents
    assert contents[tmp_path / "scan.png_errors.txt"] == (
        "scan.png: Area 1: unreadable\nTry again\n"
    )
    assert contents[tmp_path / "інший.png_errors.txt"] == "інший.png: Area 2: no match\n"
    assert tmp_path / "good.png_errors.txt" not in contents


@pytest.mark.parametrize("suffix", [".txt", ".json", ".xlsx"])
def test_export_without_errors_has_no_error_report(tmp_path, suffix):
    result = BatchResult(
        source="scan.png", language="en", file_mask="*", areas=[], columns=[],
        rows=[BatchRow(file="scan.png", values=[])],
    )
    destination = tmp_path / f"results{suffix}"
    assert set(export_contents(result, destination, Translator())) == {destination}


def test_text_export_includes_filenames_and_keeps_one_line_per_table_row(tmp_path):
    result = BatchResult(
        source="scan.png", language="en", file_mask="*",
        areas=[RecognitionArea(number=1, page=1, x1=0, y1=0, x2=1, y2=1)],
        columns=[1], rows=[
            BatchRow(file="scan.png", values=['first\r\nsecond; "quoted"']),
            BatchRow(file="other.png", values=[None]),
            BatchRow(file="other.png", values=["third\rfourth\nfifth"]),
        ],
    )
    result.tables["Table1"] = result.model_copy(deep=True)
    destination = tmp_path / "results.txt"
    contents = export_contents(result, destination, Translator(), delimiter=";")
    for path in (destination, tmp_path / "results_table1.txt"):
        text = contents[path]
        assert len(text.splitlines()) == 4
        assert list(csv.reader(io.StringIO(text), delimiter=";")) == [
            ["File", "Area 1"], ["scan.png", 'first second; "quoted"'],
            ["other.png", ""], ["other.png", "third fourth fifth"],
        ]
        assert "scan.png" in text
        assert "other.png" in text

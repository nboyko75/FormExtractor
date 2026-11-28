import csv
import io

import pytest

from formextractor.areas import BatchResult, BatchRow, RecognitionArea, batch_text
from formextractor.exports import delimited_text, export_rows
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

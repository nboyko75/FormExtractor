import csv
import io

from formextractor.areas import BatchResult, BatchRow, RecognitionArea, batch_text
from formextractor.exports import delimited_text, export_rows
from formextractor.localization import Translator


def test_export_edited_table_preserves_escaped_cells_and_empty_columns():
    result = BatchResult(
        source="scan.png",
        language="en",
        file_mask="*",
        areas=[RecognitionArea(number=n, page=1, x1=0, y1=0, x2=1, y2=1) for n in (1, 2)],
        columns=[1, 2],
        rows=[BatchRow(file="scan.png", values=["pipe | and slash \\", "original"])],
    )
    tr = Translator()
    text = batch_text(result, tr).replace("original", "reviewed")
    rows = export_rows(result, text, tr)
    assert rows == [["File", "Area 1", "Area 2"], ["scan.png", "pipe | and slash \\", "reviewed"]]
    assert list(csv.reader(io.StringIO(delimited_text(rows, ",")))) == rows
    assert export_rows(result, "|File|Area 1|Area 2|\n|---|---|---|\n|scan.png||done|\n", tr) == [
        ["File", "Area 1", "Area 2"],
        ["scan.png", "", "done"],
    ]

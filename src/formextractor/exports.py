"""Export the reviewed results as delimited text or an Excel workbook."""

import csv
import io
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell

from .areas import BatchResult, batch_text


def export_rows(result, text: str, tr) -> list[list[str | None]]:
    if isinstance(result, BatchResult):
        # Use original values when the preview is unchanged: the display flattens
        # line breaks and pads cells, whereas exports should retain the data.
        if text == batch_text(result, tr):
            errors = any(row.error for row in result.rows)
            header = [tr("file")] + [tr("area_number", number=n) for n in result.columns]
            if errors:
                header.append(tr("batch_error"))
            return [header] + [
                [Path(row.file).name, *row.values] + ([row.error] if errors else [])
                for row in result.rows
            ]
        rows = []
        for line in text.splitlines():
            if not line.strip():
                continue
            # Match escaped characters before splitting on unescaped pipes.
            inner = line.strip()
            if inner.startswith("|") and inner.endswith("|"):
                inner = inner[1:-1]
            cells = [""]
            for token in re.findall(r"\\.|[^|\\]+|\||\\$", inner):
                if token == "|":
                    cells.append("")
                else:
                    cells[-1] += token
            cells = [cell.strip() for cell in cells]
            if cells and all(re.fullmatch(r":?-+:?", cell) for cell in cells):
                continue
            rows.append(
                [
                    re.sub(r"\\([\\|t])", lambda m: "\t" if m[1] == "t" else m[1], cell)
                    for cell in cells
                ]
            )
        return rows
    return [
        line.split(" | ") if " | " in line else line.split(": ", 1) for line in text.splitlines()
    ]


def delimited_text(rows: list[list[str | None]], delimiter: str) -> str:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, delimiter=delimiter, lineterminator="\r\n")
    writer.writerows(rows)
    return stream.getvalue()


def excel_content(rows: list[list[str | None]]) -> bytes:
    workbook = Workbook(write_only=True)
    sheet = workbook.create_sheet("Results")
    for row in rows:
        cells = []
        for value in row:
            cell = WriteOnlyCell(sheet, value=value)
            # OCR values are strings, including identifiers and formula-like text.
            cell.data_type = "s"
            cells.append(cell)
        sheet.append(cells)
    stream = io.BytesIO()
    workbook.save(stream)
    workbook.close()
    return stream.getvalue()

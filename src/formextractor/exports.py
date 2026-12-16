"""Export the reviewed results as delimited text or an Excel workbook."""

import csv
import io
import re
from pathlib import Path

from openpyxl import Workbook
from openpyxl.cell import WriteOnlyCell

from .areas import BatchResult, batch_headers, batch_text
from .output import to_text


def export_rows(result, text: str, tr) -> list[list[str | None]]:
    if isinstance(result, BatchResult):
        # Use original values when the preview is unchanged: the display flattens
        # line breaks and pads cells, whereas exports should retain the data.
        if text == batch_text(result, tr):
            errors = any(row.error for row in result.rows)
            header = batch_headers(result, tr)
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


def excel_content(
    rows: list[list[str | None]],
    tables: dict[str, list[list[str | None]]] | None = None,
) -> bytes:
    workbook = Workbook(write_only=True)
    for name, sheet_rows in [("Results", rows), *(tables or {}).items()]:
        sheet = workbook.create_sheet(name)
        for row in sheet_rows:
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


def export_contents(
    result, destination: Path, tr, *, delimiter: str = ",",
) -> dict[Path, str | bytes]:
    """Prepare every output before writing, independent of the selected results tab."""
    tables = result.tables if isinstance(result, BatchResult) else {}

    def rows(value):
        text = batch_text(value, tr) if isinstance(value, BatchResult) else to_text(value)
        return export_rows(value, text, tr)

    contents: dict[Path, str | bytes] = {}
    if isinstance(result, BatchResult):
        errors = {}

        def collect_errors(batch):
            for row in batch.rows:
                if row.error:
                    errors.setdefault((row.file, row.error), None)
            for table in batch.tables.values():
                collect_errors(table)

        collect_errors(result)
        for file, error in errors:
            error_path = destination.with_name(f"{Path(file).name}_errors.txt")
            contents[error_path] = contents.get(error_path, "") + f"{file}: {error}\n"
        if destination in contents:
            raise ValueError("Output path conflicts with an input document's error report")

    if destination.suffix.lower() == ".xlsx":
        contents[destination] = excel_content(rows(result), {
            name: rows(table) for name, table in tables.items()
        })
        return contents
    outputs = {destination: result}
    for index, table in enumerate(tables.values(), 1):
        path = destination.with_name(f"{destination.stem}_table{index}{destination.suffix}")
        outputs[path] = table
    if destination.suffix.lower() == ".json":
        contents.update({
            path: value.model_dump_json(indent=2) + "\n" for path, value in outputs.items()
        })
    else:
        for path, value in outputs.items():
            text_rows = rows(value)
            text_rows = [
                [" ".join(cell.splitlines()) if cell is not None else None for cell in row]
                for row in text_rows
            ]
            contents[path] = delimited_text(text_rows, delimiter)
    return contents

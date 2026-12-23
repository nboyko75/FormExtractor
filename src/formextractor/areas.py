"""Numbered, page-specific recognition templates and tabular batch results."""

import fnmatch
import json
import math
import os
import tempfile
from collections import Counter
from collections.abc import Callable
from contextlib import closing
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw
from pydantic import Field, field_validator, model_validator

from .area_matching import AreaTemplate, PageMatcher, PageTemplate
from .documents import IMAGE_EXTENSIONS, iter_pages
from .errors import ExtractionError
from .field_formats import fit_field_format
from .field_images import remove_area_borders
from .output import clean_recognized_text, validate_output_path
from .paddle import PaddleLayout, PaddleTextDetector
from .recognition_types import AREA_FORMATS, AreaKind, AreaSourceType, validate_area_format
from .schema import StrictModel
from .table_rows import template_table_rows


class RecognitionArea(StrictModel):
    number: int = Field(ge=1)
    name: str | None = None
    page: int = Field(ge=1)
    kind: AreaKind = "text"
    format: str | None = None
    source_type: AreaSourceType = "handwritten"
    x1: float = Field(ge=0, le=1, allow_inf_nan=False)
    y1: float = Field(ge=0, le=1, allow_inf_nan=False)
    x2: float = Field(ge=0, le=1, allow_inf_nan=False)
    y2: float = Field(ge=0, le=1, allow_inf_nan=False)

    @field_validator("format")
    @classmethod
    def valid_format(cls, value):
        return validate_area_format(value) if value is not None else None

    @property
    def recognition_format(self) -> str:
        return self.format if self.format is not None else AREA_FORMATS[self.kind]

    def validate_value(self, value: str) -> str:
        pattern = validate_area_format(self.recognition_format)
        corrected = fit_field_format(value, pattern)
        if corrected is None:
            raise ExtractionError(f"Recognized value {value!r} does not match format {pattern!r}")
        if self.kind == "date":
            # A regex alone cannot reject dates such as 31 February.
            clean_recognized_text(corrected, kind="date")
        return corrected

    def recognized_value(self, recognized) -> str:
        # Repair before number parsing or digit removal can discard an OCR letter.
        if self.kind == "text" and self.format is None:
            return self.validate_value(recognized.area_value(kind=self.kind))
        raw = recognized.area_value(kind="text_with_digits")
        corrected = fit_field_format(raw, self.recognition_format)
        if corrected is not None:
            corrected = self.validate_value(corrected)
            normalized = clean_recognized_text(corrected, kind=self.kind)
            # Preserve custom precision/separators if normalization violates the format.
            if fit_field_format(normalized, self.recognition_format) == normalized:
                return normalized
            return corrected
        return self.validate_value(recognized.area_value(kind=self.kind))

    @model_validator(mode="after")
    def positive_size(self) -> "RecognitionArea":
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("Recognition areas must have positive width and height")
        return self

    def pixel_box(self, width: int, height: int) -> tuple[int, int, int, int]:
        return (
            math.floor(self.x1 * width),
            math.floor(self.y1 * height),
            math.ceil(self.x2 * width),
            math.ceil(self.y2 * height),
        )


def table_groups(areas, *, strict=True):
    """Assign fields by full containment, rejecting ambiguous nested tables."""
    areas = sorted(areas, key=lambda area: area.number)
    tables = [area for area in areas if area.kind == "table"]
    groups = {table.number: [] for table in tables}
    for field in areas:
        if field.kind == "table":
            continue
        owners = [table for table in tables if table.page == field.page
                  and table.x1 <= field.x1 and field.x2 <= table.x2
                  and table.y1 <= field.y1 and field.y2 <= table.y2]
        if len(owners) > 1 and strict:
            raise ExtractionError("A field must belong to only one table.")
        if owners:
            groups[owners[0].number].append(field)
    return [(table, groups[table.number]) for table in tables]


def main_areas(areas):
    members = {field.number for _, fields in table_groups(areas) for field in fields}
    return [area for area in areas if area.kind != "table" and area.number not in members]


def name_table_areas(areas):
    for area in areas:
        if area.name and area.name.startswith("Table") and ".Area" in area.name:
            area.name = None
    for index, (table, fields) in enumerate(table_groups(areas, strict=False), 1):
        table.name = f"Table{index}"
        for column, field in enumerate(fields, 1):
            field.name = f"Table{index}.Area{column}"


class BatchRow(StrictModel):
    file: str
    values: list[str | None]
    error: str | None = None


class BatchResult(StrictModel):
    source: str
    mode: Literal["areas"] = "areas"
    model: str = "PP-StructureV3"
    language: str
    file_mask: str
    areas: list[RecognitionArea]
    columns: list[int]
    rows: list[BatchRow]
    tables: dict[str, "BatchResult"] = Field(default_factory=dict)

    @model_validator(mode="after")
    def rectangular(self) -> "BatchResult":
        numbers = sorted(area.number for area in self.areas)
        if len(set(numbers)) != len(numbers) or self.columns != numbers:
            raise ValueError("Columns must contain the unique area numbers in ascending order")
        if any(len(row.values) != len(numbers) for row in self.rows):
            raise ValueError("Every file row must contain one value per recognition area")
        return self


def source_key(source: Path) -> str:
    return os.path.normcase(str(source.resolve()))


def read_areas(value) -> list[RecognitionArea]:
    """Recover valid regions from serialized data without letting stale data break import."""
    result = {}
    for item in value if isinstance(value, list) else []:
        try:
            area = RecognitionArea.model_validate(item)
        except ValueError:
            continue
        result.setdefault(area.number, area)
    return sorted(result.values(), key=lambda area: area.number)


def area_definition_path(source: Path) -> Path:
    return source.with_name(source.stem + "_areas.json")


def load_area_definitions(source: Path) -> list[RecognitionArea] | None:
    """Load portable definitions strictly; None means no sidecar exists."""
    path = area_definition_path(source)
    try:
        contents = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError:
        return None
    try:
        value = json.loads(contents)
        if not isinstance(value, dict) or value.get("version") != 1:
            raise ValueError("Unsupported area definition format")
        items = value.get("areas")
        if not isinstance(items, list):
            raise ValueError("Expected an areas list")
        areas = [RecognitionArea.model_validate(item) for item in items]
        if len({area.number for area in areas}) != len(areas):
            raise ValueError("Duplicate area numbers")
        return sorted(areas, key=lambda area: area.number)
    except ValueError as exc:
        raise ExtractionError(f"Invalid area definition file: {path}: {exc}") from exc


def save_area_definitions(source: Path, areas: list[RecognitionArea]) -> None:
    """Atomically save all pages' areas beside the source, without machine paths."""
    destination = area_definition_path(source)
    value = {"version": 1, "areas": [area.model_dump() for area in areas]}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def matching_files(
    source: Path, mask: str, *, folder: Path | None = None, include_subfolders: bool = False
) -> list[Path]:
    patterns = [pattern.strip() for pattern in mask.split(";") if pattern.strip()]
    if not patterns or any(any(char in pattern for char in "/\\:") for pattern in patterns):
        raise ExtractionError("Use filename masks such as *.pdf or *.png;*.jpg, without folders.")
    folder = folder.resolve() if folder is not None else source.resolve().parent
    if not folder.is_dir():
        raise ExtractionError(f"Input folder does not exist: {folder}")
    candidates = folder.rglob("*") if include_subfolders else folder.iterdir()
    return sorted(
        (
            path.resolve()
            for path in candidates
            if path.is_file()
            and not path.name.casefold().endswith("_areas.png")
            and path.suffix.lower() in IMAGE_EXTENSIONS | {".pdf"}
            and any(
                fnmatch.fnmatchcase(path.name.casefold(), pattern.casefold())
                for pattern in patterns
            )
        ),
        key=lambda path: (path.name.casefold(), path.name, str(path).casefold(), str(path)),
    )


def area_image_path(source: Path) -> Path:
    return source.parent / "areas" / (source.stem + "_areas.png")


def _save_area_image(destination: Path, crops: dict[int, Image.Image], *, names=None) -> None:
    """Stack only matched crops and atomically publish one PNG per source file."""
    numbers = sorted(crops)
    ordered = [crops[number] for number in numbers]
    width = max(crop.width for crop in ordered)
    label_height = 20 if names else 0
    if names:
        width = max(width, max(len(names[number]) * 7 + 8 for number in numbers))
    height = sum(crop.height + label_height for crop in ordered)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with Image.new("RGB", (width, height), "white") as combined:
            top = 0
            for number, crop in zip(numbers, ordered, strict=True):
                if names:
                    ImageDraw.Draw(combined).text((4, top + 3), names[number], fill="black")
                    top += label_height
                combined.paste(crop, (0, top))
                top += crop.height
            with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
                temporary = Path(handle.name)
                combined.save(handle, format="PNG")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def recognize_batch(
    source: str,
    sources: list[str],
    areas: list[RecognitionArea],
    mask: str,
    *,
    language: str = "en",
    save_areas: bool = False,
    layout=None,
    text_detector=None,
    on_file: Callable[[str], None] | None = None,
    on_row: Callable[[BatchRow], None] | None = None,
    on_table: Callable[[str, BatchResult], None] | None = None,
    on_section: Callable[[str | None], None] | None = None,
    _area_sections: dict[int, str] | None = None,
    _table_cell_numbers: frozenset[int] = frozenset(),
) -> BatchResult:
    """Locate, orient, and recognize each template area, publishing partial rows."""
    if not areas:
        raise ExtractionError("Add at least one recognition area before recognizing.")
    if not sources:
        raise ExtractionError("No supported files match the file mask.")
    groups = table_groups(areas)
    if groups:
        name_table_areas(areas)
        ruled_rows = template_table_rows(source, groups)
        regular = main_areas(areas)
        expanded = list(regular)
        mappings = []
        next_number = max(area.number for area in areas) + 1
        for table, fields in groups:
            if not fields:
                raise ExtractionError(
                    f"{table.name}: define the first row areas before recognizing."
                )
            top = min(field.y1 for field in fields)
            bottom = max(field.y2 for field in fields)
            if max(field.y1 for field in fields) >= min(field.y2 for field in fields):
                raise ExtractionError(f"{table.name}: all fields must describe the same first row.")
            pitch = bottom - top
            count = math.floor((table.y2 - bottom + 1e-9) / pitch) + 1
            detected = ruled_rows.get(table.number)
            if detected is not None:
                count = len(detected)
            table_rows = []
            for row_index in range(count):
                numbers = []
                for column, field in enumerate(fields):
                    bounds = detected[row_index][column] if detected is not None else {
                        "y1": field.y1 + row_index * pitch,
                        "y2": min(table.y2, field.y2 + row_index * pitch),
                    }
                    repeated = field.model_copy(
                        update={
                            "number": next_number,
                            "name": field.name if row_index == 0 else (
                                f"{field.name}.Row{row_index + 1}"
                            ),
                            **bounds,
                        }
                    )
                    expanded.append(repeated)
                    numbers.append(next_number)
                    next_number += 1
                table_rows.append(numbers)
            mappings.append((table, fields, table_rows))

        def publish(row):
            ordered_numbers = sorted(area.number for area in expanded)
            values = dict(zip(ordered_numbers, row.values, strict=True))
            if on_table is not None:
                for table, fields, table_rows in mappings:
                    on_table(table.name, BatchResult(
                        source=source, language=language, file_mask=mask,
                        areas=fields, columns=[field.number for field in fields],
                        rows=[BatchRow(file=row.file, values=[values[n] for n in numbers],
                                       error=row.error) for numbers in table_rows],
                    ))
            if on_row is not None:
                on_row(
                    row.model_copy(
                        update={
                            "values": [
                                values[a.number] for a in sorted(regular, key=lambda a: a.number)
                            ]
                        }
                    )
                )

        raw = recognize_batch(
            source,
            sources,
            expanded,
            mask,
            language=language,
            save_areas=save_areas,
            layout=layout,
            text_detector=text_detector,
            on_file=on_file,
            on_row=publish,
            on_section=on_section,
            _area_sections={
                number: table.name
                for table, _, rows in mappings for numbers in rows for number in numbers
            },
            _table_cell_numbers=frozenset(
                number for _, _, table_rows in mappings for row in table_rows for number in row
            ),
        )
        lookup = {number: index for index, number in enumerate(raw.columns)}
        result = BatchResult(
            source=source,
            language=language,
            file_mask=mask,
            areas=sorted(regular, key=lambda a: a.number),
            columns=sorted(a.number for a in regular),
            rows=[],
        )
        result.rows = [
            row.model_copy(update={"values": [row.values[lookup[n]] for n in result.columns]})
            for row in raw.rows
        ]
        for table, fields, table_rows in mappings:
            fields = sorted(fields, key=lambda a: a.number)
            result.tables[table.name] = BatchResult(
                source=source,
                language=language,
                file_mask=mask,
                areas=fields,
                columns=[field.number for field in fields],
                rows=[
                    BatchRow(
                        file=row.file,
                        values=[row.values[lookup[n]] for n in numbers],
                        error=row.error,
                    )
                    for row in raw.rows
                    for numbers in table_rows
                ],
            )
        return result
    ordered = sorted(areas, key=lambda area: area.number)
    if len({area.number for area in ordered}) != len(ordered):
        raise ExtractionError("Recognition area numbers must be unique")
    if layout is None:
        from .recognition import FieldRecognizer

        layout = FieldRecognizer(lang=language)
    analyze_area = getattr(layout, "analyze_area", layout.analyze)
    if text_detector is None:
        text_detector = getattr(layout, "text_detector", None) or PaddleTextDetector()
    detect_regions = getattr(text_detector, "detect_regions", text_detector.detect)
    required_pages = {area.page for area in ordered}
    templates = {}
    orientation_references = {}
    template_errors = {}
    try:
        with closing(iter_pages(Path(source))) as pages:
            for page in pages:
                if page.number in required_pages:
                    orientation_references[page.number] = PageTemplate(page.image)
                text_regions = (
                    detect_regions(page.image) if page.number in required_pages else ()
                )
                reference = (
                    PageTemplate(page.image, text_regions=text_regions)
                    if page.number in required_pages
                    else None
                )
                for area in ordered:
                    if area.page == page.number:
                        crop_area = area
                        if area.number in _table_cell_numbers:
                            # Expand the source crop, not its white canvas. Physical page
                            # size remains correct after rendering limits and rotation.
                            height_mm = (page.size_mm[1] if page.size_mm is not None
                                         else page.image.height * 25.4 / 200)
                            crop_area = area.model_copy(update={
                                "y2": min(1.0, area.y2 + 1.0 / height_mm),
                            })
                        templates[area.number] = AreaTemplate(
                            page.image, crop_area, reference=reference,
                        )
                if page.number >= max(required_pages):
                    break
    except Exception as exc:
        template_errors = {area.number: str(exc) for area in ordered}
    prepare_areas = getattr(layout, "prepare_areas", None)
    if templates and not template_errors and prepare_areas is not None:
        prepare_areas(ordered)
    rows = []
    output_counts = (
        Counter(source_key(area_image_path(Path(name))) for name in sources) if save_areas else {}
    )
    for filename in sources:
        if on_file is not None:
            on_file(filename)
        row = BatchRow(file=filename, values=[None] * len(ordered))
        errors = []
        seen = set()
        crops = {}
        try:
            with closing(iter_pages(Path(filename))) as pages:
                for page in pages:
                    seen.add(page.number)
                    if page.number not in required_pages:
                        continue
                    orientation_reference = orientation_references.get(page.number)
                    with (
                        PageMatcher(page.image).orient_to(orientation_reference)
                        if orientation_reference is not None else page.image.copy()
                    ) as oriented:
                        matcher = PageMatcher(oriented, text_regions=detect_regions(oriented))
                    for index, area in enumerate(ordered):
                        if area.page != page.number:
                            continue
                        if on_section is not None:
                            on_section((_area_sections or {}).get(area.number))
                        try:
                            if area.number in template_errors:
                                raise ExtractionError(template_errors[area.number])
                            template = templates.get(area.number)
                            if template is None:
                                raise ExtractionError(f"Missing template page: {area.page}")
                            with (
                                matcher.crop(
                                    template, source_type=area.source_type,
                                    remove_bottom_border=area.number in _table_cell_numbers,
                                ) as matched_crop,
                                remove_area_borders(matched_crop) as crop,
                            ):
                                if save_areas:
                                    crops[area.number] = crop.copy()
                                # Date-part segmentation uses the original box to
                                # exclude headings, then removes its rules before OCR.
                                options = (
                                    {"original_image": matched_crop}
                                    if area.kind == "date" and isinstance(layout, PaddleLayout)
                                    else {}
                                )
                                if isinstance(layout, PaddleLayout):
                                    options["source_type"] = area.source_type
                                if ((area.format is not None
                                     or getattr(layout, "candidate_threshold", None) is not None)
                                    and getattr(layout, "supports_field_format", False)):
                                    options["field_format"] = area.recognition_format
                                recognized = (
                                    analyze_area(crop, **options)
                                    if area.kind == "text"
                                    else analyze_area(crop, kind=(
                                        "number" if area.kind == "integer" else area.kind
                                    ), **options)
                                )
                                row.values[index] = area.recognized_value(recognized)
                        except Exception as exc:
                            errors.append(f"{area.name or f'Area {area.number}'}: {exc}")
                            row.error = "; ".join(errors)
                        if on_row is not None:
                            on_row(row.model_copy(deep=True))
                    if page.number >= max(required_pages):
                        break
            missing = sorted(required_pages - seen)
            if missing:
                errors.append("Missing template pages: " + ", ".join(map(str, missing)))
        except Exception as exc:
            errors.append(str(exc))
        try:
            if crops:
                destination = area_image_path(Path(filename))
                if output_counts[source_key(destination)] > 1:
                    raise ExtractionError("Multiple input files have the same areas image filename")
                for input_name in [source, *sources]:
                    validate_output_path(destination, Path(input_name))
                names = ({area.number: area.name or f"Area{area.number}" for area in ordered}
                         if _table_cell_numbers else None)
                _save_area_image(destination, crops, names=names)
        except Exception as exc:
            errors.append(f"Cannot save areas image: {exc}")
        finally:
            for crop in crops.values():
                crop.close()
        row.error = "; ".join(errors) or None
        rows.append(row)
        if on_row is not None:
            on_row(row.model_copy(deep=True))
    return BatchResult(
        source=source,
        language=language,
        file_mask=mask,
        areas=ordered,
        columns=[area.number for area in ordered],
        rows=rows,
    )


def batch_headers(result: BatchResult, tr) -> list[str]:
    """Use template names in column order, with localized defaults for unnamed areas."""
    names = {area.number: area.name for area in result.areas}
    headers = [tr("file")] + [
        names[number] or tr("area_number", number=number) for number in result.columns
    ]
    if any(row.error for row in result.rows):
        headers.append(tr("batch_error"))
    return headers


def batch_text(result: BatchResult, tr) -> str:
    """An editable Markdown table with multiline values flattened to one row per file."""

    def cell(value: str | None) -> str:
        return (
            (value or "")
            .replace("\\", "\\\\")
            .replace("|", "\\|")
            .replace("\r\n", "\n")
            .replace("\n", " ")
            .replace("\r", " ")
            .replace("\t", "\\t")
        )

    columns = batch_headers(result, tr)
    errors = any(row.error for row in result.rows)
    table = [columns, ["---"] * len(columns)]
    for row in result.rows:
        values = [Path(row.file).name, *row.values]
        if errors:
            values.append(row.error)
        table.append(values)
    escaped = [[cell(value) for value in row] for row in table]
    widths = [max(len(row[index]) for row in escaped) for index in range(len(columns))]
    escaped[1] = ["-" * width for width in widths]
    return (
        "\n".join(
            "| "
            + " | ".join(value.ljust(width) for value, width in zip(row, widths, strict=True))
            + " |"
            for row in escaped
        )
        + "\n"
    )

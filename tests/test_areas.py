from pathlib import Path

import pymupdf
import pytest
from PIL import Image, ImageDraw

from formextractor.areas import (
    BatchResult,
    RecognitionArea,
    area_definition_path,
    batch_text,
    load_area_definitions,
    matching_files,
    read_areas,
    recognize_batch,
    save_area_definitions,
)
from formextractor.errors import ExtractionError
from formextractor.localization import Translator
from formextractor.paddle import LayoutResult
from formextractor.settings import load_settings, save_language, update_settings


def area(number=1, page=1, x1=0.0, x2=0.5):
    return RecognitionArea(number=number, page=page, x1=x1, y1=0.0, x2=x2, y2=1.0)


@pytest.mark.parametrize("kind,expected", [("text", "AB"), ("text_with_digits", "A12B3")])
@pytest.mark.parametrize("fallback", [False, True])
def test_text_digit_filter_in_batch(image_path, no_text_detector, kind, expected, fallback):
    class OCR:
        def analyze(self, image, *, kind="text"):
            return LayoutResult(
                "<img>" if fallback else "<b>A12B3</b>",
                {"overall_ocr_res": {"rec_texts": ["A12B3"]}},
            )

    selected = area().model_copy(update={"kind": kind})
    assert RecognitionArea.model_validate_json(selected.model_dump_json()) == selected
    result = recognize_batch(
        str(image_path), [str(image_path)], [selected], "*",
        layout=OCR(), text_detector=no_text_detector,
    )
    assert result.rows[0].error is None
    assert result.rows[0].values == [expected]


def test_portable_area_definitions_round_trip_and_clear(tmp_path):
    source = tmp_path / "form.scan.pdf"
    assert area_definition_path(source).name == "form.scan_areas.json"
    assert load_area_definitions(source) is None
    areas = [area(), area(2, page=3)]
    areas[1].name = "Адреса"
    areas[1].kind = "date"
    areas[1].source_type = "all"
    save_area_definitions(source, areas)
    assert load_area_definitions(source) == areas
    assert "Адреса" in area_definition_path(source).read_text(encoding="utf-8")
    save_area_definitions(source, [])
    assert load_area_definitions(source) == []


@pytest.mark.parametrize("contents", ['broken', '{}', '{"version":1,"areas":[{}]}'])
def test_invalid_portable_definitions_are_reported(tmp_path, contents):
    source = tmp_path / "scan.png"
    path = area_definition_path(source)
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ExtractionError, match="Invalid area definition file"):
        load_area_definitions(source)
    assert path.read_text(encoding="utf-8") == contents


def test_failed_portable_save_preserves_previous_definitions(tmp_path, monkeypatch):
    source = tmp_path / "scan.png"
    save_area_definitions(source, [area()])

    def fail(*args):
        raise PermissionError("read only")

    monkeypatch.setattr("formextractor.areas.os.replace", fail)
    with pytest.raises(PermissionError):
        save_area_definitions(source, [])
    assert load_area_definitions(source) == [area()]
    assert list(tmp_path.iterdir()) == [area_definition_path(source)]


class ColorOCR:
    def __init__(self):
        self.sizes = []

    def analyze(self, image, *, kind="text_with_digits"):
        self.sizes.append(image.size)
        colors = image.getcolors()
        assert len(colors) == 1, "Pixels outside the selected area reached recognition"
        return LayoutResult(markdown=str(colors[0][1]), data={})


def test_batch_uses_area_recognition_when_available(image_path, no_text_detector):
    class AreaOCR:
        def analyze(self, image):
            pytest.fail("Selected fields must use the area fallback")

        def analyze_area(self, image):
            return LayoutResult("Dundee", {})

    result = recognize_batch(
        str(image_path), [str(image_path)], [area()], "*",
        layout=AreaOCR(), text_detector=no_text_detector,
    )
    assert result.rows[0].values == ["Dundee"]
    assert result.rows[0].error is None


def test_batch_crops_only_areas_scales_coordinates_and_orders_columns(tmp_path, no_text_detector):
    for name, size in [("b.png", (240, 160)), ("a.png", (120, 80))]:
        with Image.new("RGB", size, "red") as image:
            ImageDraw.Draw(image).rectangle((size[0] // 2, 0, size[0], size[1]), fill="green")
            image.save(tmp_path / name)
    source = tmp_path / "a.png"
    sources = matching_files(source, "*.png")
    layout = ColorOCR()
    notices = []
    result = recognize_batch(
        str(source),
        list(map(str, sources)),
        [a.model_copy(update={"kind": "text_with_digits"})
         for a in (area(3), area(1, x1=0.5, x2=1.0))],
        "*.png",
        language="uk",
        layout=layout,
        text_detector=no_text_detector,
        on_file=lambda filename: notices.append((filename, len(layout.sizes))),
    )
    assert result.columns == [1, 3]
    assert [Path(row.file).name for row in result.rows] == ["a.png", "b.png"]
    assert all(row.values == ["(0, 128, 0)", "(255, 0, 0)"] for row in result.rows)
    assert layout.sizes == [(60, 80), (60, 80), (120, 160), (120, 160)]
    assert notices == [(str(sources[0]), 0), (str(sources[1]), 2)]
    assert result.language == "uk"
    assert BatchResult.model_validate_json(result.model_dump_json()) == result
    text = batch_text(result, Translator())
    lines = [[cell.strip() for cell in line.split("|")[1:-1]] for line in text.splitlines()]
    assert lines[0] == ["File", "Area 1", "Area 3"]
    assert lines[2] == ["a.png", "(0, 128, 0)", "(255, 0, 0)"]


def test_batch_missing_pages_and_unreadable_files_do_not_stop_other_files(
    tmp_path, no_text_detector
):
    good = tmp_path / "good.pdf"
    with pymupdf.open() as document:
        document.new_page(width=120, height=80)
        document.new_page(width=120, height=80)
        document.save(good)
    short = tmp_path / "short.png"
    Image.new("RGB", (120, 80), "white").save(short)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a PDF")
    result = recognize_batch(
        str(good),
        list(map(str, [broken, short, good])),
        [area(1), area(2, page=2)],
        "*",
        layout=ColorOCR(),
        text_detector=no_text_detector,
    )
    assert result.rows[0].error and result.rows[0].values == [None, None]
    assert result.rows[1].error == "Missing template pages: 2"
    assert result.rows[1].values[0] and result.rows[1].values[1] is None
    assert result.rows[2].error is None and all(result.rows[2].values)
    assert "Error" in batch_text(result, Translator()).splitlines()[0]


@pytest.mark.parametrize(
    "recognized, expected",
    [
        ('<div style="text-align: center;">00123</div>', "00123"),
        ("# 00123", "00123"),
        ("#00123", "00123"),
        ("########00123", "00123"),
        ("# # 00123", "00123"),
        ("\u00a0#00123", "00123"),
        ("#First\n ##Second", "First\nSecond"),
        ("### ІСВ 1МБ", "ІСВ 1МБ"),
        ("# First\n  ## Second", "First\nSecond"),
        ("<div>## 21.03.2026</div>", "21.03.2026"),
        ("C# / reference #00123", "C# / reference #00123"),
        ('<DIV title="a > b"><div>ІСВ 1МБ</div></DIV>', "ІСВ 1МБ"),
        ("<div>First</div><div>Second</div>", "First\n\nSecond"),
        ("<div> </div>", ""),
        ("  Reading < 5 and > 1  ", "Reading < 5 and > 1"),
        (
            "<div><table><tr><td>4291</td></tr></table></div>",
            "4291",
        ),
        ('<span title="a > b"><b>00123</b></span>', "00123"),
        ("<table><tr><td>00123</td><td>45</td></tr></table>", "00123\t45"),
        ("First<br/>Second", "First\nSecond"),
        ("<p><i>First</i></p><p>Second</p>", "First\n\nSecond"),
        ("<!-- OCR layout --><em>12</em><strong>34</strong>", "1234"),
        ("&lt;span&gt;00123&lt;/span&gt;", "00123"),
        ("<span>A &amp; B</span>", "A & B"),
        ("<script>ignored()</script><style>p{color:red}</style><b>123</b>", "123"),
        ('<img src="scan.png"><br>', ""),
        ("<span>00123", "00123"),
    ],
)
def test_recognized_values_omit_html_markup(image_path, no_text_detector, recognized, expected):
    class OCR:
        def analyze(self, image, *, kind="text_with_digits"):
            return LayoutResult(markdown=recognized, data={})

    updates = []
    result = recognize_batch(
        str(image_path),
        [str(image_path)],
        [area().model_copy(update={"kind": "text_with_digits"})],
        "*.png",
        layout=OCR(),
        text_detector=no_text_detector,
        on_row=updates.append,
    )
    assert result.rows[0].error is None
    assert result.rows[0].values == [expected]
    assert all(update.values == [expected] for update in updates)
    assert BatchResult.model_validate_json(result.model_dump_json()).rows[0].values == [expected]
    assert "<div" not in batch_text(result, Translator()).lower()


def test_image_placeholder_recovers_ocr_value_in_batch_and_live_updates(
    image_path, no_text_detector
):
    kinds = ["text_with_digits", "number", "date", "number", "number"]
    expected = ["5423E3", "5426", "06.04.2026", "319320", "323260"]
    placeholder = '<div><img src="imgs/img_in_image_box_0_0_238_43.jpg" alt="Image" /></div>'
    evidence = LayoutResult(
        placeholder,
        {"res": {"overall_ocr_res": {"rec_texts": ["5423E3"], "rec_scores": [0.99658]}}},
    )

    class OCR:
        calls = 0

        def analyze(self, image, *, kind="text"):
            index = self.calls
            self.calls += 1
            assert kind == kinds[index]
            return evidence if index == 0 else LayoutResult(expected[index], {})

    updates = []
    layout = OCR()
    result = recognize_batch(
        str(image_path),
        [str(image_path)],
        [area(n + 1).model_copy(update={
            "kind": kind, "format": r"[-]?[0-9]+" if kind == "number" else None,
        }) for n, kind in enumerate(kinds)],
        "*.png",
        layout=layout,
        text_detector=no_text_detector,
        on_row=updates.append,
    )
    assert layout.calls == 5  # Recovery uses the same prediction, without another OCR pass.
    assert result.rows[0].error is None
    assert result.rows[0].values == expected
    assert updates[0].values[0] == "5423E3"
    assert updates[-1].values == expected
    assert BatchResult.model_validate_json(result.model_dump_json()).rows[0].values == expected
    assert "5423E3" in batch_text(result, Translator())
    assert "<img" not in batch_text(result, Translator())
    assert evidence.markdown == placeholder


@pytest.mark.parametrize(
    "recognized,expected",
    [
        ("#21.03.2026р.", "21.03.2026"),
        ("<div>## 1 / 3 / 2026.</div>", "01.03.2026"),
        ('<span data-page="123">06.<b>04</b>.2026</span>', "06.04.2026"),
        ("2026-03-21", "21.03.2026"),
        ("21..03//2026...", "21.03.2026"),
        ("Дата: 21 03 2026 року", "21.03.2026"),
        ("21032026", "21.03.2026"),
        ("20260321", "21.03.2026"),
        ("29/02/2024", "29.02.2024"),
    ],
)
def test_date_area_formats_and_cleans_values_before_publishing(
    image_path, no_text_detector, recognized, expected
):
    class OCR:
        def analyze(self, image, *, kind):
            assert kind == "date"
            return LayoutResult(recognized, {})

    updates = []
    result = recognize_batch(
        str(image_path),
        [str(image_path)],
        [area().model_copy(update={"kind": "date"})],
        "*.png",
        layout=OCR(),
        text_detector=no_text_detector,
        on_row=updates.append,
    )
    assert result.rows[0].error is None
    assert result.rows[0].values == [expected]
    assert all(update.values == [expected] for update in updates)
    assert BatchResult.model_validate_json(result.model_dump_json()).rows[0].values == [expected]


@pytest.mark.parametrize(
    "recognized",
    [
        "31.02.2026",
        "29.02.2025",
        "21.03.20260",
        "99.21.03.2026",
        "21.03.2026 / 22.03.2026",
        "01020304",
    ],
)
def test_invalid_or_ambiguous_dates_are_reported_without_inventing_values(
    image_path, no_text_detector, recognized
):
    class OCR:
        def analyze(self, image, *, kind):
            return LayoutResult(recognized, {})

    result = recognize_batch(
        str(image_path),
        [str(image_path)],
        [area().model_copy(update={"kind": "date"})],
        "*.png",
        layout=OCR(),
        text_detector=no_text_detector,
    )
    assert result.rows[0].values == [None]
    assert "valid date" in result.rows[0].error


def test_file_masks_are_local_case_insensitive_and_exclude_unsupported_files(tmp_path):
    for name in ["b.PDF", "a.png", "scan.jpg", "notes.txt"]:
        (tmp_path / name).touch()
    (tmp_path / "folder.pdf").mkdir()
    (tmp_path / "folder.pdf" / "nested.pdf").touch()
    assert [path.name for path in matching_files(tmp_path / "a.png", "*.pdf;*.PNG")] == [
        "a.png",
        "b.PDF",
    ]
    assert matching_files(tmp_path / "a.png", "missing*") == []
    for mask in ("", "../*.pdf", "folder\\*.pdf", "D:*.pdf"):
        with pytest.raises(ExtractionError):
            matching_files(tmp_path / "a.png", mask)


@pytest.mark.parametrize("include_subfolders", [False, True])
def test_selected_folder_missing_does_not_fall_back_to_template(tmp_path, include_subfolders):
    source = tmp_path / "template.png"
    source.touch()
    with pytest.raises(ExtractionError, match="Input folder does not exist"):
        matching_files(
            source, "*", folder=tmp_path / "missing", include_subfolders=include_subfolders
        )


def test_file_masks_include_all_subfolders_only_when_enabled(tmp_path):
    source = tmp_path / "scan.png"
    source.touch()
    nested = tmp_path / "child" / "grandchild"
    nested.mkdir(parents=True)
    (tmp_path / "child" / "scan.png").touch()
    (nested / "other.PDF").touch()
    (nested / "notes.txt").touch()
    (nested / "ignored.jpg").touch()
    (nested / "scan_areas.png").touch()
    (nested / "areas").mkdir()
    (nested / "areas" / "other_areas.png").touch()

    assert matching_files(source, "*.png;*.pdf") == [source]
    assert matching_files(source, "*.png;*.pdf", include_subfolders=False) == [source]
    matches = matching_files(source, "*.png;*.pdf", include_subfolders=True)
    assert set(matches) == {source, tmp_path / "child" / "scan.png", nested / "other.PDF"}
    assert matches == matching_files(source, "*.png;*.pdf", include_subfolders=True)
    assert matching_files(source, "missing*", include_subfolders=True) == []


def test_area_validation_and_preferences_preserve_unrelated_settings(tmp_path):
    valid = area().model_dump()
    assert read_areas([valid, valid, {**valid, "x2": -1}, "broken"]) == [area()]
    legacy = {key: value for key, value in valid.items() if key != "kind"}
    assert read_areas([legacy])[0].kind == "text"
    assert read_areas([{**valid, "kind": "date"}])[0].kind == "date"
    assert read_areas([{**valid, "kind": "unknown"}]) == []
    legacy = {key: value for key, value in valid.items() if key != "source_type"}
    assert read_areas([legacy])[0].source_type == "handwritten"
    assert read_areas([{**valid, "source_type": "printed"}])[0].source_type == "printed"
    assert read_areas([{**valid, "source_type": "all"}])[0].source_type == "all"
    assert read_areas([{**valid, "source_type": "unknown"}]) == []
    with pytest.raises(ValueError):
        area(x1=0.8, x2=0.2)
    path = tmp_path / "settings.json"
    update_settings({"window": {"geometry": "900x650+50+70"}, "files": {"scan": [valid]}}, path)
    save_language("de", path)
    update_settings({"ocr_language": "uk", "file_mask": "*.pdf"}, path)
    stored = load_settings(path)
    assert stored["interface_language"] == "de"
    assert stored["window"]["geometry"] == "900x650+50+70"
    assert stored["files"] == {"scan": [valid]}


def test_no_area_or_empty_batch_never_runs_ocr():
    with pytest.raises(ExtractionError, match="area"):
        recognize_batch("scan.png", ["scan.png"], [], "*", layout=ColorOCR())
    with pytest.raises(ExtractionError, match="No supported files"):
        recognize_batch("scan.png", [], [area()], "*", layout=ColorOCR())


@pytest.mark.parametrize("kind,value,valid", [
    ("text_with_digits", "A12\nB3", True),
    ("text", "Letters", True), ("text", "A12", False),
    ("number", "-12.5", True), ("number", "12,5", True),
    ("number", "12", True), ("number", "12.5x", False),
    ("date", "31.12.2026", True), ("date", "32.12.2026", False),
    ("date", "", False),
])
def test_area_default_formats_require_full_match(kind, value, valid):
    selected = area().model_copy(update={"kind": kind})
    if valid:
        assert selected.validate_value(value) == value
    else:
        with pytest.raises(ExtractionError):
            selected.validate_value(value)


@pytest.mark.parametrize("pattern", ["[", "", "a{2,1}"])
def test_invalid_area_formats_are_rejected(pattern):
    with pytest.raises(ValueError, match="[Ff]ormat"):
        RecognitionArea.model_validate({**area().model_dump(), "format": pattern})


def test_custom_format_persists_and_rejects_mismatches(image_path, no_text_detector):
    selected = area().model_copy(update={"kind": "text_with_digits", "format": "[A-Z]{2}[0-9]{3}"})
    save_area_definitions(image_path, [selected])
    restored = load_area_definitions(image_path)
    assert restored == [selected]

    class OCR:
        def analyze(self, image, *, kind):
            return LayoutResult("AB12", {})

    result = recognize_batch(str(image_path), [str(image_path)], restored, "*",
                             layout=OCR(), text_detector=no_text_detector)
    assert result.rows[0].values == [None]
    assert "does not match format" in result.rows[0].error
    assert selected.validate_value("AB123") == "AB123"


def test_mixed_area_types_reach_recognition_and_survive_saved_results(image_path, no_text_detector):
    selected = [
        area(number).model_copy(update={"kind": kind})
        for number, kind in enumerate(("text", "number", "date"), 1)
    ]
    calls = []

    class OCR:
        def analyze(self, image, *, kind="text"):
            calls.append(kind)
            return LayoutResult(
                {"text": "Vehicle", "number": "-001,5", "date": "21.03.2026"}[kind], {}
            )

    result = recognize_batch(
        str(image_path),
        [str(image_path)],
        selected,
        "*.png",
        layout=OCR(),
        text_detector=no_text_detector,
    )
    assert calls == ["text", "number", "date"]
    assert result.rows[0].error is None
    assert result.rows[0].values == ["Vehicle", "-1.5", "21.03.2026"]
    restored = BatchResult.model_validate_json(result.model_dump_json())
    assert [area.kind for area in restored.areas] == calls


@pytest.mark.parametrize("save_areas", [False, True])
def test_save_area_images_contains_only_crops_in_number_order(
    tmp_path, no_text_detector, save_areas
):
    paths = [tmp_path / name for name in ("first.png", "second.png")]
    with Image.new("RGB", (120, 80), "blue") as image:
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 39, 79), fill="red")
        draw.rectangle((40, 0, 79, 79), fill="green")
        for path in paths:
            image.save(path)
    originals = [path.read_bytes() for path in paths]
    selected = [area(3, x2=1 / 3), area(1, x1=1 / 3, x2=2 / 3)]

    def on_file(filename):
        if filename == str(paths[1]):
            assert (tmp_path / "areas" / "first_areas.png").exists() is save_areas

    result = recognize_batch(
        str(paths[0]),
        list(map(str, paths)),
        selected,
        "*.png",
        layout=ColorOCR(),
        text_detector=no_text_detector,
        save_areas=save_areas,
        on_file=on_file,
    )
    assert all(row.error is None for row in result.rows)
    assert [path.read_bytes() for path in paths] == originals
    assert (tmp_path / "areas").exists() is save_areas
    for path in paths:
        destination = path.parent / "areas" / (path.stem + "_areas.png")
        assert destination.exists() is save_areas
        if save_areas:
            with Image.open(destination) as saved:
                assert saved.size == (40, 160)
                assert saved.getpixel((20, 20)) == (0, 128, 0)
                assert saved.getpixel((20, 100)) == (255, 0, 0)
                assert set(color for _, color in saved.getcolors()) == {(0, 128, 0), (255, 0, 0)}
    assert matching_files(paths[0], "*") == paths


def test_save_areas_includes_matches_even_when_ocr_fails(tmp_path, no_text_detector):
    source = tmp_path / "source.png"
    with Image.new("RGB", (120, 80), "red") as image:
        image.save(source)

    class BrokenOCR:
        def analyze(self, image):
            raise RuntimeError("OCR failed")

    result = recognize_batch(
        str(source),
        [str(source)],
        [area()],
        "*.png",
        save_areas=True,
        layout=BrokenOCR(),
        text_detector=no_text_detector,
    )
    assert "OCR failed" in result.rows[0].error
    with Image.open(tmp_path / "areas" / "source_areas.png") as saved:
        assert saved.size == (60, 80)
        assert saved.getpixel((0, 0)) == (255, 0, 0)


def test_area_image_save_failure_keeps_results_and_continues(
    tmp_path, no_text_detector, monkeypatch
):
    from formextractor import areas as module

    paths = [tmp_path / name for name in ("first.png", "second.png")]
    with Image.new("RGB", (120, 80), "red") as image:
        for path in paths:
            image.save(path)
    real_save = module._save_area_image

    def save(destination, crops, *, names=None):
        if destination.name == "first_areas.png":
            raise PermissionError("Read-only output")
        real_save(destination, crops, names=names)

    monkeypatch.setattr(module, "_save_area_image", save)
    result = recognize_batch(
        str(paths[0]),
        list(map(str, paths)),
        [area().model_copy(update={"kind": "text_with_digits"})],
        "*.png",
        save_areas=True,
        layout=ColorOCR(),
        text_detector=no_text_detector,
    )
    assert "Cannot save areas image: Read-only output" in result.rows[0].error
    assert result.rows[0].values == ["(255, 0, 0)"]
    assert result.rows[1].error is None
    assert (tmp_path / "areas" / "second_areas.png").exists()


def test_area_images_never_overwrite_batch_inputs(tmp_path, no_text_detector):
    source = tmp_path / "scan.png"
    protected = tmp_path / "areas" / "scan_areas.png"
    protected.parent.mkdir()
    with Image.new("RGB", (120, 80), "red") as image:
        image.save(source)
        image.save(protected)
    original = protected.read_bytes()
    result = recognize_batch(
        str(source),
        [str(source), str(protected)],
        [area()],
        "*.png",
        save_areas=True,
        layout=ColorOCR(),
        text_detector=no_text_detector,
    )
    assert "must not overwrite the input document" in result.rows[0].error
    assert protected.read_bytes() == original


def test_save_areas_combines_multiple_pages(tmp_path, no_text_detector):
    source = tmp_path / "scan.tiff"
    with (
        Image.new("RGB", (120, 80), "red") as first,
        Image.new("RGB", (120, 80), "green") as second,
    ):
        first.save(source, save_all=True, append_images=[second])
    result = recognize_batch(
        str(source),
        [str(source)],
        [area(1), area(2, page=2)],
        "*.tiff",
        save_areas=True,
        layout=ColorOCR(),
        text_detector=no_text_detector,
    )
    assert result.rows[0].error is None
    with Image.open(tmp_path / "areas" / "scan_areas.png") as saved:
        assert saved.size == (60, 160)
        assert saved.getpixel((0, 0)) == (255, 0, 0)
        assert saved.getpixel((0, 80)) == (0, 128, 0)


def test_no_matching_areas_does_not_create_image(tmp_path, no_text_detector):
    source, target = tmp_path / "source.png", tmp_path / "target.png"
    with Image.new("RGB", (120, 80), "red") as image:
        image.save(source)
    with Image.new("RGB", (120, 80), "white") as image:
        image.save(target)
    result = recognize_batch(
        str(source),
        [str(target)],
        [area()],
        "*.png",
        save_areas=True,
        layout=ColorOCR(),
        text_detector=no_text_detector,
    )
    assert "No reliable image match" in result.rows[0].error
    assert not (tmp_path / "areas" / "target_areas.png").exists()


def test_conflicting_area_image_names_are_reported(tmp_path, no_text_detector):
    paths = [tmp_path / name for name in ("scan.png", "scan.bmp")]
    with Image.new("RGB", (120, 80), "red") as image:
        for path in paths:
            image.save(path)
    result = recognize_batch(
        str(paths[0]),
        list(map(str, paths)),
        [area()],
        "*",
        save_areas=True,
        layout=ColorOCR(),
        text_detector=no_text_detector,
    )
    assert all("same areas image filename" in row.error for row in result.rows)
    assert not (tmp_path / "areas" / "scan_areas.png").exists()


def test_failed_image_write_preserves_previous_export(tmp_path, monkeypatch):
    from formextractor.areas import _save_area_image

    destination = tmp_path / "areas" / "scan_areas.png"
    destination.parent.mkdir()
    destination.write_bytes(b"previous export")

    def failed_save(self, handle, **kwargs):
        handle.write(b"incomplete image")
        raise OSError("Disk full")

    monkeypatch.setattr(Image.Image, "save", failed_save)
    with Image.new("RGB", (20, 20), "red") as crop:
        with pytest.raises(OSError, match="Disk full"):
            _save_area_image(destination, {1: crop})
    assert destination.read_bytes() == b"previous export"
    assert list(destination.parent.iterdir()) == [destination]

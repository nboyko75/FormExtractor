import csv
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pymupdf
import pytest

tk = pytest.importorskip("tkinter")

from formextractor.areas import RecognitionArea  # noqa: E402
from formextractor.mainform import MainForm, load_preview  # noqa: E402
from formextractor.recognition_types import AREA_FORMATS  # noqa: E402
from formextractor.schema import DocumentResult, PageResult  # noqa: E402


@pytest.fixture(scope="module")
def desktop():
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        pytest.skip(f"A desktop display is required for GUI tests: {exc}")
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def form(monkeypatch, desktop, tmp_path):
    root = tk.Toplevel(desktop)
    root.withdraw()
    errors = []
    monkeypatch.setattr(
        "formextractor.mainform.messagebox.showerror", lambda *a, **k: errors.append(a)
    )
    monkeypatch.setattr("formextractor.mainform.messagebox.askyesno", lambda *a, **k: True)
    window = MainForm(root, preferences_path=tmp_path / "settings.json")
    root.update()
    window.test_errors = errors
    yield window
    if root.winfo_exists():
        window._shutdown()


@pytest.fixture
def result(image_path, page_extraction):
    return DocumentResult(
        source=str(image_path),
        mode="paddle",
        model="test-model",
        pages=[
            PageResult(**page_extraction.model_dump(), page=1, image_width=120, image_height=80)
        ],
    )


class FakeJob:
    def __init__(self, source, *, lang="en", **options):
        self.source = source
        self.lang = lang
        self.options = options
        self.message = None
        self.started = False
        self.closed = False

    def start(self):
        self.started = True

    def poll(self):
        return self.message

    def close(self):
        self.closed = True

    def stop(self):
        self.closed = True


@pytest.mark.parametrize("action", ["delete", "rename"])
def test_missing_area_json_ignores_legacy_settings(form, image_path, action):
    import json

    from formextractor.areas import area_definition_path, source_key
    from formextractor.settings import load_settings

    form.load_document(image_path)
    form.area_editor.areas = [RecognitionArea(
        number=1, page=1, x1=0.1, y1=0.2, x2=0.8, y2=0.9,
    )]
    form._areas_changed()
    settings = load_settings(form.preferences_path)
    key = source_key(image_path)
    settings["files"][key]["areas"] = [area.model_dump() for area in form.area_editor.areas]
    form.preferences_path.write_text(json.dumps(settings), encoding="utf-8")
    path = area_definition_path(image_path)
    if action == "delete":
        path.unlink()
    else:
        path.rename(path.with_suffix(".bak"))

    form.load_document(image_path)
    assert form.area_editor.areas == []
    assert form._persist_settings()
    assert "areas" not in load_settings(form.preferences_path)["files"][key]
    form.load_document(image_path)
    assert form.area_editor.areas == []


def test_portable_areas_load_on_another_computer(form, image_path, tmp_path):
    from formextractor.areas import area_definition_path

    form.load_document(image_path)
    form.area_editor.areas = [RecognitionArea(
        number=1, page=1, x1=0.1, y1=0.2, x2=0.8, y2=0.9,
        name="Portable field", kind="number", source_type="all",
    )]
    form._areas_changed()
    expected = [area.model_dump() for area in form.area_editor.areas]
    destination = tmp_path / "another_computer"
    destination.mkdir()
    copied = destination / image_path.name
    copied.write_bytes(image_path.read_bytes())
    area_definition_path(copied).write_bytes(area_definition_path(image_path).read_bytes())
    form.preferences_path = destination / "settings.json"
    form.load_document(copied)
    assert [area.model_dump() for area in form.area_editor.areas] == expected
    form.area_editor.areas = []
    form._areas_changed()
    form.load_document(copied)
    assert form.area_editor.areas == []
    assert not form.test_errors


def recognize_result(form, image_path, result):
    form.load_document(image_path)
    add_test_area(form)
    form.job_factory = FakeJob
    form.recognize()
    job = form.job
    job.message = ("result", result.model_dump_json())
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    return job


def add_test_area(form):
    form.area_editor.areas = [RecognitionArea(number=1, page=1, x1=0.0, y1=0.0, x2=1.0, y2=1.0)]
    form._update_controls()


def test_rotation_button_drag_save_and_reopen(form, image_path):
    from formextractor.areas import source_key
    from formextractor.settings import load_settings

    assert form.rotate_button.instate(["disabled"])
    original = image_path.read_bytes()
    form.load_document(image_path)
    form.root.deiconify()
    form.root.update()
    controls = form.previous_button.master.pack_slaves()
    assert controls.index(form.rotate_button) + 1 == controls.index(form.previous_button)
    form.area_editor.areas = [
        RecognitionArea(number=1, page=1, x1=.1, y1=.2, x2=.4, y2=.6)
    ]
    form.rotate_button.invoke()
    control = form.rotation_control
    assert control.active
    assert "Esc" in control.hint
    control.press(SimpleNamespace(x=123, y=85))
    control.drag(SimpleNamespace(x=75, y=133))
    assert form.preview.size == (80, 120)
    assert image_path.read_bytes() == original  # The in-progress gesture is cancellable.
    control.release(SimpleNamespace(x=75, y=133))
    saved = load_settings(form.preferences_path)["files"][source_key(image_path)]
    assert "rotations" not in saved
    area = form.area_editor.areas[0]
    assert (area.x1, area.y1, area.x2, area.y2) == pytest.approx((.4, .1, .8, .4))
    assert image_path.read_bytes() != original
    form.load_document(image_path)
    assert form.preview.size == (80, 120)
    assert not control.active


def test_escape_cancels_drag_and_preserves_last_saved_angle(form, image_path):
    form.load_document(image_path)
    form.root.deiconify()
    form.root.update()
    form.rotate_button.invoke()
    control = form.rotation_control
    control.press(SimpleNamespace(x=123, y=85))
    control.release(SimpleNamespace(x=75, y=133))
    saved = image_path.read_bytes()
    control.press(SimpleNamespace(x=123, y=85))
    control.drag(SimpleNamespace(x=75, y=133))
    assert form.preview.size == (120, 80)
    control.event_generate("<Escape>")
    form.root.update()
    assert form.preview.size == (80, 120)
    assert not control.active and not control.dragging
    assert control.grab_current() is None
    assert image_path.read_bytes() == saved


def test_rotation_save_error_restores_preview_and_areas(form, image_path, monkeypatch):
    form.load_document(image_path)
    form.root.deiconify()
    form.root.update()
    add_test_area(form)
    original = [area.model_dump() for area in form.area_editor.areas]
    original_file = image_path.read_bytes()
    monkeypatch.setattr("formextractor.mainform.update_settings",
                        lambda *args: (_ for _ in ()).throw(OSError("Cannot save rotation")))
    form.rotate_button.invoke()
    control = form.rotation_control
    control.press(SimpleNamespace(x=123, y=85))
    control.release(SimpleNamespace(x=75, y=133))
    assert form.test_errors
    assert form.preview.size == (120, 80)
    assert [area.model_dump() for area in form.area_editor.areas] == original
    assert image_path.read_bytes() == original_file


def test_rotation_is_page_specific_and_is_sent_to_recognition(form, tmp_path):
    from PIL import Image

    path = tmp_path / "pages.tiff"
    with Image.new("RGB", (120, 80), "red") as first:
        with Image.new("RGB", (120, 80), "blue") as second:
            first.save(path, save_all=True, append_images=[second])
    form.load_document(path)
    form.root.deiconify()
    form.root.update()
    form.rotate_button.invoke()
    control = form.rotation_control
    control.press(SimpleNamespace(x=123, y=85))
    control.release(SimpleNamespace(x=75, y=133))
    form.turn_page(1)
    assert form.preview.size == (120, 80)
    assert not control.active
    form.turn_page(-1)
    assert form.preview.size == (80, 120)
    add_test_area(form)
    form.job_factory = FakeJob
    form.recognize()
    with Image.open(path) as saved:
        assert saved.size == (80, 120)
    assert form.rotate_button.instate(["disabled"])


@pytest.mark.parametrize("size", [(300, 200), (1200, 1800)])
def test_pdf_rotation_and_inverse_restore_preview_even_after_reopen(form, tmp_path, size):
    import numpy as np

    path = tmp_path / "roundtrip.pdf"
    width, height = size
    with pymupdf.open() as doc:
        page = doc.new_page(width=width, height=height)
        page.draw_rect(
            pymupdf.Rect(.18 * width, .28 * height, .22 * width, .32 * height),
            color=None, fill=(0, 0, 1),
        )
        doc.save(path)
    form.load_document(path)
    original_size = form.preview.size
    original_pixels = form.preview.tobytes()
    form.area_editor.areas = [
        RecognitionArea(number=1, page=1, x1=.18, y1=.28, x2=.22, y2=.32)
    ]
    for _ in range(2):
        form.toggle_rotation()
        form._preview_rotation(17)
        form._commit_rotation(17)
        form.load_document(path)
        form.toggle_rotation()
        form._preview_rotation(-17)
        assert form.preview.size == original_size
        assert form.preview.tobytes() == original_pixels
        form._commit_rotation(-17)
        assert not form.test_errors
        assert form.preview.size == original_size
        assert form.preview.tobytes() == original_pixels
        # Area centers follow the actual content even when rendering hits its
        # pixel limit and uses different resolutions before and after rotation.
        pixels = np.asarray(form.preview)
        ys, xs = np.where((pixels[:, :, 0] < 20) & (pixels[:, :, 2] > 235))
        area = form.area_editor.areas[0]
        assert (area.x1 + area.x2) / 2 == pytest.approx(
            (xs.mean() + .5) / original_size[0], abs=.002
        )
        assert (area.y1 + area.y2) / 2 == pytest.approx(
            (ys.mean() + .5) / original_size[1], abs=.002
        )


def test_import_button_preview_and_initial_states(form, image_path, monkeypatch):
    assert form.results_panel.tree.get_children() == ()
    assert not hasattr(form, "notebook")
    assert form.recognize_button.instate(["disabled"])
    assert form.save_button.instate(["disabled"])
    monkeypatch.setattr(
        "formextractor.mainform.filedialog.askopenfilename", lambda **k: str(image_path)
    )
    form.import_button.invoke()
    assert form.source == image_path
    assert form.filename.get() == image_path.name
    assert form.folder_path.get() == str(image_path.parent.resolve())
    assert form.preview.size == (120, 80)
    assert form.page_label.get() == "Page 1 of 1"
    assert form.recognize_button.instate(["disabled"])
    add_test_area(form)
    assert form.recognize_button.instate(["!disabled"])
    assert form.save_button.instate(["disabled"])


def test_multipage_preview_navigation(form, tmp_path):
    source = tmp_path / "pages.pdf"
    with pymupdf.open() as document:
        document.new_page(width=200, height=300)
        document.new_page(width=300, height=200)
        document.save(source)
    form.load_document(source)
    form.next_button.invoke()
    assert form.page_number == 2
    assert form.preview.width > form.preview.height
    assert form.next_button.instate(["disabled"])
    form.previous_button.invoke()
    assert form.page_number == 1


def test_recognition_disables_duplicate_requests_and_delivers_result(form, image_path, result):
    form.load_document(image_path)
    add_test_area(form)
    form.job_factory = FakeJob
    form.recognize()
    job = form.job
    assert job.started and job.source == str(image_path)
    assert form.import_button.instate(["disabled"])
    assert form.recognize_button.instate(["disabled"])
    form.recognize()
    assert form.job is job
    job.message = ("result", result.model_dump_json())
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    assert job.closed
    assert form.job is None
    assert ["2. Identifier", "00123"] in form.results_panel.rows()
    assert form.result.pages[0].page == 1
    assert form.save_button.instate(["!disabled"])
    assert not form.results_panel.modified


def test_worker_error_recovers_controls(form, image_path):
    form.load_document(image_path)
    add_test_area(form)
    form.job_factory = FakeJob
    form.recognize()
    job = form.job
    job.message = ("error", "PaddleOCR is not installed")
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    assert form.test_errors[-1] == ("Recognition failed", "PaddleOCR is not installed")
    assert "PaddleOCR is not installed" in form.errors_panel.text.get("1.0", "end")
    assert form.result_tabs.select() == str(form.errors_panel)
    assert form.recognize_button.instate(["!disabled"])
    assert form.save_button.instate(["disabled"])
    assert job.closed


def test_recognition_displays_unpaired_paddle_text(form, image_path, result):
    result.pages[0].text = "Unpaired heading\nRecognized text without a field label"
    recognize_result(form, image_path, result)
    text = str(form.results_panel.rows())
    assert "Recognized text without a field label" in text
    assert "Unpaired heading" in text


def test_default_save_offers_all_formats(form, monkeypatch, image_path, result, tmp_path):
    recognize_result(form, image_path, result)
    destination = tmp_path / "result.json"
    dialogs = []

    def choose(**kwargs):
        dialogs.append(kwargs)
        return str(destination)

    monkeypatch.setattr("formextractor.mainform.filedialog.asksaveasfilename", choose)
    form.save()
    assert {pattern for _, pattern in dialogs[0]["filetypes"]} == {"*.txt", "*.json", "*.xlsx"}
    assert dialogs[0]["defaultextension"] == ".txt"
    assert DocumentResult.model_validate_json(destination.read_text(encoding="utf-8")) == result


def test_result_column_widths_fit_and_restore_per_template(form, image_path, tmp_path):
    from tkinter import font, ttk

    from formextractor.areas import BatchResult, BatchRow, source_key
    from formextractor.settings import load_settings

    form.load_document(image_path)
    add_test_area(form)
    form.area_editor.areas[0].name = "ID"
    result = BatchResult(
        source=str(image_path), language="en", file_mask="*",
        areas=list(form.area_editor.areas), columns=[1],
        rows=[BatchRow(file=str(image_path), values=["1"])],
    )
    panel = form.results_panel
    panel.show(result)
    compact = panel.tree.column("column_1", "width")
    assert compact < 180
    result.rows[0].values[0] = "A much longer recognized value than the initial value"
    panel.show(result)
    measured = font.Font(
        panel.tree, font=ttk.Style(panel.tree).lookup("Treeview", "font") or "TkDefaultFont"
    ).measure(result.rows[0].values[0])
    assert panel.tree.column("column_1", "width") >= measured

    panel._resize_start = {"column_1": panel.tree.column("column_1", "width")}
    panel.tree.column("column_1", width=123)
    panel._finish_resize(None)
    saved = load_settings(form.preferences_path)["files"][source_key(image_path)]
    assert saved["result_column_widths"] == {"column_1": 123}
    panel.show(result)
    assert panel.tree.column("column_1", "width") == 123

    other = tmp_path / "other.png"
    other.write_bytes(image_path.read_bytes())
    form.load_document(other)
    panel.show(result)
    assert panel.tree.column("column_1", "width") >= measured
    form.load_document(image_path)
    panel.show(result)
    assert panel.tree.column("column_1", "width") == 123
    assert not form.test_errors


def test_results_table_edits_cancel_copy_and_lock(form, image_path):
    from formextractor.areas import BatchResult, BatchRow

    form.load_document(image_path)
    add_test_area(form)
    form.area_editor.areas[0].name = "Identifier"
    result = BatchResult(
        source=str(image_path), language="en", file_mask="*",
        areas=list(form.area_editor.areas), columns=[1],
        rows=[BatchRow(file=str(image_path), values=["00123"], error="Area 2: no match")],
    )
    form.result = result
    panel = form.results_panel
    panel.show(result)
    form._update_controls()
    form.root.deiconify()
    form.root.update()
    assert [panel.tree.heading(c, "text") for c in panel.tree["columns"]] == [
        "File", "Identifier",
    ]
    panel.begin_edit("0", 0)
    assert panel.cell_editor is None
    panel.begin_edit("0", 2)
    assert panel.cell_editor is None
    panel.begin_edit("0", 1)
    panel.cell_editor.delete(0, "end")
    panel.cell_editor.insert(0, "canceled")
    panel._end_edit(commit=False)
    assert result.rows[0].values == ["00123"]
    assert not panel.modified
    panel.begin_edit("0", 1)
    panel.cell_editor.delete(0, "end")
    panel.cell_editor.insert(0, "00999")
    panel._end_edit()
    assert panel.modified
    assert panel.tree.item("0", "values") == (image_path.name, "00999")
    panel.tree.selection_set("0")
    panel._copy(None)
    assert "\t00999\r\n" in panel.clipboard_get()
    assert "no match" not in panel.clipboard_get()
    panel.enabled = False
    panel.begin_edit("0", 1)
    assert panel.cell_editor is None
    panel.show(None)
    assert not panel.tree.get_children()
    assert not panel.modified


@pytest.mark.parametrize("suffix,menu_index", [(".txt", 0), (".json", 1), (".xlsx", 2)])
def test_save_as_batch_formats(form, monkeypatch, image_path, tmp_path, suffix, menu_index):
    from openpyxl import load_workbook

    from formextractor.areas import BatchResult, BatchRow

    form.load_document(image_path)
    add_test_area(form)
    result = BatchResult(
        source=str(image_path),
        language="en",
        file_mask="*",
        areas=list(form.area_editor.areas),
        columns=[1],
        rows=[
            BatchRow(file=str(image_path), values=[value])
            for value in ["00123", 'Україна; "quoted", value\nnext line', "=1+2", None]
        ],
    )
    form.result = result
    form.results_panel.show(result)
    form._update_controls()
    form.root.deiconify()
    form.root.update()
    form.results_panel.begin_edit("0", 1)
    assert form.results_panel.cell_editor is not None
    form.results_panel.cell_editor.delete(0, "end")
    form.results_panel.cell_editor.insert(0, "00987")
    assert form.delimiter.get() == ","
    form.delimiter.set(";")
    destination = tmp_path / ("export" + suffix)
    dialogs = []

    def choose(**kwargs):
        dialogs.append(kwargs)
        return str(destination)

    monkeypatch.setattr("formextractor.mainform.filedialog.asksaveasfilename", choose)
    form.save_button_menu.invoke(menu_index)
    assert not form.test_errors
    assert result.rows[0].values == ["00987"]
    assert not form.results_panel.modified
    assert dialogs[0]["defaultextension"] == suffix
    assert [pattern for _, pattern in dialogs[0]["filetypes"]] == ["*" + suffix]
    if suffix == ".json":
        assert BatchResult.model_validate_json(destination.read_text(encoding="utf-8")) == result
    else:
        expected = [["File", "Area 1"]] + [[image_path.name, row.values[0]] for row in result.rows]
        if suffix == ".txt":
            with destination.open(encoding="utf-8", newline="") as handle:
                assert list(csv.reader(handle, delimiter=";")) == [
                    [" ".join((value or "").splitlines()) for value in row]
                    for row in expected
                ]
        else:
            with destination.open("rb") as handle:
                workbook = load_workbook(handle)
                assert [list(row) for row in workbook.active.values] == expected
                assert workbook.active["B4"].data_type == "s"
                workbook.close()


@pytest.mark.parametrize("suffix", [".txt", ".json", ".xlsx"])
def test_save_errors_per_input_document(form, monkeypatch, image_path, tmp_path, suffix):
    from formextractor.areas import BatchResult, BatchRow

    form.load_document(image_path)
    form.result = BatchResult(
        source=str(image_path), language="en", file_mask="*", areas=[], columns=[],
        rows=[BatchRow(file=str(image_path), values=[], error="Area 1: no match")],
    )
    form._show_results(form.result)
    destination = tmp_path / f"results{suffix}"
    monkeypatch.setattr(
        "formextractor.mainform.filedialog.asksaveasfilename", lambda **kwargs: str(destination)
    )
    form.save(suffix)
    assert not form.test_errors
    assert destination.exists()
    assert (tmp_path / f"{image_path.name}_errors.txt").read_text(encoding="utf-8") == (
        f"{image_path}: Area 1: no match\n"
    )


@pytest.mark.parametrize("delimiter", ["", "||", "\n", '"'])
def test_invalid_delimiter_preserves_export(
    form, monkeypatch, image_path, result, tmp_path, delimiter
):
    recognize_result(form, image_path, result)
    destination = tmp_path / "result.txt"
    destination.write_text("previous", encoding="utf-8")
    monkeypatch.setattr(
        "formextractor.mainform.filedialog.asksaveasfilename", lambda **kwargs: str(destination)
    )
    form.delimiter.set(delimiter)
    form.save(".txt")
    assert destination.read_text(encoding="utf-8") == "previous"
    assert form.test_errors[-1][1] == form.tr("delimiter_error")


@pytest.mark.parametrize("suffix", [".txt", ".json", ".xlsx"])
@pytest.mark.parametrize("selected_table", [False, True])
def test_save_all_tables_and_pending_edits(
    form, monkeypatch, image_path, tmp_path, suffix, selected_table,
):
    from openpyxl import load_workbook

    from formextractor.areas import BatchResult, BatchRow

    form.load_document(image_path)
    add_test_area(form)
    result = BatchResult(
        source=str(image_path), language="uk", file_mask="*",
        areas=list(form.area_editor.areas), columns=[1],
        rows=[BatchRow(file=str(image_path), values=["main value"])],
    )
    for index in (1, 2):
        table = result.model_copy(deep=True)
        table.tables = {}
        table.areas[0].name = f"Table{index}.Area1"
        table.rows = [
            BatchRow(file=str(image_path), values=[value])
            for value in ["00123", "=1+2", 'Україна; "quoted"\nnext line', None]
        ]
        result.tables[f"Table{index}"] = table
    form.result = result
    form._show_results(result)
    form._update_controls()
    form.root.deiconify()
    panel = form.table_panels["Table1"]
    form.result_tabs.select(panel)
    form.root.update()
    panel.begin_edit("0", 1)
    assert panel.cell_editor is not None
    panel.cell_editor.delete(0, "end")
    panel.cell_editor.insert(0, "00987")
    if not selected_table:
        form.result_tabs.select(form.results_panel)
    destination = tmp_path / ("export" + suffix)
    monkeypatch.setattr(
        "formextractor.mainform.filedialog.asksaveasfilename", lambda **kwargs: str(destination)
    )
    form.delimiter.set(";")
    form.save(suffix)
    assert not form.test_errors
    assert result.tables["Table1"].rows[0].values == ["00987"]
    assert not any(p.modified for p in [form.results_panel, *form.table_panels.values()])
    expected = {
        "Results": form.results_panel.rows(),
        **{name: p.rows() for name, p in form.table_panels.items()},
    }
    if suffix == ".xlsx":
        with destination.open("rb") as handle:
            workbook = load_workbook(handle)
            assert workbook.sheetnames == ["Results", "Table1", "Table2"]
            for name, rows in expected.items():
                assert [list(row) for row in workbook[name].values] == rows
            assert workbook["Table1"]["B3"].data_type == "s"
            workbook.close()
    else:
        for index, (name, rows) in enumerate(expected.items()):
            path = destination if index == 0 else tmp_path / f"export_table{index}{suffix}"
            if suffix == ".txt":
                with path.open(encoding="utf-8", newline="") as handle:
                    assert list(csv.reader(handle, delimiter=";")) == [
                        [" ".join((value or "").splitlines()) for value in row]
                        for row in rows
                    ]
            else:
                saved = BatchResult.model_validate_json(path.read_text(encoding="utf-8"))
                assert saved == (result if index == 0 else result.tables[name])


def test_table_sidecar_source_collision_prevents_all_writes(
    form, monkeypatch, image_path, tmp_path,
):
    from formextractor.areas import BatchResult, BatchRow

    form.load_document(image_path)
    add_test_area(form)
    result = BatchResult(
        source=str(image_path), language="uk", file_mask="*",
        areas=list(form.area_editor.areas), columns=[1],
        rows=[BatchRow(file=str(image_path), values=["value"])],
    )
    result.tables["Table1"] = result.model_copy(deep=True)
    form.result = result
    form._show_results(result)
    destination = tmp_path / "export.json"
    destination.write_text("previous", encoding="utf-8")
    source = tmp_path / "export_table1.json"
    source.write_text("source", encoding="utf-8")
    form.batch_sources = [source]
    monkeypatch.setattr(
        "formextractor.mainform.filedialog.asksaveasfilename", lambda **kwargs: str(destination)
    )
    form.save(".json")
    assert form.test_errors
    assert destination.read_text(encoding="utf-8") == "previous"
    assert source.read_text(encoding="utf-8") == "source"


def test_bad_import_preserves_current_document_and_results(form, image_path, result, tmp_path):
    recognize_result(form, image_path, result)
    form.load_document(tmp_path / "missing.png")
    assert form.source == image_path
    assert form.result == result
    assert form.test_errors[-1][0] == "Cannot import document"


def test_declining_discard_keeps_edited_results(form, monkeypatch, image_path, result):
    recognize_result(form, image_path, result)
    form.results_panel.modified = True
    monkeypatch.setattr("formextractor.mainform.messagebox.askyesno", lambda *a, **k: False)
    form.recognize()
    assert form.job is None
    assert form.results_panel.modified


def test_exit_stops_background_job(desktop, image_path, tmp_path):
    root = tk.Toplevel(desktop)
    root.withdraw()
    form = MainForm(root, job_factory=FakeJob, preferences_path=tmp_path / "settings.json")
    root.update()
    form.load_document(image_path)
    add_test_area(form)
    form.recognize()
    job = form.job
    form.close()
    assert job.closed


def test_preview_image_survives_document_close(image_path):
    image, count = load_preview(Path(image_path))
    assert count == 1
    assert image.getpixel((0, 0)) == (255, 255, 255)
    image.close()


def test_both_panes_visible_after_startup_and_resize(form):
    form.root.deiconify()
    form.root.update()
    left, right = [form.root.nametowidget(name) for name in form.panes.panes()]
    assert left.winfo_ismapped() and right.winfo_ismapped()
    assert form.canvas.winfo_ismapped()
    assert form.import_button.winfo_ismapped()
    assert abs(form.panes.sashpos(0) - form.panes.winfo_width() // 2) <= 5

    form.root.geometry("820x560")
    form.root.update()
    assert left.winfo_width() > 250
    assert right.winfo_width() > 250
    assert form.import_button.winfo_ismapped()

    # A later resize must not reset a divider position chosen by the user.
    form.panes.sashpos(0, 300)
    form.root.update()
    assert form.panes.sashpos(0) == 300
    form.root.geometry("920x660")
    form.root.update()
    assert abs(form.panes.sashpos(0) - form.panes.winfo_width() // 2) > 50


def test_file_menu_import_and_exit(form, image_path, monkeypatch):
    monkeypatch.setattr(
        "formextractor.mainform.filedialog.askopenfilename", lambda **k: str(image_path)
    )
    form.file_menu.invoke(0)
    assert form.source == image_path
    add_test_area(form)
    form.job_factory = FakeJob
    form.recognize()
    job = form.job
    assert form.file_menu.entrycget(0, "state") == "disabled"
    form.file_menu.invoke(6)
    assert job.closed
    assert not form.root.winfo_exists()


def test_help_menu_opens_bundled_manual_and_about(form, monkeypatch):
    opened = []
    monkeypatch.setattr(
        "formextractor.mainform.webbrowser.open", lambda url: opened.append(url) or True
    )
    assert form.menu.entrycget(1, "label") == "Help"
    assert form.help_menu.entrycget(0, "label") == "App manual"
    assert form.help_menu.entrycget(0, "accelerator") == "F1"
    assert form.help_menu.entrycget(1, "label") == "About"
    form.help_menu.invoke(0)
    assert opened[0].endswith("/formextractor/manual/index.html")
    form.root.deiconify()
    form.root.update()
    form.root.focus_force()
    form.root.event_generate("<F1>")
    form.root.update()
    assert opened == [opened[0], opened[0]]
    form.help_menu.invoke(1)
    assert form.about_form.window.title() == "About"
    form.about_form.close_button.invoke()


def test_manual_browser_failure_is_reported(form, monkeypatch):
    monkeypatch.setattr("formextractor.mainform.webbrowser.open", lambda url: False)
    form.show_manual()
    assert form.test_errors and "index.html" in form.test_errors[0][1]


@pytest.mark.parametrize("action", ["button", "window", "escape"])
def test_settings_close_discards_selection(form, action):
    form.root.deiconify()
    form.root.update()
    form.file_menu.invoke(4)
    dialog = form.settings_form
    dialog.language_box.current(1)
    if action == "button":
        dialog.cancel_button.invoke()
    elif action == "window":
        dialog.window.tk.call(dialog.window.protocol("WM_DELETE_WINDOW"))
    else:
        dialog.window.update()
        dialog.window.focus_force()
        dialog.window.event_generate("<Escape>")
    assert not dialog.window.winfo_exists()
    from formextractor.settings import load_settings
    saved = load_settings(form.preferences_path)
    assert "interface_language" not in saved
    assert "candidate_threshold" not in saved
    assert "settings_geometry" in saved
    assert not form.restart_requested
    form.show_settings()
    assert form.settings_form.language.get() == "English"


def test_settings_unchanged_ok_does_not_restart(form, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        "formextractor.mainform.messagebox.showwarning", lambda *a, **k: warnings.append(a)
    )
    form.show_settings()
    dialog = form.settings_form
    dialog.ok_button.invoke()
    assert not dialog.window.winfo_exists()
    assert not form.restart_requested
    assert warnings == []


def test_settings_geometry_threshold_and_cancel(form, image_path):
    from formextractor.settings import load_settings

    form.show_settings()
    dialog = form.settings_form
    assert tuple(map(int, dialog.window.resizable())) == (1, 1)
    assert float(dialog.threshold.get()) == .5
    dialog.window.geometry('650x420+60+70')
    dialog.window.update()
    geometry = dialog.window.geometry()
    dialog.threshold.set('.25')
    dialog.apply()
    assert load_settings(form.preferences_path)['candidate_threshold'] == .25
    form.show_settings()
    form.settings_form.window.update()
    assert form.settings_form.window.geometry() == geometry
    form.settings_form.threshold.set('.7')
    form.settings_form.close()
    assert load_settings(form.preferences_path)['candidate_threshold'] == .25
    form.load_document(image_path)
    add_test_area(form)
    form.job_factory = FakeJob
    form.recognize()
    assert form.job.options['candidate_threshold'] == .25


def test_settings_save_warns_and_stops_worker(form, image_path, monkeypatch):
    from formextractor.settings import load_language

    warnings = []
    monkeypatch.setattr(
        "formextractor.mainform.messagebox.showwarning", lambda *a, **k: warnings.append(a)
    )
    form.load_document(image_path)
    add_test_area(form)
    form.job_factory = FakeJob
    form.recognize()
    job = form.job
    form.show_settings()
    form.settings_form.language_box.current(6)
    form.settings_form.ok_button.invoke()
    assert load_language(form.preferences_path) == "uk"
    assert warnings[0][0] == "Restart required"
    assert form.restart_requested
    assert job.closed
    assert not form.root.winfo_exists()


def test_settings_declined_discard_keeps_session(form, image_path, result, monkeypatch):
    recognize_result(form, image_path, result)
    form.results_panel.modified = True
    original_settings = form.preferences_path.read_text(encoding="utf-8")
    monkeypatch.setattr("formextractor.mainform.messagebox.askyesno", lambda *a, **k: False)
    form.show_settings()
    form.settings_form.language_box.current(1)
    form.settings_form.ok_button.invoke()
    assert form.settings_form.window.winfo_exists()
    assert form.preferences_path.read_text(encoding="utf-8") == original_settings
    assert not form.restart_requested
    assert form.results_panel.modified
    form.results_panel.modified = False


def test_settings_write_failure_keeps_dialog_and_session(form, monkeypatch):
    def fail(*args):
        raise PermissionError("Read-only settings directory")

    monkeypatch.setattr("formextractor.mainform.save_language", fail)
    form.show_settings()
    form.settings_form.language_box.current(1)
    form.settings_form.ok_button.invoke()
    assert form.test_errors[-1][0] == "Cannot save settings"
    assert form.settings_form.window.winfo_exists()
    assert not form.restart_requested


@pytest.mark.parametrize("language", ["en", "de", "fr", "es", "pt", "it", "uk", "ru"])
def test_localized_desktop_dialogs_and_file_filters(desktop, tmp_path, monkeypatch, language):
    from formextractor.localization import Translator
    from formextractor.settings import LANGUAGES, save_language

    path = tmp_path / "settings.json"
    save_language(language, path)
    root = tk.Toplevel(desktop)
    root.withdraw()
    window = MainForm(root, preferences_path=path)
    tr = Translator(language)
    try:
        assert window.menu.entrycget(0, "label") == tr("file")
        assert window.import_button.cget("text") == ""
        assert window.import_button.cget("image")
        assert window.import_tooltip.text == tr("select_template")
        assert window.select_folder_button.cget("text") == ""
        assert window.select_folder_button.cget("image")
        assert window.select_folder_tooltip.text == tr("select_folder")
        assert window.status.get() == tr("start")
        dialogs = []
        monkeypatch.setattr(
            "formextractor.mainform.filedialog.askopenfilename",
            lambda **kwargs: dialogs.append(kwargs),
        )
        window.import_document()
        assert dialogs[0]["filetypes"][0][0] == tr("documents_images")
        window.show_settings()
        assert window.settings_form.language.get() == LANGUAGES[language]
        assert window.settings_form.cancel_button.cget("text") == tr("cancel")
        window.settings_form.close()
        window.show_about()
        assert window.about_form.window.title() == tr("about")
        assert window.about_form.version_label.cget("text").startswith(tr("version", version=""))
        window.about_form.close_button.invoke()
    finally:
        window.close()


def test_main_restarts_with_saved_language(tmp_path, desktop):
    # A standalone app has one Tk interpreter. Isolate it from the suite's
    # persistent desktop root and its Tcl callbacks, which share an event queue.
    script = """
import sys
from pathlib import Path
import formextractor.mainform as module

sessions = []
errors = []
original_form = module.MainForm
module.messagebox.showwarning = lambda *a, **k: None

def create(root):
    window = original_form(root, preferences_path=Path(sys.argv[1]))
    sessions.append(window)
    def interact():
        try:
            if len(sessions) == 1:
                window.show_settings()
                window.settings_form.language_box.current(2)
                window.settings_form.apply()
            else:
                assert window.tr.language == 'fr'
                assert window.file_menu.entrycget(0, 'label') == 'Importer...'
                window.close()
        except Exception as exc:
            errors.append(repr(exc))
            root.quit()
            root.destroy()
    root.after(10, interact)
    return window

module.MainForm = create
assert module.main() == 0
assert not errors, errors
assert len(sessions) == 2
"""
    completed = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "settings.json")],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_zoom_buttons_wheel_and_limits(form, image_path):
    from formextractor.mainform import MAX_ZOOM, MIN_ZOOM

    assert form.zoom_in_button.instate(["disabled"])
    assert form.zoom_out_button.instate(["disabled"])
    form.root.deiconify()
    form.root.update()
    form.load_document(image_path)
    original_size = (form.photo.width(), form.photo.height())
    source_pixels = form.preview.tobytes()
    form.zoom_in_button.invoke()
    assert form.photo.width() > original_size[0]
    assert form.zoom_label.get() == "125%"
    form.zoom_out_button.invoke()
    assert (form.photo.width(), form.photo.height()) == original_size
    form.canvas.event_generate("<MouseWheel>", delta=120)
    assert form.zoom_level == 1.25
    form.canvas.event_generate("<MouseWheel>", delta=-120)
    assert form.zoom_level == 1.0
    form.canvas.event_generate("<Button-4>")
    assert form.zoom_level == 1.25
    form.canvas.event_generate("<Button-5>")
    assert form.zoom_level == 1.0
    for _ in range(12):
        form.zoom(1)
    assert form.zoom_level == MAX_ZOOM
    assert form.zoom_in_button.instate(["disabled"])
    for _ in range(20):
        form.zoom(-1)
    assert form.zoom_level == MIN_ZOOM
    assert form.zoom_out_button.instate(["disabled"])
    assert form.preview.tobytes() == source_pixels


def test_zoomed_preview_scrolls_and_keeps_zoom_for_new_document(form, tmp_path):
    from PIL import Image

    source = tmp_path / "large.png"
    Image.new("RGB", (1000, 1400), "white").save(source)
    form.root.deiconify()
    form.root.update()
    form.load_document(source)
    form.zoom(6)
    assert form.photo.height() > form.canvas.winfo_height()
    assert form.canvas.yview()[1] - form.canvas.yview()[0] < 1
    form.canvas.yview_moveto(1)
    assert form.canvas.yview()[1] == pytest.approx(1, abs=0.01)
    form.canvas.xview_moveto(1)
    assert form.canvas.xview()[1] == pytest.approx(1, abs=0.01)
    zoom = form.zoom_level
    form.load_document(source)
    assert form.zoom_level == zoom
    assert form.zoom_label.get() == f"{zoom:.0%}"
    assert sum(form.canvas.yview()) / 2 == pytest.approx(0.5, abs=0.01)


def test_recognize_and_save_menu_use_selected_language(
    form, image_path, result, monkeypatch, tmp_path
):
    assert form.file_menu.entrycget(1, "label") == "Recognize"
    assert form.file_menu.entrycget(2, "label") == "Save as"
    assert form.file_menu.entrycget(1, "state") == "disabled"
    assert form.file_menu.entrycget(2, "state") == "disabled"
    form.load_document(image_path)
    add_test_area(form)
    choice = next(label for label, code in form.ocr_choices.items() if code == "uk")
    form.ocr_language.set(choice)
    form.job_factory = FakeJob
    form.file_menu.invoke(1)
    job = form.job
    assert job.started and job.lang == "uk"
    assert form.ocr_language_box.instate(["disabled"])
    assert form.file_menu.entrycget(1, "state") == "disabled"
    assert form.file_menu.entrycget(2, "state") == "disabled"
    job.message = ("result", result.model_dump_json())
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    assert form.ocr_language_box.instate(["readonly", "!disabled"])
    assert form.file_menu.entrycget(1, "state") == "normal"
    assert form.file_menu.entrycget(2, "state") == "normal"
    destination = tmp_path / "result.txt"
    monkeypatch.setattr(
        "formextractor.mainform.filedialog.asksaveasfilename", lambda **kwargs: str(destination)
    )
    form.save_menu.invoke(0)
    assert "Identifier,00123" in destination.read_text(encoding="utf-8")


def test_source_actions_and_zoom_layout(form):
    form.root.deiconify()
    form.root.geometry("820x560")
    form.root.update()
    left = form.root.nametowidget(form.panes.panes()[0])
    assert form.import_button.master.master == left
    assert form.exit_button.master == form.import_button.master
    assert form.exit_button.grid_info()["row"] == form.import_button.grid_info()["row"]
    assert form.exit_button.winfo_rootx() > form.mask_entry.winfo_rootx()
    assert form.import_button.master == form.filename_label.master
    assert form.import_button.grid_info()["row"] == form.filename_label.grid_info()["row"]
    assert form.filename_label.winfo_rootx() >= (
        form.import_button.winfo_rootx() + form.import_button.winfo_width()
    )
    assert form.ocr_language_label.grid_info()["row"] == form.ocr_language_box.grid_info()["row"]
    assert form.stop_button.winfo_rootx() < form.save_button.winfo_rootx()
    assert form.delimiter_entry.master.grid_info()["row"] == form.save_button.grid_info()["row"]
    assert form.delimiter_entry.winfo_rootx() >= (
        form.save_button.winfo_rootx() + form.save_button.winfo_width()
    )
    assert form.save_areas_checkbox.master == form.ocr_language_box.master
    assert form.save_areas_checkbox.grid_info()["row"] >= form.ocr_language_box.grid_info()["row"]
    assert form.save_areas_checkbox.winfo_rootx() + form.save_areas_checkbox.winfo_width() <= (
        form.save_areas_checkbox.master.winfo_rootx()
        + form.save_areas_checkbox.master.winfo_width()
    )
    assert form.zoom_in_button.winfo_rooty() > (
        form.canvas.winfo_rooty() + form.canvas.winfo_height()
    )
    assert (
        form.zoom_out_button.winfo_rootx() < form.previous_button.winfo_rootx()
        or form.zoom_out_button.winfo_rooty() < form.previous_button.winfo_rooty()
    )
    assert not form.zoom_in_button.cget("text")
    assert form.zoom_in_button.cget("image")
    assert len(form.area_buttons) == 12
    for (kind, _), button in form.area_buttons.items():
        assert button.cget("image")
        assert button.master.cget("text") == form.tr(f"area_type_{kind}")
        assert button.winfo_ismapped()
        controls = button.master.master
        assert controls.master == form.ocr_language_box.master
        assert controls.grid_info()["row"] <= form.ocr_language_box.grid_info()["row"]
        assert (
            button.winfo_rootx() + button.winfo_width() <= form.ocr_language_label.winfo_rootx()
            or button.winfo_rooty() + button.winfo_height()
            <= form.ocr_language_label.winfo_rooty()
        )
        assert not int(button.pack_info()["expand"])
        assert button.winfo_width() <= form.zoom_in_button.winfo_width()
        assert (
            button.winfo_rootx() + button.winfo_width() <= left.winfo_rootx() + left.winfo_width()
        )


def area_point(form, x, y):
    left, top, width, height = form.area_editor.image_box
    return {
        "x": round(left + x * width - form.canvas.canvasx(0)),
        "y": round(top + y * height - form.canvas.canvasy(0)),
    }


def draw_area(form, start=(0.1, 0.2), end=(0.6, 0.7), *, kind="text"):
    if form.area_editor.mode != "add" or form.area_editor.kind != kind:
        form.area_buttons[kind, "add"].invoke()
    form.canvas.event_generate("<ButtonPress-1>", **area_point(form, *start))
    form.canvas.event_generate("<B1-Motion>", **area_point(form, *end))
    form.canvas.event_generate("<ButtonRelease-1>", **area_point(form, *end))


def test_new_table_with_faint_borders_shows_first_row_areas(form, tmp_path):
    from PIL import Image, ImageDraw

    from formextractor.areas import load_area_definitions

    path = tmp_path / "faint-table.png"
    with Image.new("RGB", (600, 700), "white") as image:
        draw = ImageDraw.Draw(image)
        for y in (100, 150, 200, 250):
            draw.line((30, y, 570, y), fill="#b9b9b9", width=2)
        for x in (30, 270, 570):
            draw.line((x, 100, x, 250), fill="#b9b9b9", width=2)
        draw.line((100, 110, 100, 140), fill="purple", width=2)
        image.save(path)
    form.root.deiconify()
    form.root.update()
    form.load_document(path)
    draw_area(form, (28 / 600, 98 / 700), (575 / 600, 255 / 700), kind="table")

    areas = form.area_editor.areas
    assert [area.kind for area in areas] == ["table", "text", "text"]
    assert [area.name for area in areas] == ["Table1", "Table1.Area1", "Table1.Area2"]
    assert list(form.areas_panel.tree.get_children()) == [str(id(area)) for area in areas]
    outlines = [item for item in form.canvas.find_withtag("areas")
                if form.canvas.type(item) == "rectangle"]
    assert [form.canvas.itemcget(item, "outline") for item in outlines] == [
        "#8a32a8", "#d00000", "#d00000",
    ]
    assert load_area_definitions(path) == areas
    assert not form.test_errors


def test_typed_areas_switch_modes_remove_only_the_selected_type_and_persist(form, image_path):
    from formextractor.areas import load_area_definitions, source_key
    from formextractor.settings import load_settings

    assert all(button.instate(["disabled"]) for button in form.area_buttons.values())
    form.root.deiconify()
    form.root.update()
    form.load_document(image_path)
    for kind in ("text", "number", "date"):
        assert form.area_buttons[kind, "remove"].instate(["disabled"])
        # Overlap the types so removal has to respect type, not stacking order.
        draw_area(form, kind=kind)
        assert form.area_editor.kind == kind and form.area_editor.mode == "add"
        assert form.area_buttons[kind, "add"].instate(["pressed"])
        assert form.area_buttons[kind, "remove"].instate(["!disabled"])
    assert [area.kind for area in form.area_editor.areas] == ["text", "number", "date"]
    assert "areas" not in load_settings(form.preferences_path)["files"][source_key(image_path)]
    stored = [area.model_dump() for area in load_area_definitions(image_path)]
    assert [area["kind"] for area in stored] == ["text", "number", "date"]
    form.load_document(image_path)
    assert [area.kind for area in form.area_editor.areas] == ["text", "number", "date"]
    form.area_buttons["number", "remove"].invoke()
    form.canvas.event_generate("<ButtonPress-1>", **area_point(form, 0.3, 0.4))
    assert [(area.number, area.kind) for area in form.area_editor.areas] == [
        (1, "text"),
        (2, "date"),
    ]
    assert form.area_buttons["number", "remove"].instate(["disabled"])
    assert form.area_editor.mode is None
    form.area_buttons["date", "add"].invoke()
    form.area_buttons["date", "add"].invoke()
    assert form.area_editor.mode is None


def test_draw_zoom_remove_and_restore_areas(form, image_path, tmp_path):
    from formextractor.areas import load_area_definitions, source_key
    from formextractor.settings import load_settings

    form.root.deiconify()
    form.root.update()
    form.load_document(image_path)
    draw_area(form)
    assert form.canvas.cget("cursor") == "crosshair"
    assert len(form.area_editor.areas) == 1
    first = form.area_editor.areas[0]
    assert (first.x1, first.y1, first.x2, first.y2) == pytest.approx((0.1, 0.2, 0.6, 0.7), abs=0.01)
    assert first.number == first.page == 1
    assert form.recognize_button.instate(["!disabled"])
    assert len(form.canvas.find_withtag("areas")) == 2
    form.zoom(3)
    assert form.area_editor.areas[0] == first
    rectangle, label = form.canvas.find_withtag("areas")
    left, top, width, height = form.area_editor.image_box
    assert form.canvas.coords(rectangle) == pytest.approx(
        [
            left + first.x1 * width,
            top + first.y1 * height,
            left + first.x2 * width,
            top + first.y2 * height,
        ]
    )
    assert form.canvas.itemcget(label, "text") == "1: Text (No digits)"
    draw_area(form, (0.7, 0.2), (0.9, 0.6))
    assert [area.number for area in form.area_editor.areas] == [1, 2]
    form.area_buttons["text", "remove"].invoke()
    form.canvas.event_generate("<Motion>", **area_point(form, 0.3, 0.4))
    assert form.canvas.cget("cursor") == "arrow"
    assert form.canvas.find_withtag("remove_pointer")
    form.canvas.event_generate("<ButtonPress-1>", **area_point(form, 0.3, 0.4))
    assert [area.number for area in form.area_editor.areas] == [1]
    assert "areas" not in load_settings(form.preferences_path)["files"][source_key(image_path)]
    stored = [area.model_dump() for area in load_area_definitions(image_path)]
    assert [area["number"] for area in stored] == [1]
    other = tmp_path / "other.png"
    other.write_bytes(image_path.read_bytes())
    form.load_document(other)
    assert not form.area_editor.areas
    form.load_document(image_path)
    assert [area.number for area in form.area_editor.areas] == [1]
    assert len(form.canvas.find_withtag("areas")) == 2


def test_areas_are_page_specific_and_drag_is_clamped(form, tmp_path):
    source = tmp_path / "pages.pdf"
    with pymupdf.open() as document:
        document.new_page(width=200, height=300)
        document.new_page(width=200, height=300)
        document.save(source)
    form.root.deiconify()
    form.root.update()
    form.load_document(source)
    draw_area(form, (0.4, 0.4), (0.1, 0.1))
    assert form.area_editor.areas[0].x1 < form.area_editor.areas[0].x2
    form.turn_page(1)
    assert not form.canvas.find_withtag("areas")
    draw_area(form, (0.5, 0.5), (1.2, 1.2))
    assert form.area_editor.areas[-1].page == 2
    assert form.area_editor.areas[-1].x2 == form.area_editor.areas[-1].y2 == 1.0
    assert len(form.canvas.find_withtag("areas")) == 2
    form.turn_page(-1)
    assert len(form.canvas.find_withtag("areas")) == 2


def test_area_format_edits_validate_and_persist(form, image_path, monkeypatch):
    form.root.deiconify()
    form.root.update()
    form.load_document(image_path)
    draw_area(form, kind="text_with_digits")
    form.root.update()
    panel = form.areas_panel
    area = form.area_editor.areas[0]
    row = str(id(area))
    assert panel.tree.set(row, "format") == "*"
    panel.begin_edit(row, "format")
    panel.cell_editor.delete(0, "end")
    panel.cell_editor.insert(0, "[A-Z]{3}")
    panel.finish_edit()
    assert area.format == "[A-Z]{3}"
    form.root.update()
    panel.begin_edit(row, "format")
    panel.cell_editor.delete(0, "end")
    panel.cell_editor.insert(0, "[0-9]+")
    panel.finish_edit(commit=False)
    assert area.format == "[A-Z]{3}"
    panel.begin_edit(row, "format")
    panel.cell_editor.delete(0, "end")
    panel.cell_editor.insert(0, "[")
    errors = []
    monkeypatch.setattr("formextractor.areas_panel.messagebox.showerror",
                        lambda *args, **kwargs: errors.append(args))
    panel.finish_edit()
    assert errors and area.format == "[A-Z]{3}"
    form.load_document(image_path)
    assert form.area_editor.areas[0].format == "[A-Z]{3}"


def test_regex_help_geometry_is_saved_and_restored(form):
    from formextractor.settings import load_settings

    form.root.deiconify()
    form.root.update()
    panel = form.areas_panel
    assert panel.tree.heading("format", "text") == "Format"
    assert panel.info_button.winfo_y() > panel.delete_button.winfo_y()
    seen = []
    splits = []
    column_widths = []
    minimum_widths = []
    saved_widths = []

    def inspect_and_close():
        window = next(child for child in panel.winfo_children() if isinstance(child, tk.Toplevel))
        panes = next(child for child in window.winfo_children()
                     if isinstance(child, tk.ttk.Panedwindow))
        splits.append((panes.sashpos(0), panes.winfo_height()))
        tables = [child for block in panes.winfo_children() for child in block.winfo_children()
                  if isinstance(child, tk.ttk.Treeview)]
        column_widths.append([
            [table.column(column, "width") for column in ("pattern", "meaning")]
            for table in tables
        ])
        minimum_widths.append([table.column("pattern", "minwidth") for table in tables])
        seen.append((window.geometry(), window.winfo_screenwidth(), window.winfo_screenheight()))
        window.geometry("640x320+90+100")
        window.update()
        panes.sashpos(0, 100)
        for table, width in zip(tables, (180, 240), strict=True):
            table.column("pattern", width=width)
        window.update_idletasks()
        saved_widths.append([
            [table.column(column, "width") for column in ("pattern", "meaning")]
            for table in tables
        ])
        window.tk.call(window.protocol("WM_DELETE_WINDOW"))

    for _ in range(2):
        form.root.after(200, inspect_and_close)
        panel.info_button.invoke()
    geometry, screen_width, screen_height = seen[0]
    size, x, y = geometry.split("+")
    width, height = map(int, size.split("x"))
    assert abs(int(x) - (screen_width - width) // 2) <= 2
    assert abs(int(y) - (screen_height - height) // 2) <= 2
    assert seen[1][0] == "640x320+90+100"
    assert load_settings(form.preferences_path)["regex_help_geometry"] == "640x320+90+100"
    assert splits[1][0] == 100
    assert minimum_widths == [[150, 150], [150, 150]]
    assert column_widths[1] == saved_widths[0]
    assert [widths[0] for widths in column_widths[1]] == [180, 240]
    assert load_settings(form.preferences_path)["regex_help_column_widths"] == {
        name: dict(zip(("pattern", "meaning"), widths, strict=True))
        for name, widths in zip(("common", "defaults"), saved_widths[1], strict=True)
    }
    assert load_settings(form.preferences_path)["regex_help_split_fraction"] == (
        100 / splits[1][1]
    )


def test_areas_grid_edits_moves_and_restores_template(form, image_path):
    form.root.deiconify()
    form.root.update()
    form.load_document(image_path)
    for kind in ("text", "number", "date"):
        draw_area(form, kind=kind)
    form.root.update()
    panel = form.areas_panel
    tree = panel.tree
    first, second, third = form.area_editor.areas
    assert [tree.heading(column, "text") for column in tree["columns"]] == [
        "Serial Number",
        "Name",
        "Type",
        "Format",
        "Source type",
    ]
    assert [tree.item(row, "values") for row in tree.get_children()] == [
        ("1", "Area 1", "Text (No digits)", AREA_FORMATS["text"], "Handwritten text"),
        ("2", "Area 2", "Decimal", AREA_FORMATS["number"], "Handwritten text"),
        ("3", "Area 3", "Date", AREA_FORMATS["date"], "Handwritten text"),
    ]
    assert panel.winfo_rooty() > (
        form.results_panel.winfo_rooty() + form.results_panel.winfo_height()
    )
    panel.begin_edit(str(id(first)), "number")
    assert panel.cell_editor is None
    panel.begin_edit(str(id(first)), "name")
    form.root.update()
    assert panel.cell_editor is not None
    panel.cell_editor.delete(0, "end")
    panel.cell_editor.insert(0, "Invoice total")
    panel.finish_edit()
    assert first.name == "Invoice total"
    form.root.update()
    panel.begin_edit(str(id(first)), "kind")
    combo = panel.cell_editor
    assert combo.cget("values")[:2] == ("Text (No digits)", "Text {With digits}")
    combo.tk.call("ttk::combobox::Post", str(combo))
    form.root.update()
    assert panel.cell_editor is combo
    combo.tk.call("ttk::combobox::Unpost", str(combo))
    panel.cell_editor.current(2)
    panel.cell_editor.event_generate("<<ComboboxSelected>>")
    assert first.kind == "number"
    assert first.recognition_format == AREA_FORMATS["number"]
    assert form.canvas.itemcget(form.canvas.find_withtag("areas")[1], "text") == "1: Decimal"
    panel.begin_edit(str(id(first)), "source_type")
    combo = panel.cell_editor
    assert str(combo.cget("state")) == "readonly"
    assert combo.cget("values") == ("Handwritten text", "Printed text", "All types")
    combo.tk.call("ttk::combobox::Post", str(combo))
    form.root.update()
    assert panel.cell_editor is combo
    combo.tk.call("ttk::combobox::Unpost", str(combo))
    combo.current(1)
    combo.event_generate("<<ComboboxSelected>>")
    assert first.source_type == "printed"
    panel.down_button.invoke()
    assert form.area_editor.areas == [second, first, third]
    assert [area.number for area in form.area_editor.areas] == [1, 2, 3]
    assert panel.selected_area() is first
    assert tree.item(str(id(first)), "values") == (
        "2", "Invoice total", "Decimal", AREA_FORMATS["number"], "Printed text",
    )
    panel.up_button.invoke()
    assert form.area_editor.areas == [first, second, third]
    assert panel.up_button.instate(["disabled"])
    panel.down_button.invoke()
    expected = [area.model_dump() for area in form.area_editor.areas]
    form.load_document(image_path)
    assert [area.model_dump() for area in form.area_editor.areas] == expected
    assert [tree.item(row, "values") for row in tree.get_children()] == [
        ("1", "Area 1", "Decimal", AREA_FORMATS["number"], "Handwritten text"),
        ("2", "Invoice total", "Decimal", AREA_FORMATS["number"], "Printed text"),
        ("3", "Area 3", "Date", AREA_FORMATS["date"], "Handwritten text"),
    ]


@pytest.mark.parametrize("selected_indices", [(1, 2), (1, 3), (0, 1, 3)])
def test_areas_multi_selection_moves_and_deletes(form, image_path, selected_indices):
    form.root.deiconify()
    form.root.update()
    form.load_document(image_path)
    for _ in range(5):
        draw_area(form)
    panel = form.areas_panel
    original = list(form.area_editor.areas)
    rows = [str(id(original[i])) for i in selected_indices]
    panel.tree.selection_set(rows)
    panel.tree.focus(rows[-1])
    form.root.update()
    assert str(panel.tree.cget("selectmode")) == "extended"
    panel.up_button.invoke()
    expected_orders = {
        (1, 2): [1, 2, 0, 3, 4],
        (1, 3): [1, 0, 3, 2, 4],
        (0, 1, 3): [0, 1, 3, 2, 4],
    }
    assert form.area_editor.areas == [original[i] for i in expected_orders[selected_indices]]
    assert set(panel.tree.selection()) == set(rows)
    assert panel.tree.focus() == rows[-1]
    panel.down_button.invoke()
    expected_down = [2, 0, 1, 3, 4] if selected_indices == (0, 1, 3) else list(range(5))
    assert form.area_editor.areas == [original[i] for i in expected_down]
    assert set(panel.tree.selection()) == set(rows)
    panel.delete_button.invoke()
    remaining = [original[i] for i in range(5) if i not in selected_indices]
    assert form.area_editor.areas == remaining
    assert [area.number for area in remaining] == list(range(1, len(remaining) + 1))
    assert len(panel.tree.selection()) == 1
    form.load_document(image_path)
    assert [area.model_dump() for area in form.area_editor.areas] == [
        area.model_dump() for area in remaining
    ]
    panel.tree.selection_set(panel.tree.get_children())
    form.root.update()
    assert panel.up_button.instate(["disabled"])
    assert panel.down_button.instate(["disabled"])
    form.area_editor.enabled = False
    panel.update_controls()
    panel.move(1)
    panel.delete()
    assert len(form.area_editor.areas) == len(remaining)
    form.area_editor.enabled = True
    panel.update_controls()
    panel.delete_button.invoke()
    assert not form.area_editor.areas


@pytest.mark.parametrize("source_index, source_type", [(1, "printed"), (2, "all")])
def test_source_type_edit_cancels_and_commits_to_recognition_job(
    form, image_path, source_index, source_type
):
    form.root.deiconify()
    form.root.update()
    form.load_document(image_path)
    draw_area(form)
    form.root.update()
    panel = form.areas_panel
    area = form.area_editor.areas[0]
    row = str(id(area))
    panel.begin_edit(row, "source_type")
    panel.cell_editor.current(1)
    panel._end_edit(commit=False)
    assert area.source_type == "handwritten"
    panel.begin_edit(row, "source_type")
    panel.cell_editor.current(source_index)
    form.job_factory = FakeJob
    form.recognize()
    assert form.job.options["areas"][0]["source_type"] == source_type
    panel.begin_edit(row, "source_type")
    assert panel.cell_editor is None
    form.stop_recognition()
    draw_area(form, kind="number")
    assert form.area_editor.areas[-1].source_type == "handwritten"


def test_area_edits_cancel_and_lock_during_recognition(form, image_path):
    form.root.deiconify()
    form.root.update()
    form.load_document(image_path)
    draw_area(form)
    draw_area(form, kind="date")
    form.root.update()
    panel = form.areas_panel
    first = form.area_editor.areas[0]
    row = str(id(first))
    panel.begin_edit(row, "name")
    panel.cell_editor.delete(0, "end")
    panel.cell_editor.insert(0, "Discard me")
    panel._end_edit(commit=False)
    assert first.name is None
    panel.begin_edit(row, "name")
    panel.cell_editor.delete(0, "end")
    panel.cell_editor.insert(0, "Keep me")
    form.job_factory = FakeJob
    form.recognize()
    assert form.job.options["areas"][0]["name"] == "Keep me"
    assert panel.cell_editor is None
    assert panel.up_button.instate(["disabled"])
    assert panel.down_button.instate(["disabled"])
    assert panel.delete_button.instate(["disabled"])
    panel.begin_edit(row, "kind")
    assert panel.cell_editor is None
    panel.move(1)
    panel.delete()
    assert len(form.area_editor.areas) == 2
    assert form.area_editor.areas[0] is first
    form.stop_recognition()
    assert panel.down_button.instate(["!disabled"])
    assert panel.delete_button.instate(["!disabled"])


@pytest.mark.parametrize("from_panel", [False, True])
def test_area_deletion_renumbers_all_pages_and_grid(form, tmp_path, from_panel):
    source = tmp_path / "pages.pdf"
    with pymupdf.open() as document:
        document.new_page()
        document.new_page()
        document.save(source)
    form.root.deiconify()
    form.root.update()
    form.load_document(source)
    draw_area(form)
    form.turn_page(1)
    draw_area(form, kind="date")
    form.turn_page(-1)
    panel = form.areas_panel
    if from_panel:
        assert panel.delete_button.instate(["disabled"])
        panel.tree.selection_set(str(id(form.area_editor.areas[0])))
        form.root.update()
        assert panel.delete_button.instate(["!disabled"])
        assert panel.delete_button.winfo_rooty() > panel.down_button.winfo_rooty()
        panel.delete_button.invoke()
        assert panel.delete_button.instate(["!disabled"])
        assert panel.selected_area() is form.area_editor.areas[0]
    else:
        form.area_buttons["text", "remove"].invoke()
        form.canvas.event_generate("<ButtonPress-1>", **area_point(form, 0.3, 0.4))
    (remaining,) = form.area_editor.areas
    assert (remaining.number, remaining.page) == (1, 2)
    tree = form.areas_panel.tree
    assert [tree.item(row, "values") for row in tree.get_children()] == [
        ("1", "Area 1", "Date", AREA_FORMATS["date"], "Handwritten text")
    ]
    form.turn_page(1)
    assert form.canvas.itemcget(form.canvas.find_withtag("areas")[1], "text") == "1: Date"
    form.load_document(source)
    assert [(area.number, area.page) for area in form.area_editor.areas] == [(1, 2)]


def test_window_language_mask_and_templates_survive_reopen(
    desktop, tmp_path, image_path, monkeypatch
):
    preferences = tmp_path / "persistent.json"
    root = tk.Toplevel(desktop)
    window = MainForm(root, preferences_path=preferences)
    root.geometry("950x680+80+90")
    root.update()
    window.load_document(image_path)
    draw_area(window)
    folder = tmp_path / "recognition inputs"
    folder.mkdir()
    monkeypatch.setattr(
        "formextractor.mainform.filedialog.askdirectory", lambda **kwargs: str(folder)
    )
    window.select_folder_button.invoke()
    window.ocr_language.set(
        next(label for label, code in window.ocr_choices.items() if code == "uk")
    )
    window.file_mask.set("scan*.png")
    window.include_subfolders_checkbox.invoke()
    window.save_areas_checkbox.invoke()
    window.zoom(2)
    zoom = window.zoom_level
    window.panes.sashpos(0, 400)
    window.right_panes.sashpos(0, 350)
    root.update()
    geometry = root.geometry()
    fraction = window.panes.sashpos(0) / window.panes.winfo_width()
    areas_fraction = window.right_panes.sashpos(0) / window.right_panes.winfo_height()
    window.close()
    root = tk.Toplevel(desktop)
    reopened = MainForm(root, preferences_path=preferences)
    root.update()
    try:
        assert root.geometry() == geometry
        assert reopened.ocr_choices[reopened.ocr_language.get()] == "uk"
        assert reopened.file_mask.get() == "scan*.png"
        assert reopened.recognition_folder == folder
        assert reopened.folder_path.get() == str(folder)
        assert reopened.filename.get() == image_path.name
        assert reopened.include_subfolders.get() is True
        assert reopened.save_areas.get() is True
        assert reopened.zoom_level == zoom
        assert reopened.panes.sashpos(0) / reopened.panes.winfo_width() == pytest.approx(
            fraction, abs=0.005
        )
        assert reopened.right_panes.sashpos(0) / reopened.right_panes.winfo_height() == (
            pytest.approx(areas_fraction, abs=0.005)
        )
        assert reopened.source == image_path
        assert reopened.zoom_level == zoom
        assert len(reopened.area_editor.areas) == 1
        assert len(reopened.canvas.find_withtag("areas")) == 2
    finally:
        reopened._shutdown()


@pytest.mark.parametrize("remove_areas", [False, True])
def test_close_saves_latest_area_coordinates_and_reopens_last_page(desktop, tmp_path, remove_areas):
    from formextractor.areas import load_area_definitions, source_key
    from formextractor.settings import load_settings

    source = tmp_path / "pages.pdf"
    with pymupdf.open() as document:
        document.new_page(width=200, height=300)
        document.new_page(width=300, height=200)
        document.save(source)
    preferences = tmp_path / "settings.json"
    window = MainForm(tk.Toplevel(desktop), preferences_path=preferences)
    window.load_document(source)
    window.area_editor.areas = [
        RecognitionArea(number=1, page=1, x1=0.1, y1=0.2, x2=0.5, y2=0.7),
        RecognitionArea(number=3, page=2, x1=0.25, y1=0.3, x2=0.8, y2=0.9),
    ]
    window._areas_changed()
    # Closing must flush the latest state even without an autosave notification.
    window.area_editor.areas = (
        []
        if remove_areas
        else [
            window.area_editor.areas[0],
            RecognitionArea(number=2, page=2, x1=0.2, y1=0.1, x2=0.6, y2=0.75),
        ]
    )
    expected = list(window.area_editor.areas)
    window.turn_page(1)
    window.close()
    stored = load_settings(preferences)
    assert "areas" not in stored["files"][source_key(source)]
    assert load_area_definitions(source) == expected
    assert stored["last_source"] == str(source.resolve())
    assert stored["last_page"] == 2
    reopened = MainForm(tk.Toplevel(desktop), preferences_path=preferences)
    try:
        reopened.root.update()
        assert reopened.source == source
        assert reopened.page_number == reopened.area_editor.page == 2
        assert reopened.area_editor.areas == expected
        assert len(reopened.canvas.find_withtag("areas")) == (0 if remove_areas else 2)
    finally:
        reopened._shutdown()


@pytest.mark.parametrize("saved_page", [0, 99, "2", None, True])
def test_invalid_saved_page_restores_first_page(desktop, tmp_path, image_path, saved_page):
    from formextractor.settings import update_settings

    preferences = tmp_path / "settings.json"
    update_settings({"last_source": str(image_path), "last_page": saved_page}, preferences)
    reopened = MainForm(tk.Toplevel(desktop), preferences_path=preferences)
    try:
        assert reopened.source == image_path
        assert reopened.page_number == 1
    finally:
        reopened._shutdown()


@pytest.mark.parametrize("source_kind", ["missing", "broken", "invalid"])
def test_unavailable_last_document_keeps_saved_areas(desktop, tmp_path, monkeypatch, source_kind):
    from formextractor.areas import load_area_definitions, source_key
    from formextractor.settings import load_settings, update_settings

    source = tmp_path / "scan.png"
    if source_kind == "broken":
        source.write_bytes(b"not an image")
    preferences = tmp_path / "settings.json"
    files = {
        source_key(source): {
            "areas": [
                RecognitionArea(number=1, page=1, x1=0.1, y1=0.2, x2=0.5, y2=0.7).model_dump()
            ]
        }
    }
    from formextractor.areas import save_area_definitions

    expected = [RecognitionArea.model_validate(item) for item in files[source_key(source)]["areas"]]
    save_area_definitions(source, expected)
    update_settings(
        {"last_source": [] if source_kind == "invalid" else str(source), "files": files},
        preferences,
    )
    errors = []
    monkeypatch.setattr(
        "formextractor.mainform.messagebox.showerror", lambda *a, **k: errors.append(a)
    )
    reopened = MainForm(tk.Toplevel(desktop), preferences_path=preferences)
    try:
        assert reopened.source is None
        assert reopened.preview is None
        assert not reopened.area_editor.areas
        assert not errors
        reopened.close()
        assert load_settings(preferences)["files"] == {source_key(source): {}}
        assert load_area_definitions(source) == expected
    finally:
        if reopened.root.winfo_exists():
            reopened._shutdown()


@pytest.mark.parametrize("include_subfolders", [False, True])
def test_selected_folder_drives_recognition(
    form, image_path, tmp_path, monkeypatch, include_subfolders
):
    from formextractor.settings import load_settings

    folder = tmp_path / "batch"
    nested = folder / "nested"
    nested.mkdir(parents=True)
    first = folder / "input.png"
    second = nested / "input2.png"
    for path in (first, second, folder / "ignored.png"):
        path.write_bytes(image_path.read_bytes())
    form.load_document(image_path)
    dialogs = []

    def choose_folder(**kwargs):
        dialogs.append(kwargs)
        return str(folder)

    monkeypatch.setattr("formextractor.mainform.filedialog.askdirectory", choose_folder)
    form.select_folder_button.invoke()
    assert dialogs[0]["mustexist"] is True
    assert form.folder_path.get() == str(folder)
    assert load_settings(form.preferences_path)["recognition_folder"] == str(folder)
    # Replacing the template must preserve the separately selected batch folder.
    form.load_document(image_path)
    add_test_area(form)
    form.file_mask.set("input*.png")
    form.include_subfolders.set(include_subfolders)
    form.job_factory = FakeJob
    form.recognize()
    assert form.job.source == str(image_path)
    expected = [str(first), str(second)] if include_subfolders else [str(first)]
    assert form.job.options["sources"] == expected
    assert form.select_folder_button.instate(["disabled"])
    form.select_folder()
    assert len(dialogs) == 1
    form.stop_recognition()
    assert form.select_folder_button.instate(["!disabled"])
    monkeypatch.setattr("formextractor.mainform.filedialog.askdirectory", lambda **kwargs: "")
    form.select_folder_button.invoke()
    assert form.recognition_folder == folder


@pytest.mark.parametrize("include_subfolders", [False, True])
def test_recognition_uses_include_subfolders_checkbox(
    form, image_path, tmp_path, include_subfolders
):
    form.load_document(image_path)
    add_test_area(form)
    nested = tmp_path / "nested"
    nested.mkdir()
    nested_source = nested / image_path.name
    nested_source.write_bytes(image_path.read_bytes())
    assert form.include_subfolders.get() is False
    if include_subfolders:
        form.include_subfolders_checkbox.invoke()
    form.job_factory = FakeJob
    form.recognize()
    expected = {str(image_path), str(nested_source)} if include_subfolders else {str(image_path)}
    assert set(form.job.options["sources"]) == expected
    assert form.include_subfolders_checkbox.instate(["disabled"])
    form.stop_recognition()
    assert form.include_subfolders_checkbox.instate(["!disabled"])


@pytest.mark.parametrize("language", ["en", "de", "fr", "es", "pt", "it", "uk", "ru"])
def test_include_subfolders_label_and_layout(desktop, tmp_path, language):
    from formextractor.settings import save_language

    preferences = tmp_path / "settings.json"
    save_language(language, preferences)
    root = tk.Toplevel(desktop)
    window = MainForm(root, preferences_path=preferences)
    root.geometry("820x560")
    root.update()
    try:
        checkbox = window.include_subfolders_checkbox
        entry = window.mask_entry
        assert checkbox.cget("text") == window.tr("include_subfolders")
        assert entry.winfo_rootx() >= checkbox.winfo_rootx() + checkbox.winfo_width()
        assert checkbox.grid_info()["row"] == entry.grid_info()["row"]
        header = checkbox.master.master
        folder_button = window.select_folder_button
        folder_label = window.folder_path_label
        assert {child.grid_info()["row"] for child in header.winfo_children()} == {0}
        assert folder_button.winfo_rootx() >= (
            window.filename_label.winfo_rootx() + window.filename_label.winfo_width()
        )
        assert folder_label.winfo_rootx() >= (
            folder_button.winfo_rootx() + folder_button.winfo_width()
        )
        assert folder_label.winfo_rootx() + folder_label.winfo_width() <= (
            window.exit_button.winfo_rootx()
        )
        assert checkbox.winfo_rootx() + checkbox.winfo_width() <= (
            header.winfo_rootx() + header.winfo_width()
        )
        assert window.exit_button.winfo_rootx() + window.exit_button.winfo_width() <= (
            header.winfo_rootx() + header.winfo_width()
        )
        actions = window.save_button.master
        assert window.delimiter_entry.winfo_rootx() + window.delimiter_entry.winfo_width() <= (
            actions.winfo_rootx() + actions.winfo_width()
        )
    finally:
        window._shutdown()


@pytest.mark.parametrize("area_name", [None, "Invoice total"])
def test_masked_batch_request_displays_and_saves_tabular_results(
    form, image_path, tmp_path, monkeypatch, area_name
):
    from formextractor.areas import BatchResult, BatchRow

    form.load_document(image_path)
    add_test_area(form)
    (tmp_path / "scan2.png").write_bytes(image_path.read_bytes())
    (tmp_path / "ignore.png").write_bytes(image_path.read_bytes())
    form.file_mask.set("scan*.png")
    form.save_areas.set(True)
    if area_name:
        form.root.deiconify()
        form.areas_panel.refresh()
        form.root.update()
        form.areas_panel.begin_edit(str(id(form.area_editor.areas[0])), "name")
        form.areas_panel.cell_editor.delete(0, "end")
        form.areas_panel.cell_editor.insert(0, area_name)
    form.job_factory = FakeJob
    form.recognize()
    job = form.job
    assert [Path(path).name for path in job.options["sources"]] == ["scan.png", "scan2.png"]
    assert job.options["mask"] == "scan*.png"
    assert job.options["save_areas"] is True
    assert form.save_areas_checkbox.instate(["disabled"])
    assert job.options["areas"] == [form.area_editor.areas[0].model_dump()]
    assert form.mask_entry.instate(["disabled"])
    assert all(button.instate(["disabled"]) for button in form.area_buttons.values())
    result = BatchResult(
        source=str(image_path),
        language="en",
        file_mask="scan*.png",
        areas=list(form.area_editor.areas),
        columns=[1],
        rows=[BatchRow(file=path, values=["value"]) for path in job.options["sources"]],
    )
    job.message = ("batch_result", result.model_dump_json())
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    tree = form.results_panel.tree
    assert [tree.heading(column, "text") for column in tree["columns"]] == [
        "File", area_name or "Area 1",
    ]
    assert ("scan2.png", "value") in [tree.item(row, "values") for row in tree.get_children()]
    assert form.result.columns == [1]
    assert "2 file(s)" in form.status.get()
    destination = tmp_path / "batch.json"
    monkeypatch.setattr(
        "formextractor.mainform.filedialog.asksaveasfilename", lambda **kwargs: str(destination)
    )
    form.save()
    assert BatchResult.model_validate_json(destination.read_text(encoding="utf-8")) == result


def test_no_areas_or_no_mask_matches_cannot_start_recognition(form, image_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(
        "formextractor.mainform.messagebox.showwarning", lambda *a, **k: warnings.append(a)
    )
    form.load_document(image_path)
    form.job_factory = FakeJob
    form.recognize()
    assert warnings and form.job is None
    add_test_area(form)
    form.file_mask.set("does-not-exist*.pdf")
    form.recognize()
    assert form.job is None
    assert form.test_errors[-1][1] == "No supported files match the file mask."


def test_progress_updates_current_file_and_stop_cancels_polling(form, image_path, result):
    class ProgressJob(FakeJob):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.notices = []

        def poll(self):
            return self.notices.pop(0) if self.notices else None

    recognize_result(form, image_path, result)
    previous_rows = form.results_panel.rows()
    assert form.stop_button.instate(["disabled"])
    form.job_factory = ProgressJob
    form.recognize()
    job = form.job
    assert image_path.name in form.status.get()
    assert form.stop_button.instate(["!disabled"])
    job.notices = [("progress", "folder/first.pdf"), ("progress", "folder/current.pdf")]
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    assert form.status.get() == "Recognizing: current.pdf"
    assert form.job is job and not job.closed
    pending_poll = form.poll_id
    assert pending_poll is not None
    form.stop_button.invoke()
    assert job.closed
    assert form.job is None and form.poll_id is None
    assert pending_poll not in form.root.tk.call("after", "info")
    assert form.stop_button.instate(["disabled"])
    assert form.recognize_button.instate(["!disabled"])
    assert form.status.get() == "Recognition stopped."
    assert form.results_panel.rows() == previous_rows
    # No stale queued notice from the canceled job can replace the stopped status.
    form._poll_job()
    assert form.status.get() == "Recognition stopped."
    form.recognize()
    assert form.job is not job and form.job.started
    form.stop_button.invoke()


def test_splitter_mask_and_zoom_are_saved_without_closing(form, image_path):
    from formextractor.settings import load_settings

    form.root.deiconify()
    form.root.update()
    form.load_document(image_path)
    form.panes.sashpos(0, 320)
    form.panes.event_generate("<ButtonRelease-1>")
    form.right_panes.sashpos(0, 300)
    form.right_panes.event_generate("<ButtonRelease-1>")
    form.file_mask.set("invoice*.png")
    form.include_subfolders_checkbox.invoke()
    form.zoom(2)
    form.root.after(450, form.root.quit)
    form.root.mainloop()
    stored = load_settings(form.preferences_path)
    assert stored["file_mask"] == "invoice*.png"
    assert stored["include_subfolders"] is True
    assert stored["zoom_level"] == form.zoom_level
    assert stored["split_fraction"] == pytest.approx(320 / form.panes.winfo_width())
    assert stored["areas_split_fraction"] == pytest.approx(300 / form.right_panes.winfo_height())
    assert form.preferences_id is None


def test_area_results_display_before_completion_and_survive_stop(form, image_path):
    from formextractor.areas import BatchRow

    form.load_document(image_path)
    add_test_area(form)
    form.area_editor.areas.append(RecognitionArea(number=2, page=1, x1=0.1, y1=0.1, x2=0.5, y2=0.5))
    form.job_factory = FakeJob
    form.recognize()
    job = form.job
    row = BatchRow(file=str(image_path), values=["First area", None])
    job.message = ("row_result", row.model_dump_json())
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    assert form.job is job and not job.closed
    assert "First area" in str(form.results_panel.rows())
    assert form.result.rows == [row]
    assert not form.results_panel.enabled
    assert form.save_button.instate(["disabled"])

    row.values[1] = "Second area"
    job.message = ("row_result", row.model_dump_json())
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    assert len(form.result.rows) == 1
    assert form.result.rows[0].values == ["First area", "Second area"]
    form.stop_recognition()
    assert "Second area" in str(form.results_panel.rows())
    assert form.save_button.instate(["!disabled"])

    # A new run replaces partial rows instead of retaining a prior run's values.
    form.recognize()
    row.values = ["New run", None]
    form.job.message = ("row_result", row.model_dump_json())
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    assert form.result.rows == [row]
    assert "Second area" not in str(form.results_panel.rows())


def test_table_results_tabs(form, image_path):
    from formextractor.areas import BatchResult, BatchRow, RecognitionArea

    field = RecognitionArea(number=2, page=1, name="Table1.Area1",
                            x1=0.1, x2=0.4, y1=0.1, y2=0.3)
    table = BatchResult(source=str(image_path), language="en", file_mask="*",
                        areas=[field], columns=[2],
                        rows=[BatchRow(file=str(image_path), values=["cell"])])
    result = BatchResult(source=str(image_path), language="en", file_mask="*",
                         areas=[], columns=[], rows=[], tables={"Table1": table})
    form._show_results(result)
    assert [form.result_tabs.tab(tab, "text") for tab in form.result_tabs.tabs()] == [
        "Main", "Table1", "Errors"]
    assert form.table_panels["Table1"].rows()[1][1] == "cell"
    assert list(form.area_buttons)[-2:] == [("table", "add"), ("table", "remove")]
    form._show_results(None)
    assert len(form.result_tabs.tabs()) == 2


def test_errors_tab_updates_streamed_rows_and_clears_on_restart(form, image_path):
    from formextractor.areas import BatchRow

    form.load_document(image_path)
    add_test_area(form)
    form.job_factory = FakeJob
    form.recognize()
    row = BatchRow(file=str(image_path), values=[None], error="Area 1: unreadable\nDetails")
    form.job.message = ("row_result", row.model_dump_json())
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    text = form.errors_panel.text.get("1.0", "end")
    assert str(image_path) in text and "Main [1]" in text
    assert row.error in text
    assert form.errors_panel.text.cget("state") == "disabled"
    form.errors_panel.text.tag_add("sel", "1.0", "end-1c")
    form.errors_panel.text.event_generate("<<Copy>>")
    assert row.error in form.errors_panel.text.clipboard_get()
    form.errors_panel.text.insert("end", "changed")
    assert form.errors_panel.text.get("1.0", "end") == text
    assert form.results_panel.tree.item("0", "values") == (image_path.name, "")

    row.error = "Area 1: format mismatch"
    form.job.message = ("row_result", row.model_dump_json())
    form.root.after_cancel(form.poll_id)
    form._poll_job()
    assert "unreadable" not in form.errors_panel.text.get("1.0", "end")
    form.stop_recognition()
    assert row.error in form.errors_panel.text.get("1.0", "end")
    form.recognize()
    assert form.errors_panel.text.get("1.0", "end").strip() == ""


def test_errors_tab_includes_table_rows(form, image_path):
    from formextractor.areas import BatchResult, BatchRow

    table = BatchResult(
        source=str(image_path), language="en", file_mask="*", areas=[], columns=[],
        rows=[BatchRow(file=str(image_path), values=[], error="Cell unreadable")],
    )
    result = table.model_copy(deep=True)
    result.rows[0].error = "Main error"
    result.tables["Table1"] = table
    form._show_results(result)
    text = form.errors_panel.text.get("1.0", "end")
    assert "Main [1]\nMain error" in text
    assert "Table1 [1]\nCell unreadable" in text
    assert form.table_panels["Table1"].rows() == [["File"], [image_path.name]]
    form._show_results(None)
    assert form.errors_panel.text.get("1.0", "end").strip() == ""


def test_fixed_recognizer_has_no_engine_selector(form, image_path):
    assert not hasattr(form, "ocr_engine_box")
    form.load_document(image_path)
    form.area_editor.areas = [RecognitionArea(number=1, page=1, x1=0, y1=0, x2=1, y2=1)]
    form._persist_settings()
    from formextractor.settings import load_settings
    assert "ocr_engine" not in load_settings(form.preferences_path)
    form.job_factory = FakeJob
    form.recognize()
    assert "engine" not in form.job.options
    form.stop_recognition()


def test_table_results_stream_and_survive_stop(form, image_path):
    from formextractor.areas import BatchRow

    form.load_document(image_path)
    form.area_editor.areas = [
        RecognitionArea(number=1, page=1, kind="table", x1=0, y1=0, x2=1, y2=1),
        RecognitionArea(number=2, page=1, x1=0.1, y1=0.1, x2=0.4, y2=0.3),
    ]
    form.job_factory = FakeJob
    form.recognize()
    panel = form.table_panels["Table1"]
    assert not panel.enabled
    assert form.result.tables["Table1"].rows == []
    form.result_tabs.select(panel)
    table = form.result.tables["Table1"].model_copy(deep=True)
    for filename, value in ((str(image_path), "First"), (str(image_path), "Updated"),
                            ("second.png", "Second file")):
        error = "Table1.Area1: uncertain character" if value == "Updated" else None
        table.rows = [BatchRow(file=filename, values=[value], error=error)]
        form.job.message = ("table_result", ("Table1", table.model_dump_json()))
        form.root.after_cancel(form.poll_id)
        form._poll_job()
        assert form.job is not None
        assert form.table_panels["Table1"] is panel
        assert form.result_tabs.select() == str(panel)
        assert value in str(panel.rows())
        if error:
            assert error in form.errors_panel.text.get("1.0", "end")
    assert len(form.result.tables["Table1"].rows) == 2
    form.stop_recognition()
    assert panel.enabled
    assert "Updated" in str(panel.rows())
    assert "Second file" in str(panel.rows())
    assert "uncertain character" in form.errors_panel.text.get("1.0", "end")
    form.recognize()
    assert form.result.tables["Table1"].rows == []
    assert "Updated" not in str(form.table_panels["Table1"].rows())
    assert "uncertain character" not in form.errors_panel.text.get("1.0", "end")
    assert not form.test_errors


def test_recognition_progress_selects_active_result_tab(form):
    from formextractor.areas import BatchResult

    result = BatchResult(source="scan.png", language="en", file_mask="*",
                         areas=[], columns=[], rows=[])
    result.tables = {name: result.model_copy(deep=True) for name in ("Table1", "Table2")}
    form.result = result
    form._show_results(result)
    form.job = FakeJob("scan.png")
    for name in ("Table1", "Table2", None):
        form.job.message = ("section_progress", name)
        form._poll_job()
        panel = form.results_panel if name is None else form.table_panels[name]
        assert form.result_tabs.select() == str(panel)
        assert form.job is not None
        form.root.after_cancel(form.poll_id)
        form.poll_id = None

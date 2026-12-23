"""Desktop document preview and recognition results."""

import multiprocessing
import re
import sys
import tkinter as tk
import webbrowser
from contextlib import closing
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import pymupdf
from PIL import Image, ImageTk

from .area_editor import AreaEditor
from .areas import (
    BatchResult,
    BatchRow,
    load_area_definitions,
    main_areas,
    matching_files,
    name_table_areas,
    save_area_definitions,
    source_key,
    table_groups,
)
from .areas_panel import AreasPanel
from .dialogs import AboutForm, SettingsForm
from .documents import iter_pages
from .errors import ExtractionError
from .exports import export_contents
from .jobs import RecognitionJob, RecognitionSession
from .localization import Translator
from .ocr_languages import OCR_LANGUAGES
from .output import validate_output_path, write_output
from .recognition_types import AREA_KINDS
from .results_panel import ErrorsPanel, ResultsPanel
from .rotation import pdf_rotation_base, rotate_areas, rotate_page, rotated_document
from .rotation_control import RotationControl
from .schema import DocumentResult
from .settings import (
    candidate_threshold,
    load_candidate_threshold,
    load_language,
    load_settings,
    save_language,
    update_settings,
)
from .widgets import (
    ToolTip,
    arrow_icon,
    bind_clipboard_shortcuts,
    circle_icon,
    exit_icon,
    import_icon,
    rotate_icon,
    zoom_icon,
)

MIN_ZOOM = 0.25
MAX_ZOOM = 4.0
ZOOM_STEP = 1.25


def load_preview(source: Path, number: int = 1) -> tuple[Image.Image, int]:
    """Return an owned preview image and count without keeping a document open."""
    if source.suffix.lower() == ".pdf":
        with pymupdf.open(source) as document:
            if document.needs_pass:
                raise ExtractionError("Unlock this PDF before importing it.")
            count = len(document)
    else:
        with Image.open(source) as document:
            count = getattr(document, "n_frames", 1)
    with closing(iter_pages(source, pages=str(number), dpi=120, max_pixels=2_000_000)) as pages:
        return next(pages).image.copy(), count


class MainForm:
    def __init__(
        self, root: tk.Tk, *, job_factory=RecognitionJob, preferences_path: Path | None = None
    ) -> None:
        self.root = root
        self.recognition_session = RecognitionSession() if job_factory is RecognitionJob else None
        self.job_factory = self.recognition_session or job_factory
        self.preferences_path = preferences_path
        self.preferences = load_settings(preferences_path)
        self.tr = Translator(load_language(preferences_path))
        self.restart_requested = False
        self.settings_form = None
        self.about_form = None
        self.source: Path | None = None
        folder = self.preferences.get("recognition_folder")
        self.recognition_folder = Path(folder) if isinstance(folder, str) and folder else None
        self.result: DocumentResult | BatchResult | None = None
        self.batch_sources = []
        self._batch_started = False
        self.preview: Image.Image | None = None
        self.preview_base: Image.Image | None = None
        self.rotation_base: Image.Image | None = None
        self.rotation_base_angle = 0
        self.photo: ImageTk.PhotoImage | None = None
        self.page_number = 1
        self.page_count = 0
        zoom = self.preferences.get("zoom_level", 1.0)
        self.zoom_level = (
            zoom if isinstance(zoom, (int, float)) and MIN_ZOOM <= zoom <= MAX_ZOOM else 1.0
        )
        self.reset_preview_view = True
        self.zoom_label = tk.StringVar(master=root, value="100%")
        self.ocr_choices = {f"{name} ({code})": code for code, name in OCR_LANGUAGES.items()}
        language = self.preferences.get("ocr_language", "en")
        selected_language = next(
            (label for label, code in self.ocr_choices.items() if code == language), "English (en)"
        )
        self.ocr_language = tk.StringVar(master=root, value=selected_language)
        mask = self.preferences.get("file_mask", "*")
        self.file_mask = tk.StringVar(master=root, value=mask if isinstance(mask, str) else "*")
        self.include_subfolders = tk.BooleanVar(
            master=root, value=self.preferences.get("include_subfolders") is True
        )
        self.save_areas = tk.BooleanVar(
            master=root, value=self.preferences.get("save_areas") is True
        )
        self.delimiter = tk.StringVar(master=root, value=",")
        self.job = None
        self.poll_id = None
        self.resize_id = None
        self.split_id = None
        self.preferences_id = None
        self.split_initialized = False
        self.areas_split_initialized = False
        self.status = tk.StringVar(value=self.tr("start"))
        self.filename = tk.StringVar(value=self.tr("no_document"))
        self.folder_path = tk.StringVar(value=str(self.recognition_folder or ""))
        self.page_label = tk.StringVar(value=self.tr("no_pages"))

        root.title("FormExtractor")
        icon_path = Path(__file__).resolve().parent / "images" / "main.ico"
        if sys.platform == "win32":
            root.iconbitmap(default=str(icon_path))
        else:
            with Image.open(icon_path) as icon:
                self.window_icons = [
                    ImageTk.PhotoImage(icon.ico.getimage(size), master=root)
                    for size in sorted(icon.ico.sizes())
                ]
            root.iconphoto(True, *self.window_icons)
        window = self.preferences.get("window", {})
        if not isinstance(window, dict):
            window = {}
        geometry = window.get("geometry", "1160x780+40+40")
        if not isinstance(geometry, str) or not re.fullmatch(r"\d+x\d+[+-]\d+[+-]\d+", geometry):
            geometry = "1160x780+40+40"
        self.normal_geometry = geometry
        root.geometry(geometry)
        root.minsize(820, 560)
        if window.get("state") == "zoomed":
            try:
                root.state("zoomed")
            except tk.TclError:
                pass
        root.bind("<Configure>", self._remember_geometry, add=True)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)

        self.menu = tk.Menu(root, tearoff=False)
        self.file_menu = tk.Menu(self.menu, tearoff=False)
        self.file_menu.add_command(
            label=self.tr("import"), command=self.import_document, accelerator="Ctrl+O"
        )
        self.file_menu.add_command(label=self.tr("recognize"), command=self.recognize)
        self.save_menu = tk.Menu(self.file_menu, tearoff=False)
        self._add_save_formats(self.save_menu)
        self.file_menu.add_cascade(label=self.tr("save"), menu=self.save_menu, accelerator="Ctrl+S")
        self.file_menu.add_command(label=self.tr("stop"), command=self.stop_recognition)
        self.file_menu.add_command(label=self.tr("settings"), command=self.show_settings)
        self.file_menu.add_separator()
        self.file_menu.add_command(label=self.tr("exit"), command=self.close)
        self.menu.add_cascade(label=self.tr("file"), menu=self.file_menu)
        self.help_menu = tk.Menu(self.menu, tearoff=False)
        self.help_menu.add_command(
            label=self.tr("app_manual"), command=self.show_manual, accelerator="F1"
        )
        self.help_menu.add_command(label=self.tr("about"), command=self.show_about)
        self.menu.add_cascade(label=self.tr("help"), menu=self.help_menu)
        root.bind("<F1>", lambda event: self.show_manual())
        root.configure(menu=self.menu)

        # The native Windows sash is flat. Use Tk's raised sash element while
        # retaining ttk's drag handling, resize cursor, and saved position.
        style = ttk.Style(root)
        if "FormExtractor.vsash" not in style.element_names():
            style.element_create("FormExtractor.vsash", "from", "classic", "Sash.vsash")
        style.layout("Vertical.Sash", [("FormExtractor.vsash", {"sticky": "ns"})])
        style.configure(
            "Vertical.Sash",
            sashrelief="raised",
            sashthickness=max(1, root.winfo_pixels("2m")),
            sashpad=0,
            handlesize=0,
            background=style.lookup("TFrame", "background") or "#d9d9d9",
        )
        if "FormExtractor.hsash" not in style.element_names():
            style.element_create("FormExtractor.hsash", "from", "classic", "Sash.hsash")
        style.layout("Horizontal.Sash", [("FormExtractor.hsash", {"sticky": "ew"})])
        style.configure(
            "Horizontal.Sash",
            sashrelief="raised",
            sashthickness=max(1, root.winfo_pixels("2m")),
            sashpad=0,
            handlesize=0,
            background=style.lookup("TFrame", "background") or "#d9d9d9",
        )
        panes = ttk.Panedwindow(root, orient="horizontal")
        self.panes = panes
        panes.grid(row=0, column=0, sticky="nsew", padx=16, pady=(12, 0))
        left = ttk.Frame(panes, padding=(0, 0, 8, 0))
        right = ttk.Frame(panes, padding=(8, 0, 0, 0))
        panes.add(left, weight=1)
        panes.add(right, weight=1)
        panes.bind("<Configure>", self._schedule_initial_split)
        panes.bind("<ButtonRelease-1>", self._schedule_preferences_save, add=True)

        left.columnconfigure(0, weight=1)
        left.rowconfigure(2, weight=1)
        ttk.Label(left, text=self.tr("preview"), font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        source_header = ttk.Frame(left)
        source_header.grid(row=1, column=0, sticky="ew", pady=(0, 8))
        source_header.columnconfigure(1, weight=1)
        source_header.columnconfigure(3, weight=2)
        self.import_icons = {
            disabled: import_icon(root, disabled=disabled) for disabled in (False, True)
        }
        self.import_button = ttk.Button(
            source_header,
            image=(self.import_icons[False], "disabled", self.import_icons[True]),
            command=self.import_document,
        )
        self.import_button.grid(row=0, column=0, padx=(0, 4))
        self.import_tooltip = ToolTip(self.import_button, self.tr("select_template"))
        self.filename_label = ttk.Label(
            source_header, textvariable=self.filename, anchor="w", justify="left", width=1
        )
        self.filename_label.grid(row=0, column=1, sticky="ew")
        self.filename_tooltip = ToolTip(self.filename_label, self.filename.get())
        self.select_folder_button = ttk.Button(
            source_header,
            image=(self.import_icons[False], "disabled", self.import_icons[True]),
            command=self.select_folder,
        )
        self.select_folder_button.grid(row=0, column=2, padx=4)
        self.select_folder_tooltip = ToolTip(self.select_folder_button, self.tr("select_folder"))
        self.folder_path_label = ttk.Label(
            source_header, textvariable=self.folder_path, anchor="w", justify="left", width=1
        )
        self.folder_path_label.grid(row=0, column=3, sticky="ew")
        self.folder_path_tooltip = ToolTip(self.folder_path_label, self.folder_path.get())
        mask_controls = ttk.Frame(source_header)
        mask_controls.grid(row=0, column=4, sticky="w", padx=(4, 0))
        self.include_subfolders_checkbox = ttk.Checkbutton(
            mask_controls,
            text=self.tr("include_subfolders"),
            variable=self.include_subfolders,
            command=self._schedule_preferences_save,
        )
        self.include_subfolders_checkbox.grid(row=0, column=0, sticky="w", padx=(0, 4))
        ttk.Label(mask_controls, text=self.tr("file_mask"), wraplength=60).grid(
            row=0, column=1, sticky="w", padx=(0, 4)
        )
        self.mask_entry = ttk.Entry(mask_controls, textvariable=self.file_mask, width=12)
        bind_clipboard_shortcuts(self.mask_entry)
        self.mask_entry.grid(row=0, column=2, sticky="w")
        self.exit_icon = exit_icon(root)
        self.exit_button = ttk.Button(source_header, image=self.exit_icon, command=self.close)
        self.exit_button.grid(row=0, column=5, padx=(4, 0))
        ToolTip(self.exit_button, self.tr("exit"))
        preview_frame = ttk.Frame(left)
        preview_frame.grid(row=2, column=0, sticky="nsew")
        preview_frame.columnconfigure(0, weight=1)
        preview_frame.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(preview_frame, background="#e8edf2", highlightthickness=0)
        self.canvas.grid(row=0, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(preview_frame, orient="vertical", command=self.canvas.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(preview_frame, orient="horizontal", command=self.canvas.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.canvas.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.canvas.bind("<Configure>", self._schedule_preview)
        self.canvas.bind("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind("<Button-4>", self._on_mousewheel)
        self.canvas.bind("<Button-5>", self._on_mousewheel)
        self.area_editor = AreaEditor(
            self.canvas,
            self._areas_changed,
            page_image=lambda: self.preview,
            type_labels={kind: self.tr(f"area_type_{kind}") for kind in AREA_KINDS},
        )
        self.rotation_control = RotationControl(
            self.canvas, hint=self.tr("rotate_hint"), changed=self._preview_rotation,
            committed=self._commit_rotation, cancelled=self._cancel_rotation,
        )
        root.bind("<Escape>", self._escape_mode)
        navigation = ttk.Frame(left, padding=(0, 8))
        navigation.grid(row=3, column=0, sticky="ew")
        navigation.columnconfigure(1, weight=1)
        zoom_controls = ttk.Frame(navigation)
        zoom_controls.grid(row=0, column=0, sticky="w")
        page_controls = ttk.Frame(navigation)
        page_controls.grid(row=0, column=1, sticky="w")
        source_actions = ttk.Frame(left)
        source_actions.grid(row=4, column=0, sticky="ew", pady=(4, 0))
        source_actions.columnconfigure(2, weight=1)
        area_controls = ttk.Frame(source_actions)
        area_controls.grid(row=0, column=0, sticky="sw")
        style.configure("CompactArea.TButton", padding=0, width=0)
        self.area_icons = {
            (plus, disabled): circle_icon(root, plus=plus, disabled=disabled)
            for plus in (True, False)
            for disabled in (True, False)
        }
        self.area_buttons = {}
        for column, kind in enumerate(AREA_KINDS):
            group = ttk.LabelFrame(area_controls, text=self.tr(f"area_type_{kind}"), padding=0)
            group.grid(row=0, column=column, sticky="w", padx=(0 if column == 0 else 2, 0))
            for action, plus in (("add", True), ("remove", False)):
                button = ttk.Button(
                    group,
                    style="CompactArea.TButton",
                    image=(self.area_icons[plus, False], "disabled", self.area_icons[plus, True]),
                    command=lambda action=action, kind=kind: self.set_area_mode(action, kind),
                )
                button.pack(side="left")
                ToolTip(button, self.tr(f"{action}_{kind}"))
                self.area_buttons[kind, action] = button

        def arrange_navigation(event):
            required = sum(frame.winfo_reqwidth() for frame in (zoom_controls, page_controls)) + 12
            if event.width < required:
                page_controls.grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
            else:
                page_controls.grid(row=0, column=1, columnspan=1, sticky="w", pady=0)

        navigation.bind("<Configure>", arrange_navigation)
        self.zoom_icons = {
            (plus, disabled): zoom_icon(root, plus=plus, disabled=disabled)
            for plus in (True, False)
            for disabled in (True, False)
        }
        self.zoom_in_button = ttk.Button(
            zoom_controls,
            image=(self.zoom_icons[True, False], "disabled", self.zoom_icons[True, True]),
            command=lambda: self.zoom(1),
        )
        self.zoom_in_button.pack(side="left")
        self.zoom_out_button = ttk.Button(
            zoom_controls,
            image=(self.zoom_icons[False, False], "disabled", self.zoom_icons[False, True]),
            command=lambda: self.zoom(-1),
        )
        self.zoom_out_button.pack(side="left", padx=(4, 6))
        ToolTip(self.zoom_in_button, self.tr("zoom_in"))
        ToolTip(self.zoom_out_button, self.tr("zoom_out"))
        ttk.Label(zoom_controls, textvariable=self.zoom_label).pack(side="left", padx=(0, 8))
        self.page_icons = {
            (right, disabled): arrow_icon(root, right=right, disabled=disabled)
            for right in (True, False)
            for disabled in (True, False)
        }
        self.rotation_icons = {disabled: rotate_icon(root, disabled=disabled)
                               for disabled in (False, True)}
        self.rotate_button = ttk.Button(
            page_controls,
            image=(self.rotation_icons[False], "disabled", self.rotation_icons[True]),
            command=self.toggle_rotation,
        )
        self.rotate_button.pack(side="left", padx=(0, 4))
        ToolTip(self.rotate_button, self.tr("rotate"))
        self.previous_button = ttk.Button(
            page_controls,
            image=(self.page_icons[False, False], "disabled", self.page_icons[False, True]),
            command=lambda: self.turn_page(-1),
        )
        self.previous_button.pack(side="left")
        self.next_button = ttk.Button(
            page_controls,
            image=(self.page_icons[True, False], "disabled", self.page_icons[True, True]),
            command=lambda: self.turn_page(1),
        )
        self.next_button.pack(side="left", padx=4)
        ToolTip(self.previous_button, self.tr("previous"))
        ToolTip(self.next_button, self.tr("next"))
        ttk.Label(page_controls, textvariable=self.page_label).pack(side="left", padx=(2, 0))
        self.ocr_language_label = ttk.Label(source_actions, text=self.tr("ocr_language"))
        self.ocr_language_label.grid(row=0, column=1, sticky="sw", padx=(8, 4), pady=(0, 4))
        self.ocr_language_box = ttk.Combobox(
            source_actions,
            textvariable=self.ocr_language,
            values=list(self.ocr_choices),
            state="readonly",
            width=12,
            height=18,
        )
        self.ocr_language_box.grid(row=0, column=2, sticky="sew", pady=(0, 2))
        bind_clipboard_shortcuts(self.ocr_language_box)
        self.ocr_language_box.bind("<<ComboboxSelected>>", self._schedule_preferences_save)
        self.save_areas_checkbox = ttk.Checkbutton(
            source_actions,
            text=self.tr("save_areas"),
            variable=self.save_areas,
            command=self._schedule_preferences_save,
        )
        self.save_areas_checkbox.grid(row=0, column=3, sticky="se", padx=(8, 0), pady=(0, 2))

        def arrange_source_actions(event):
            groups = area_controls.winfo_children()
            row = column = used_width = 0
            for group in groups:
                width = group.winfo_reqwidth()
                if column and used_width + 2 + width > event.width:
                    row += 1
                    column = used_width = 0
                gap = 2 if column else 0
                group.grid(row=row, column=column, padx=(gap, 0))
                used_width += gap + width
                column += 1
            required = (
                sum(group.winfo_reqwidth() for group in groups)
                + 2 * (len(groups) - 1)
                + sum(
                    widget.winfo_reqwidth()
                    for widget in (
                        self.ocr_language_label,
                        self.ocr_language_box,
                        self.save_areas_checkbox,
                    )
                )
                + 20
            )
            if event.width < required:
                area_controls.grid(columnspan=4)
                self.ocr_language_label.grid(row=1, column=0, padx=(0, 4))
                self.ocr_language_box.grid(row=1, column=1, columnspan=2)
                self.save_areas_checkbox.grid(row=2, column=0, columnspan=4, pady=(4, 0))
            else:
                area_controls.grid(columnspan=1)
                self.ocr_language_label.grid(row=0, column=1, padx=(8, 4))
                self.ocr_language_box.grid(row=0, column=2, columnspan=1)
                self.save_areas_checkbox.grid(row=0, column=3, columnspan=1, pady=(0, 2))

        source_actions.bind("<Configure>", arrange_source_actions)

        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        self.right_panes = ttk.Panedwindow(right, orient="vertical")
        self.right_panes.grid(row=0, column=0, sticky="nsew")
        self.right_panes.bind("<Configure>", self._schedule_initial_split)
        self.right_panes.bind("<ButtonRelease-1>", self._schedule_preferences_save, add=True)
        right = ttk.Frame(self.right_panes, padding=(0, 0, 0, 8))
        self.right_panes.add(right, weight=3)
        self.areas_panel = AreasPanel(
            self.right_panes, self.area_editor, self.tr, preferences_path=self.preferences_path,
        )
        self.right_panes.add(self.areas_panel, weight=1)
        right.columnconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        result_header = ttk.Frame(right)
        result_header.grid(row=0, column=0, sticky="ew")
        result_header.columnconfigure(0, weight=1)
        ttk.Label(result_header, text=self.tr("result"), font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        ttk.Style(right).configure("Results.TNotebook.Tab", padding=(12, 6))
        self.result_tabs = ttk.Notebook(right, style="Results.TNotebook")
        self.result_tabs.grid(row=1, column=0, sticky="nsew")
        self.results_panel = ResultsPanel(self.result_tabs, self.tr, self._persist_settings)
        self.result_tabs.add(self.results_panel, text=self.tr("main"))
        self.errors_panel = ErrorsPanel(self.result_tabs, self.tr)
        self.result_tabs.add(self.errors_panel, text=self.tr("errors"))
        self.table_panels = {}

        actions = ttk.Frame(right)
        actions.grid(row=3, column=0, sticky="ew", pady=(4, 0))
        self.recognize_button = ttk.Button(
            actions, text=self.tr("recognize"), command=self.recognize, width=15
        )
        self.recognize_button.grid(row=0, column=0)
        self.stop_button = ttk.Button(
            actions, text=self.tr("stop"), command=self.stop_recognition, width=15
        )
        self.stop_button.grid(row=0, column=1, padx=4)
        self.save_button = ttk.Menubutton(actions, text=self.tr("save"))
        self.save_button_menu = tk.Menu(self.save_button, tearoff=False)
        self._add_save_formats(self.save_button_menu)
        self.save_button.configure(menu=self.save_button_menu)
        self.save_button.grid(row=0, column=2, sticky="w", padx=(0, 4))
        delimiter_frame = ttk.Frame(actions)
        delimiter_frame.grid(row=0, column=3, sticky="w")
        ttk.Label(delimiter_frame, text=self.tr("delimiter")).pack(side="left", padx=(0, 4))
        self.delimiter_entry = ttk.Entry(delimiter_frame, textvariable=self.delimiter, width=3)
        bind_clipboard_shortcuts(self.delimiter_entry)
        self.delimiter_entry.pack(side="left")

        def arrange_result_actions(event=None):
            required = (
                sum(
                    widget.winfo_reqwidth()
                    for widget in (
                        self.recognize_button,
                        self.stop_button,
                        self.save_button,
                        delimiter_frame,
                    )
                )
                + 12
            )
            if actions.winfo_width() < required:
                self.save_button.grid(row=1, column=0, pady=(4, 0))
                delimiter_frame.grid(row=1, column=1, columnspan=3, pady=(4, 0))
            else:
                self.save_button.grid(row=0, column=2, pady=0)
                delimiter_frame.grid(row=0, column=3, columnspan=1, pady=0)

        actions.bind("<Configure>", arrange_result_actions)

        footer = ttk.Frame(root, padding=(16, 12))
        footer.grid(row=1, column=0, sticky="ew")
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status, width=1).grid(row=0, column=0, sticky="ew")
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=120)
        self.progress.grid(row=0, column=1, padx=(12, 0))
        root.bind("<Control-o>", lambda event: self.import_document())
        root.bind("<Control-s>", lambda event: self.save())
        self.file_mask.trace_add("write", self._schedule_preferences_save)
        self._update_controls()
        last_source = self.preferences.get("last_source")
        if isinstance(last_source, str) and last_source:
            self.load_document(
                Path(last_source),
                page_number=self.preferences.get("last_page", 1),
                report_errors=False,
            )

    def _schedule_initial_split(self, event=None) -> None:
        if self.split_initialized and self.areas_split_initialized:
            return
        if self.split_id is not None:
            self.root.after_cancel(self.split_id)
        # Setting the sash during construction is overwritten by ttk's first
        # geometry pass. Wait until the mapped paned window has its actual size.
        self.split_id = self.root.after_idle(self._initialize_split)

    def _initialize_split(self) -> None:
        self.split_id = None
        if (
            not self.split_initialized
            and self.panes.winfo_ismapped()
            and self.panes.winfo_width() > 1
        ):
            ratio = self.preferences.get("split_fraction", 0.5)
            if not isinstance(ratio, (int, float)) or not 0 <= ratio <= 1:
                ratio = 0.5
            self.panes.sashpos(0, round(self.panes.winfo_width() * ratio))
            self.split_initialized = True
        if (
            not self.areas_split_initialized
            and self.right_panes.winfo_ismapped()
            and self.right_panes.winfo_height() > 1
        ):
            ratio = self.preferences.get("areas_split_fraction", 0.65)
            if not isinstance(ratio, (int, float)) or not 0 <= ratio <= 1:
                ratio = 0.65
            self.right_panes.sashpos(0, round(self.right_panes.winfo_height() * ratio))
            self.areas_split_initialized = True

    def _update_controls(self) -> None:
        busy = self.job is not None
        if busy:
            self.rotation_control.hide()
        self.rotate_button.state(["pressed"] if self.rotation_control.active else ["!pressed"])
        can_recognize = self.source is not None and bool(self.area_editor.areas) and not busy
        self.file_menu.entryconfigure(0, state="disabled" if busy else "normal")
        self.file_menu.entryconfigure(1, state="normal" if can_recognize else "disabled")
        self.file_menu.entryconfigure(
            2, state="normal" if self.result is not None and not busy else "disabled"
        )
        self.file_menu.entryconfigure(3, state="normal" if busy else "disabled")
        self.ocr_language_box.configure(state="disabled" if busy else "readonly")
        self.mask_entry.configure(state="disabled" if busy else "normal")
        self.area_editor.enabled = not busy
        self.areas_panel.update_controls()
        removable = {area.kind for area in self.area_editor.areas if area.page == self.page_number}
        if busy or (self.area_editor.mode == "remove" and self.area_editor.kind not in removable):
            self.area_editor.set_mode(None)
        self._update_zoom_controls()
        for widget, enabled in [
            (self.import_button, not busy),
            (self.select_folder_button, not busy),
            (self.save_areas_checkbox, not busy),
            (self.include_subfolders_checkbox, not busy),
            (self.recognize_button, can_recognize),
            (self.save_button, self.result is not None and not busy),
            (self.stop_button, busy),
            (self.rotate_button, self.preview is not None and not busy),
            (self.previous_button, self.page_number > 1),
            (self.next_button, self.page_number < self.page_count),
        ]:
            widget.state(["!disabled"] if enabled else ["disabled"])
        for (kind, mode), button in self.area_buttons.items():
            enabled = (self.source is not None if mode == "add" else kind in removable) and not busy
            button.state(["!disabled"] if enabled else ["disabled"])
            selected = self.area_editor.mode == mode and self.area_editor.kind == kind
            button.state(["pressed"] if selected else ["!pressed"])
        self.results_panel.enabled = self.result is not None and not busy
        for panel in self.table_panels.values():
            panel.enabled = not busy

    def _confirm_discard_edits(self) -> bool:
        self.results_panel.finish_edit()
        for panel in self.table_panels.values():
            panel.finish_edit()
        if self.results_panel.modified or any(
            panel.modified for panel in self.table_panels.values()
        ):
            return messagebox.askyesno(self.tr("unsaved"), self.tr("discard"), parent=self.root)
        return True

    def import_document(self) -> None:
        if self.job is not None:
            return
        selected = filedialog.askopenfilename(
            parent=self.root,
            title=self.tr("import_title"),
            filetypes=[
                (self.tr("documents_images"), "*.pdf *.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"),
                (self.tr("pdf_documents"), "*.pdf"),
                (self.tr("images"), "*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp"),
            ],
        )
        if selected:
            self.load_document(Path(selected))

    def select_folder(self) -> None:
        if self.job is not None:
            return
        selected = filedialog.askdirectory(
            parent=self.root,
            title=self.tr("select_folder"),
            initialdir=str(self.recognition_folder) if self.recognition_folder else None,
            mustexist=True,
        )
        if selected:
            self.recognition_folder = Path(selected).resolve()
            self.folder_path.set(str(self.recognition_folder))
            self.folder_path_tooltip.text = self.folder_path.get()
            self._persist_settings()

    def load_document(
        self, source: Path, *, page_number: int = 1, report_errors: bool = True
    ) -> None:
        if self.job is not None or not self._confirm_discard_edits():
            return
        self.areas_panel.finish_edit()
        try:
            portable_areas = load_area_definitions(source)
            preview, count = load_preview(source)
            if type(page_number) is not int or not 1 <= page_number <= count:
                page_number = 1
            if page_number != 1:
                preview.close()
                preview, _ = load_preview(source, page_number)
        except Exception as exc:
            if report_errors:
                messagebox.showerror(self.tr("import_error"), self.tr.error(exc), parent=self.root)
            return
        self.rotation_control.hide()
        self.source = source
        files = load_settings(self.preferences_path).get("files", {})
        template = files.get(source_key(source), {}) if isinstance(files, dict) else {}
        self.results_panel.restore_widths(
            template.get("result_column_widths") if isinstance(template, dict) else None
        )
        self.area_editor.areas = portable_areas if portable_areas is not None else []
        self.area_editor.renumber()
        self.areas_panel.refresh()
        self.area_editor.set_mode(None)
        self.reset_preview_view = True
        self.page_number, self.page_count = page_number, count
        self._set_page_preview(preview)
        self.filename.set(source.name)
        self.filename_tooltip.text = source.name
        if self.recognition_folder is None:
            self.recognition_folder = source.resolve().parent
            self.folder_path.set(str(self.recognition_folder))
            self.folder_path_tooltip.text = self.folder_path.get()
        self.page_label.set(self.tr("page", number=page_number, count=count))
        self.result = None
        self.batch_sources = []
        self._show_results(None)
        self.status.set(self.tr("areas_ready"))
        self._update_controls()
        self._draw_preview()

    def turn_page(self, direction: int) -> None:
        number = self.page_number + direction
        if self.source is None or not 1 <= number <= self.page_count:
            return
        try:
            preview, _ = load_preview(self.source, number)
        except Exception as exc:
            messagebox.showerror(self.tr("preview_error"), self.tr.error(exc), parent=self.root)
            return
        self.rotation_control.hide()
        self.area_editor.start = self.area_editor.end = None
        self.reset_preview_view = True
        self.page_number = number
        self._set_page_preview(preview)
        self.page_label.set(self.tr("page", number=number, count=self.page_count))
        self._draw_preview()
        self._update_controls()

    def _set_page_preview(self, image):
        if self.rotation_base is not None:
            self.rotation_base.close()
            self.rotation_base = None
        self.rotation_base_angle = 0
        if self.preview_base is not None:
            self.preview_base.close()
        self.preview_base = image
        self._preview_rotation(0, redraw=False)

    def _preview_rotation(self, angle, *, redraw=True):
        if self.preview_base is None:
            return
        base, total_angle = self.preview_base, angle
        if angle % 360 and self.source.suffix.lower() == ".pdf":
            if self.rotation_base is None:
                original = pdf_rotation_base(self.source, self.page_number)
                if original is None:
                    self.rotation_base = self.preview_base.copy()
                else:
                    self.rotation_base, self.rotation_base_angle = original
            base = self.rotation_base
            total_angle = (self.rotation_base_angle + angle) % 360
        if self.preview is not None:
            self.preview.close()
        self.preview = rotate_page(base, total_angle)
        if redraw:
            self._draw_preview()

    def toggle_rotation(self):
        if self.preview is None or self.job is not None:
            return
        if self.rotation_control.active:
            self.rotation_control.hide()
        else:
            self.area_editor.set_mode(None)
            self.rotation_control.show(0)
        self._update_controls()

    def _cancel_rotation(self):
        self._preview_rotation(0)

    def _commit_rotation(self, angle):
        if angle % 360 == 0:
            self._draw_preview()
            return
        old_areas = self.area_editor.areas
        saved_preview = None
        settings_failed = False
        try:
            with rotated_document(self.source, self.page_number, angle) as pdf_sizes:
                # PDF preview rendering can change resolution as bounds change.
                # Transform areas in page points, which keep a constant scale.
                old_size, new_size = pdf_sizes or (self.preview_base.size, self.preview.size)
                self.area_editor.areas = rotate_areas(
                    old_areas, self.page_number, old_size, new_size, angle
                )
                saved_preview, _ = load_preview(self.source, self.page_number)
                if not self._persist_settings():
                    settings_failed = True
                    raise OSError("Cannot save rotated recognition areas")
            self._set_page_preview(saved_preview)
            saved_preview = None
        except Exception as exc:
            self.area_editor.areas = old_areas
            self._cancel_rotation()
            if not settings_failed:
                messagebox.showerror(self.tr("rotate"), self.tr.error(exc), parent=self.root)
        finally:
            if saved_preview is not None:
                saved_preview.close()
        self.rotation_control.angle = 0
        self.rotation_control.draw()
        self.areas_panel.refresh()
        self._draw_preview()

    def _escape_mode(self, event=None):
        self.rotation_control.hide()
        self.area_editor.set_mode(None)
        self._update_controls()
        return "break"

    def _schedule_preview(self, event=None) -> None:
        if self.resize_id is not None:
            self.root.after_cancel(self.resize_id)
        self.resize_id = self.root.after(80, self._draw_preview)

    def _update_zoom_controls(self) -> None:
        self.zoom_label.set(f"{self.zoom_level:.0%}")
        for button, enabled in (
            (self.zoom_in_button, self.preview is not None and self.zoom_level < MAX_ZOOM),
            (self.zoom_out_button, self.preview is not None and self.zoom_level > MIN_ZOOM),
        ):
            button.state(["!disabled"] if enabled else ["disabled"])

    def zoom(self, steps: float) -> None:
        if self.preview is None:
            self.area_editor.image_box = None
            return
        level = max(MIN_ZOOM, min(MAX_ZOOM, self.zoom_level * ZOOM_STEP ** max(-8, min(8, steps))))
        if level != self.zoom_level:
            self.zoom_level = level
            self._draw_preview()
            self._update_zoom_controls()
            self._schedule_preferences_save()

    def _on_mousewheel(self, event) -> str:
        if getattr(event, "num", None) == 4:
            steps = 1
        elif getattr(event, "num", None) == 5:
            steps = -1
        else:
            steps = event.delta if sys.platform == "darwin" else event.delta / 120
        self.zoom(steps)
        return "break"

    def _draw_preview(self) -> None:
        if self.resize_id is not None:
            self.root.after_cancel(self.resize_id)
        self.resize_id = None
        self.canvas.delete("all")
        width, height = self.canvas.winfo_width(), self.canvas.winfo_height()
        if self.preview is None:
            self.canvas.configure(scrollregion=(0, 0, width, height))
            self.canvas.create_text(
                width // 2,
                height // 2,
                text=self.tr("preview_hint"),
                justify="center",
                fill="#536477",
                font=("Segoe UI", 12),
            )
            return
        region = self.canvas.cget("scrollregion")
        old_region = [float(value) for value in str(region).split()] if region else []
        center_x = center_y = 0.5
        if not self.reset_preview_view and old_region and old_region[2] and old_region[3]:
            center_x = self.canvas.canvasx(width / 2) / old_region[2]
            center_y = self.canvas.canvasy(height / 2) / old_region[3]
        fit = min(
            max(width - 24, 1) / self.preview.width,
            max(height - 24, 1) / self.preview.height,
            1.0,
        )
        scale = fit * self.zoom_level
        size = (
            max(1, round(self.preview.width * scale)),
            max(1, round(self.preview.height * scale)),
        )
        display = self.preview.resize(size, Image.Resampling.LANCZOS)
        self.photo = ImageTk.PhotoImage(display, master=self.root)
        display.close()
        region_width, region_height = max(width, size[0] + 24), max(height, size[1] + 24)
        self.canvas.configure(scrollregion=(0, 0, region_width, region_height))
        self.canvas.create_image(
            region_width / 2, region_height / 2, image=self.photo, anchor="center"
        )
        self.canvas.xview_moveto((center_x * region_width - width / 2) / region_width)
        self.canvas.yview_moveto((center_y * region_height - height / 2) / region_height)
        self.reset_preview_view = False
        self.area_editor.page = self.page_number
        self.area_editor.image_box = (
            (region_width - size[0]) / 2,
            (region_height - size[1]) / 2,
            *size,
        )
        if not self.rotation_control.dragging:
            self.area_editor.render()

    def recognize(self) -> None:
        if self.source is None or self.job is not None or not self._confirm_discard_edits():
            return
        self.areas_panel.finish_edit()
        self.rotation_control.hide()
        if not self.area_editor.areas:
            messagebox.showwarning(
                self.tr("recognize"), self.tr("areas_required"), parent=self.root
            )
            return
        try:
            sources = matching_files(
                self.source,
                self.file_mask.get(),
                folder=self.recognition_folder,
                include_subfolders=self.include_subfolders.get(),
            )
            if not sources:
                raise ExtractionError(self.tr("no_matches"))
            if not self._persist_settings():
                return
            self.batch_sources = sources
            self._batch_started = False
            self.job = self.job_factory(
                str(self.source),
                lang=self.ocr_choices[self.ocr_language.get()],
                areas=[area.model_dump() for area in self.area_editor.areas],
                sources=[str(source) for source in sources],
                mask=self.file_mask.get(),
                save_areas=self.save_areas.get(),
                candidate_threshold=load_candidate_threshold(self.preferences_path),
            )
            self.job.start()
            self._start_batch_results()
        except Exception as exc:
            self._finish_job()
            self._show_recognition_error(exc)
            messagebox.showerror(self.tr("start_error"), self.tr.error(exc), parent=self.root)
            return
        self.status.set(self.tr("recognizing_file", name=sources[0].name))
        self.progress.start(12)
        self._update_controls()
        self.poll_id = self.root.after(100, self._poll_job)

    def _poll_job(self) -> None:
        self.poll_id = None
        if self.job is None:
            return
        try:
            # Drain progress notices so a quick batch cannot leave the status
            # bar lagging behind the worker by one timer interval per file.
            for _ in range(100):
                message = self.job.poll()
                if message is None:
                    self.poll_id = self.root.after(100, self._poll_job)
                    return
                kind, content = message
                if kind == "section_progress":
                    panel = (self.results_panel if content is None
                             else self.table_panels.get(content))
                    if panel is not None:
                        self.result_tabs.select(panel)
                    self.poll_id = self.root.after(1, self._poll_job)
                    return
                if kind == "table_result":
                    name, payload = content
                    table = BatchResult.model_validate_json(payload)
                    current = self.result.tables[name]
                    files = {row.file for row in table.rows}
                    current.rows = [
                        row for row in current.rows if row.file not in files
                    ] + table.rows
                    self.table_panels[name].show(current)
                    self.table_panels[name].enabled = False
                    self.errors_panel.show(self.result)
                    self.poll_id = self.root.after(1, self._poll_job)
                    return
                if kind == "row_result":
                    self._display_batch_row(BatchRow.model_validate_json(content))
                    # Let Tk paint each completed area before consuming more.
                    self.poll_id = self.root.after(1, self._poll_job)
                    return
                if kind != "progress":
                    break
                self.status.set(self.tr("recognizing_file", name=Path(content).name))
            else:
                self.poll_id = self.root.after(1, self._poll_job)
                return
            if kind == "error":
                raise ExtractionError(content)
            result = (
                BatchResult.model_validate_json(content)
                if kind == "batch_result"
                else DocumentResult.model_validate_json(content)
            )
            self.result = result
            self._show_results(result)
            self.status.set(
                self.tr(
                    "batch_complete",
                    count=len(result.rows),
                    errors=sum(bool(row.error) for row in result.rows),
                )
                if isinstance(result, BatchResult)
                else self.tr("complete", count=len(result.pages))
            )
        except Exception as exc:
            self.status.set(self.tr("failed_status"))
            self._show_recognition_error(exc)
            messagebox.showerror(self.tr("failed"), self.tr.error(exc), parent=self.root)
        finally:
            if self.poll_id is None:
                self._finish_job()

    def _show_recognition_error(self, error):
        self.errors_panel.add_error(self.result, self.source, self.tr.error(error))
        self.result_tabs.select(self.errors_panel)

    def _show_results(self, result):
        self.results_panel.show(result)
        self.errors_panel.show(result, clear=True)
        for panel in self.table_panels.values():
            panel.destroy()
        self.table_panels.clear()
        if isinstance(result, BatchResult):
            for name, table in result.tables.items():
                panel = ResultsPanel(self.result_tabs, self.tr)
                panel.show(table)
                panel.enabled = True
                self.result_tabs.insert(self.errors_panel, panel, text=name)
                self.table_panels[name] = panel

    def _start_batch_results(self) -> None:
        areas = [area.model_copy(deep=True) for area in self.area_editor.areas]
        name_table_areas(areas)
        ordered = sorted(main_areas(areas), key=lambda area: area.number)
        self.result = BatchResult(
            source=str(self.source),
            language=self.ocr_choices[self.ocr_language.get()],
            file_mask=self.file_mask.get(),
            areas=ordered,
            columns=[area.number for area in ordered],
            rows=[],
        )
        for table, fields in table_groups(areas):
            self.result.tables[table.name] = BatchResult(
                source=self.result.source, language=self.result.language,
                file_mask=self.result.file_mask, areas=fields,
                columns=[field.number for field in fields], rows=[],
            )
        self._batch_started = True
        self._show_results(self.result)

    def _display_batch_row(self, row: BatchRow) -> None:
        if not self._batch_started:
            self._start_batch_results()
        for index, existing in enumerate(self.result.rows):
            if existing.file == row.file:
                self.result.rows[index] = row
                break
        else:
            self.result.rows.append(row)
        self.results_panel.show(self.result)
        self.errors_panel.show(self.result)
        self.results_panel.enabled = False

    def _finish_job(self) -> None:
        if self.job is not None:
            self.job.close()
            self.job = None
        self.progress.stop()
        self._update_controls()

    def stop_recognition(self) -> None:
        if self.job is None:
            return
        if self.poll_id is not None:
            self.root.after_cancel(self.poll_id)
            self.poll_id = None
        job, self.job = self.job, None
        try:
            job.stop()
        except Exception as exc:
            self.status.set(self.tr("failed_status"))
            messagebox.showerror(self.tr("stop"), self.tr.error(exc), parent=self.root)
        else:
            self.status.set(self.tr("stopped"))
        finally:
            self.progress.stop()
            self._update_controls()

    def _add_save_formats(self, menu: tk.Menu) -> None:
        for label, suffix in (
            ("delimited_text", ".txt"),
            ("json_files", ".json"),
            ("excel_files", ".xlsx"),
        ):
            menu.add_command(label=self.tr(label), command=lambda ext=suffix: self.save(ext))

    def save(self, output_format: str | None = None) -> None:
        if self.result is None or self.source is None or self.job is not None:
            return
        self.results_panel.finish_edit()
        for table_panel in self.table_panels.values():
            table_panel.finish_edit()
        extension = output_format or ".txt"
        formats = {".txt": "text_files", ".json": "json_files", ".xlsx": "excel_files"}
        types = [(self.tr(formats[extension]), "*" + extension)]
        if output_format is None:
            types.extend(
                (self.tr(label), "*" + ext) for ext, label in formats.items() if ext != extension
            )
        selected_type = tk.StringVar(value=types[0][0])
        selected = filedialog.asksaveasfilename(
            parent=self.root,
            title=self.tr("save_title"),
            filetypes=types,
            defaultextension=extension,
            initialfile=self.source.stem + extension,
            typevariable=selected_type,
        )
        if not selected:
            return
        destination = Path(selected)
        if not destination.suffix:
            suffix = next(
                (ext for ext, label in formats.items() if self.tr(label) == selected_type.get()),
                extension,
            )
            destination = destination.with_suffix(suffix)
        try:
            if output_format is not None and destination.suffix.lower() != output_format:
                raise ExtractionError(self.tr("format_extension_error", extension=output_format))
            if destination.suffix.lower() not in formats:
                raise ExtractionError(self.tr("extension_error"))
            delimiter = self.delimiter.get()
            if destination.suffix.lower() == ".txt" and (
                len(delimiter) != 1 or delimiter in '\r\n"\0'
            ):
                raise ExtractionError(self.tr("delimiter_error"))
            outputs = export_contents(self.result, destination, self.tr, delimiter=delimiter)
            for path in outputs:
                for source in [self.source, *self.batch_sources]:
                    validate_output_path(path, source)
            for path, content in outputs.items():
                write_output(path, content, source=self.source)
        except Exception as exc:
            messagebox.showerror(self.tr("save_error"), self.tr.error(exc), parent=self.root)
            return
        self.results_panel.modified = False
        for table_panel in self.table_panels.values():
            table_panel.modified = False
        self.status.set(self.tr("saved", name=destination.name))

    def show_settings(self) -> None:
        if self.settings_form is not None and self.settings_form.window.winfo_exists():
            self.settings_form.window.lift()
            return
        self.settings_form = SettingsForm(
            self.root, self.tr, self.apply_language,
            threshold=load_candidate_threshold(self.preferences_path),
            geometry=load_settings(self.preferences_path).get("settings_geometry"),
            on_geometry=self._save_settings_geometry,
        )

    def _save_settings_geometry(self, geometry):
        update_settings({"settings_geometry": geometry}, self.preferences_path)

    def apply_language(self, language: str) -> None:
        if language != self.tr.language and not self._confirm_discard_edits():
            return
        try:
            update_settings({
                "candidate_threshold": candidate_threshold(self.settings_form.threshold.get()),
                "settings_geometry": self.settings_form.window.geometry(),
            }, self.preferences_path)
        except (OSError, ValueError) as exc:
            messagebox.showerror(self.tr("settings_error"), self.tr.error(exc),
                                 parent=self.settings_form.window)
            return
        if language == self.tr.language:
            self.settings_form.window.destroy()
            self.settings_form = None
            return
        if not self._persist_settings():
            return
        try:
            save_language(language, self.preferences_path)
        except (OSError, ValueError) as exc:
            messagebox.showerror(
                self.tr("settings_error"), self.tr.error(exc), parent=self.settings_form.window
            )
            return
        messagebox.showwarning(
            self.tr("restart_title"), self.tr("restart_message"), parent=self.settings_form.window
        )
        self.restart_requested = True
        self._shutdown()

    def show_about(self) -> None:
        if self.about_form is not None and self.about_form.window.winfo_exists():
            self.about_form.window.lift()
            return
        self.about_form = AboutForm(self.root, self.tr)

    def show_manual(self) -> None:
        manual = Path(__file__).resolve().parent / "manual" / "index.html"
        try:
            if not manual.is_file():
                raise FileNotFoundError(str(manual))
            if not webbrowser.open(manual.as_uri()):
                raise OSError(str(manual))
        except (OSError, webbrowser.Error):
            messagebox.showerror(
                self.tr("app_manual"), self.tr("manual_error", path=manual), parent=self.root
            )

    def close(self) -> None:
        if not self._confirm_discard_edits():
            return
        self.areas_panel.finish_edit()
        if not self._persist_settings():
            return
        self._shutdown()

    def _remember_geometry(self, event) -> None:
        if event.widget == self.root and self.root.state() == "normal":
            if self.root.winfo_width() >= 820 and self.root.winfo_height() >= 560:
                self.normal_geometry = self.root.geometry()

    def _persist_settings(self) -> bool:
        changes = {
            "window": {
                "geometry": self.normal_geometry,
                "state": "zoomed" if self.root.state() == "zoomed" else "normal",
            },
            "ocr_language": self.ocr_choices.get(self.ocr_language.get(), "en"),
            "file_mask": self.file_mask.get(),
            "recognition_folder": (
                str(self.recognition_folder) if self.recognition_folder is not None else None
            ),
            "include_subfolders": self.include_subfolders.get(),
            "save_areas": self.save_areas.get(),
            "zoom_level": self.zoom_level,
        }
        if self.split_initialized and self.panes.winfo_width() > 1:
            changes["split_fraction"] = self.panes.sashpos(0) / self.panes.winfo_width()
        if self.settings_form is not None and self.settings_form.window.winfo_exists():
            changes["settings_geometry"] = self.settings_form.window.geometry()
        if self.areas_split_initialized and self.right_panes.winfo_height() > 1:
            changes["areas_split_fraction"] = (
                self.right_panes.sashpos(0) / self.right_panes.winfo_height()
            )
        if self.source is not None:
            changes["last_source"] = str(self.source.resolve())
            changes["last_page"] = self.page_number
            files = load_settings(self.preferences_path).get("files", {})
            if not isinstance(files, dict):
                files = {}
            key = source_key(self.source)
            template = files.get(key, {})
            if not isinstance(template, dict):
                template = {}
            template.update({
                "result_column_widths": dict(self.results_panel.column_widths),
            })
            files[key] = template
            changes["files"] = files
        try:
            update_settings(changes, self.preferences_path)
            if self.source is not None:
                save_area_definitions(self.source, self.area_editor.areas)
        except (OSError, ValueError) as exc:
            messagebox.showerror(self.tr("settings_error"), self.tr.error(exc), parent=self.root)
            return False
        return True

    def _schedule_preferences_save(self, *args) -> None:
        if self.preferences_id is not None:
            self.root.after_cancel(self.preferences_id)
        self.preferences_id = self.root.after(350, self._save_preferences_idle)

    def _save_preferences_idle(self) -> None:
        self.preferences_id = None
        self._persist_settings()

    def _areas_changed(self) -> None:
        self.area_editor.renumber()
        self.areas_panel.refresh()
        self._persist_settings()
        self._update_controls()

    def set_area_mode(self, mode, kind="text") -> None:
        if self.source is None or self.job is not None:
            return
        self.rotation_control.hide()
        active = self.area_editor.mode == mode and self.area_editor.kind == kind
        self.area_editor.set_mode(None if active else mode, kind)
        self._update_controls()

    def _shutdown(self) -> None:
        for callback in (self.poll_id, self.resize_id, self.split_id, self.preferences_id):
            if callback is not None:
                self.root.after_cancel(callback)
        self._finish_job()
        if self.recognition_session is not None:
            self.recognition_session.close()
        if self.preview is not None:
            self.preview.close()
        if self.preview_base is not None:
            self.preview_base.close()
        if self.rotation_base is not None:
            self.rotation_base.close()
        self.root.quit()
        self.root.destroy()


def main() -> int:
    multiprocessing.freeze_support()
    # Recreate the entire desktop session after settings change. Keeping the
    # launcher process works for source, GUI entry points, and frozen MSIX builds.
    while True:
        root = tk.Tk()
        form = MainForm(root)
        root.mainloop()
        if not form.restart_requested:
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

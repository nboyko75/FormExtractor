"""Editable list of recognition areas, sharing the preview's template order."""

from tkinter import messagebox, ttk

from .recognition_types import AREA_KINDS, AREA_SOURCE_TYPES, validate_area_format
from .regex_help import show_regex_help
from .widgets import ToolTip, bind_clipboard_shortcuts


class AreasPanel(ttk.Frame):
    def __init__(self, master, area_editor, tr, *, preferences_path=None):
        super().__init__(master, padding=(0, 8, 0, 0))
        self.area_editor = area_editor
        self.tr = tr
        self.cell_editor = None
        self.edit_target = None
        self.rows = {}
        self.columnconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        ttk.Label(self, text=tr("areas"), font=("Segoe UI", 12, "bold")).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )
        self.tree = ttk.Treeview(
            self, columns=("number", "name", "kind", "format", "source_type"),
            show="headings", selectmode="extended", height=6
        )
        for column, title, width in (
            ("number", "area_serial_number", 110),
            ("name", "area_name", 180),
            ("kind", "area_type", 100),
            ("format", "area_format", 230),
            ("source_type", "area_source_type", 170),
        ):
            self.tree.heading(column, text=tr(title))
            # Allow separator drags to expand the horizontal scroll range.
            self.tree.column(column, width=width, minwidth=60, stretch=False)
        self.tree.column("number", anchor="center")
        self.tree.grid(row=1, column=0, sticky="nsew")
        vertical = ttk.Scrollbar(self, orient="vertical", command=self.tree.yview)
        vertical.grid(row=1, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(self, orient="horizontal", command=self.tree.xview)
        horizontal.grid(row=2, column=0, sticky="ew")
        self.tree.configure(
            yscrollcommand=lambda *args: self._scroll(vertical, *args),
            xscrollcommand=lambda *args: self._scroll(horizontal, *args),
        )
        buttons = ttk.Frame(self)
        buttons.grid(row=1, column=2, sticky="n", padx=(6, 0))
        self.up_button = ttk.Button(buttons, text="↑", width=3, command=lambda: self.move(-1))
        self.up_button.pack(pady=(0, 4))
        self.down_button = ttk.Button(buttons, text="↓", width=3, command=lambda: self.move(1))
        self.down_button.pack()
        self.delete_button = ttk.Button(buttons, text="−", width=3, command=self.delete)
        self.delete_button.pack(pady=(4, 0))
        self.info_button = ttk.Button(
            buttons, text="ⓘ", width=3,
            command=lambda: show_regex_help(self, self.tr, preferences_path=preferences_path),
        )
        self.info_button.pack(pady=(4, 0))
        ToolTip(self.info_button, tr("area_format"))
        ToolTip(self.up_button, tr("area_move_up"))
        ToolTip(self.down_button, tr("area_move_down"))
        ToolTip(self.delete_button, tr("remove_area"))
        self.tree.bind("<<TreeviewSelect>>", self._selection_changed)
        self.tree.bind("<Double-1>", self._edit_clicked_cell)
        self.tree.bind("<Return>", self._edit_selected_name)
        self.tree.bind("<F2>", self._edit_selected_name)
        self.tree.bind("<Delete>", lambda event: self.delete())
        self.tree.bind("<Configure>", lambda event: self.finish_edit())
        self.refresh()

    def _scroll(self, scrollbar, *args):
        self.finish_edit()
        scrollbar.set(*args)

    def selected_area(self):
        selection = self.tree.selection()
        focused = self.tree.focus()
        row = focused if focused in selection else selection[0] if selection else None
        return self.rows.get(row)

    def selected_areas(self):
        selected = set(self.tree.selection())
        return [area for row, area in self.rows.items() if row in selected]

    def refresh(self):
        self.finish_edit(commit=False)
        selected = self.tree.selection()
        focused = self.tree.focus()
        children = self.tree.get_children()
        if children:
            self.tree.delete(*children)
        self.rows = {str(id(area)): area for area in self.area_editor.areas}
        for row, area in self.rows.items():
            self.tree.insert(
                "",
                "end",
                iid=row,
                values=(
                    area.number,
                    area.name or self.tr("area_number", number=area.number),
                    self.tr(f"area_type_{area.kind}"),
                    area.recognition_format,
                    self.tr(f"area_source_type_{area.source_type}"),
                ),
            )
        selected = [row for row in selected if row in self.rows]
        if selected:
            self.tree.selection_set(selected)
            self.tree.focus(focused if focused in selected else selected[0])
        self.update_controls()

    def update_controls(self):
        if not self.area_editor.enabled:
            self.finish_edit(commit=False)
        selected = {id(area) for area in self.selected_areas()}
        flags = [id(area) in selected for area in self.area_editor.areas]
        for button, possible in (
            (self.up_button, any(flags[i] and not flags[i - 1] for i in range(1, len(flags)))),
            (self.down_button, any(flags[i] and not flags[i + 1]
                                   for i in range(len(flags) - 1))),
            (self.delete_button, any(flags)),
        ):
            button.state(["!disabled"] if possible and self.area_editor.enabled else ["disabled"])

    def _selection_changed(self, event=None):
        if self.edit_target and self.edit_target[0] is not self.selected_area():
            self.finish_edit()
        self.update_controls()

    def move(self, direction):
        self.finish_edit()
        area = self.selected_area()
        if area is not None:
            self.area_editor.move_many(self.selected_areas(), direction)
            self.tree.see(str(id(area)))

    def delete(self):
        self.finish_edit(commit=False)
        selected = set(self.tree.selection())
        if not selected or not self.area_editor.enabled:
            return
        rows = list(self.tree.get_children())
        first_selected = next(i for i, row in enumerate(rows) if row in selected)
        remaining = [row for row in rows if row not in selected]
        next_row = remaining[max(0, first_selected - 1)] if remaining else None
        self.area_editor.remove_many(self.selected_areas())
        if next_row is not None:
            self.tree.selection_set(next_row)
            self.tree.focus(next_row)
            self.tree.see(next_row)
        self.update_controls()

    def _edit_clicked_cell(self, event):
        row = self.tree.identify_row(event.y)
        column = {"#2": "name", "#3": "kind", "#4": "format", "#5": "source_type"}.get(
            self.tree.identify_column(event.x)
        )
        if row and column:
            self.begin_edit(row, column)
        return "break"

    def _edit_selected_name(self, event):
        area = self.selected_area()
        if area is not None:
            self.begin_edit(str(id(area)), "name")
        return "break"

    def begin_edit(self, row, column):
        self.finish_edit()
        if not self.area_editor.enabled or column not in ("name", "kind", "format", "source_type"):
            return
        area = self.rows.get(row)
        box = self.tree.bbox(row, column)
        if area is None or not box:
            return
        self.tree.selection_set(row)
        self.tree.focus(row)
        if column in ("kind", "source_type"):
            choices, prefix = (
                (AREA_KINDS, "area_type") if column == "kind"
                else (AREA_SOURCE_TYPES, "area_source_type")
            )
            widget = ttk.Combobox(
                self.tree,
                state="readonly",
                values=[self.tr(f"{prefix}_{choice}") for choice in choices],
            )
            widget.current(choices.index(getattr(area, column)))
            widget.bind("<<ComboboxSelected>>", lambda event: self.finish_edit())
        else:
            widget = ttk.Entry(self.tree)
            widget.insert(0, area.recognition_format if column == "format" else (
                area.name or self.tr("area_number", number=area.number)
            ))
            widget.selection_range(0, "end")
        self.cell_editor = widget
        bind_clipboard_shortcuts(widget)
        self.edit_target = area, column
        widget.place(x=box[0], y=box[1], width=box[2], height=box[3])
        widget.focus_set()
        widget.bind("<Return>", lambda event: self._end_edit())
        widget.bind("<Escape>", lambda event: self._end_edit(commit=False))
        widget.bind("<FocusOut>", self._focus_out)

    def _focus_out(self, event):
        # A readonly combobox transfers focus to its internal popdown list.
        # Keep the cell alive until the user selects a type or leaves it.
        focus = str(self.tk.call("focus"))
        if not focus.startswith(str(event.widget) + "."):
            self.finish_edit()

    def _end_edit(self, *, commit=True):
        self.finish_edit(commit=commit)
        self.tree.focus_set()
        return "break"

    def finish_edit(self, *, commit=True):
        if self.cell_editor is None:
            return
        widget = self.cell_editor
        area, column = self.edit_target
        value = widget.get() if column == "format" else widget.get().strip()
        self.cell_editor = self.edit_target = None
        widget.destroy()
        if not commit or not self.area_editor.enabled:
            return
        if column == "kind":
            value = next(kind for kind in AREA_KINDS if self.tr(f"area_type_{kind}") == value)
        elif column == "source_type":
            value = next(
                source for source in AREA_SOURCE_TYPES
                if self.tr(f"area_source_type_{source}") == value
            )
        elif column == "format":
            try:
                validate_area_format(value)
            except ValueError as exc:
                messagebox.showerror(self.tr("area_format"), str(exc), parent=self)
                return
            if value == area.recognition_format:
                return
        else:
            value = value or None
            if area.name is None and value == self.tr("area_number", number=area.number):
                value = None
        if getattr(area, column) != value:
            setattr(area, column, value)
            self.area_editor.render()
            self.area_editor.changed()

"""Scrollable recognition results with edits shared by every export format."""

import re
from pathlib import Path
from tkinter import font, ttk
from tkinter.scrolledtext import ScrolledText

from .areas import BatchResult, batch_headers
from .exports import delimited_text, export_rows
from .output import to_text
from .widgets import bind_clipboard_shortcuts


class ResultsPanel(ttk.Frame):
    def __init__(self, master, tr, on_widths_changed=None):
        super().__init__(master)
        self.tr = tr
        self.result = None
        self.enabled = False
        self.modified = False
        self.cell_editor = None
        self.edit_target = None
        self.column_widths = {}
        self.on_widths_changed = on_widths_changed
        self._resize_start = {}
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.tree = ttk.Treeview(self, show="headings", selectmode="extended")
        self.tree.grid(row=0, column=0, sticky="nsew")
        for orientation, command, row, column, sticky in (
            ("vertical", self.tree.yview, 0, 1, "ns"),
            ("horizontal", self.tree.xview, 1, 0, "ew"),
        ):
            bar = ttk.Scrollbar(
                self, orient=orientation,
                command=lambda *args, command=command: self._scroll(command, *args),
            )
            bar.grid(row=row, column=column, sticky=sticky)
            self.tree.configure(**{
                "yscrollcommand" if orientation == "vertical" else "xscrollcommand": bar.set
            })
        self.tree.bind("<Double-1>", self._edit_clicked)
        self.tree.bind("<Return>", self._edit_selected)
        self.tree.bind("<F2>", self._edit_selected)
        self.tree.bind("<Control-c>", self._copy)
        self.tree.bind("<Configure>", lambda event: self.finish_edit())
        self.tree.bind("<ButtonPress-1>", self._start_resize, add=True)
        self.tree.bind("<ButtonRelease-1>", self._finish_resize, add=True)

    def restore_widths(self, widths):
        self.column_widths = {
            key: value for key, value in (widths.items() if isinstance(widths, dict) else [])
            if isinstance(key, str) and type(value) is int and value >= 20
        }
        self._resize_start = {}

    def _start_resize(self, event):
        self._resize_start = (
            {column: self.tree.column(column, "width") for column in self.tree["columns"]}
            if self.tree.identify_region(event.x, event.y) == "separator" else {}
        )

    def _finish_resize(self, event):
        changed = False
        for column, original in self._resize_start.items():
            width = self.tree.column(column, "width")
            if width != original:
                self.column_widths[column] = width
                changed = True
        self._resize_start = {}
        if changed and self.on_widths_changed is not None:
            self.on_widths_changed()

    def _scroll(self, command, *args):
        self.finish_edit()
        command(*args)

    def rows(self):
        if self.result is None:
            return []
        if isinstance(self.result, BatchResult):
            width = len(self.result.columns) + 1
            return [batch_headers(self.result, self.tr)[:width]] + [
                [Path(row.file).name, *row.values] for row in self.result.rows
            ]
        text = to_text(self.result)
        return export_rows(self.result, text, self.tr)

    def show(self, result):
        self.finish_edit(commit=False)
        self.result = result
        self.modified = False
        if isinstance(result, BatchResult):
            headers, *values = self.rows()
        else:
            values = self.rows()
            width = max((len(row) for row in values), default=0)
            headers = [self.tr("area_name"), self.tr("text")][:width]
            headers += [str(index + 1) for index in range(len(headers), width)]
        columns = tuple(f"column_{index}" for index in range(len(headers)))
        if self.tree.cget("columns") != columns:
            self.tree.configure(columns=columns)
        style = ttk.Style(self.tree)
        cell_font = font.Font(self.tree, font=style.lookup("Treeview", "font") or "TkDefaultFont")
        heading_font = font.Font(
            self.tree, font=style.lookup("Treeview.Heading", "font") or "TkHeadingFont"
        )
        for index, column in enumerate(columns):
            width = self.column_widths.get(column)
            if width is None:
                width = max(
                    [heading_font.measure(str(headers[index]))]
                    + [cell_font.measure(line) for row in values if index < len(row)
                       for line in str(row[index] if row[index] is not None else "").split("\n")]
                ) + 20
            self.tree.column(column, width=max(20, width), minwidth=20, stretch=False)
        for column, header in zip(columns, headers, strict=True):
            self.tree.heading(column, text=header)
        existing = set(self.tree.get_children())
        for index, row in enumerate(values):
            iid = str(index)
            displayed = [value if value is not None else "" for value in row]
            if iid in existing:
                self.tree.item(iid, values=displayed)
                existing.remove(iid)
            else:
                self.tree.insert("", "end", iid=iid, values=displayed)
        if existing:
            self.tree.delete(*existing)

    def _edit_clicked(self, event):
        row = self.tree.identify_row(event.y)
        column = self.tree.identify_column(event.x)
        if row and column:
            self.begin_edit(row, int(column[1:]) - 1)
        return "break"

    def _edit_selected(self, event):
        selection = self.tree.selection()
        if selection:
            self.begin_edit(selection[0], 1)
        return "break"

    def begin_edit(self, row, column):
        self.finish_edit()
        if not self.enabled or not isinstance(self.result, BatchResult):
            return
        if not 1 <= column <= len(self.result.columns):
            return
        box = self.tree.bbox(row, f"column_{column}")
        if not box:
            return
        value = self.result.rows[int(row)].values[column - 1]
        editor = ttk.Entry(self.tree)
        editor.insert(0, value or "")
        editor.selection_range(0, "end")
        bind_clipboard_shortcuts(editor)
        self.cell_editor = editor
        self.edit_target = row, column, value
        editor.place(x=box[0], y=box[1], width=box[2], height=box[3])
        editor.focus_set()
        editor.bind("<Return>", lambda event: self._end_edit())
        editor.bind("<Escape>", lambda event: self._end_edit(commit=False))
        editor.bind("<FocusOut>", lambda event: self.finish_edit())

    def _end_edit(self, *, commit=True):
        self.finish_edit(commit=commit)
        self.tree.focus_set()
        return "break"

    def finish_edit(self, *, commit=True):
        if self.cell_editor is None:
            return
        editor = self.cell_editor
        row, column, original = self.edit_target
        value = editor.get()
        self.cell_editor = self.edit_target = None
        editor.destroy()
        if commit and self.enabled and value != (original or ""):
            self.result.rows[int(row)].values[column - 1] = value
            self.tree.set(row, f"column_{column}", value)
            self.modified = True

    def _copy(self, event):
        self.finish_edit()
        rows = self.rows()
        if isinstance(self.result, BatchResult):
            selected = [rows[0], *(rows[int(iid) + 1] for iid in self.tree.selection())]
        else:
            selected = [rows[int(iid)] for iid in self.tree.selection()]
        if selected and self.tree.selection():
            self.clipboard_clear()
            self.clipboard_append(delimited_text(selected, "\t"))
        return "break"


class ErrorsPanel(ttk.Frame):
    """Selectable, multiline diagnostics from the main result and every table."""

    def __init__(self, master, tr):
        super().__init__(master)
        self.tr = tr
        self.messages = []
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.text = ScrolledText(self, wrap="word", state="disabled", width=40, height=8)
        self.text.grid(row=0, column=0, sticky="nsew")
        bind_clipboard_shortcuts(self.text)

    def show(self, result, *, clear=False):
        if clear:
            self.messages.clear()
        entries = {}

        def add(file, message):
            messages = entries.setdefault(file, [])
            prefix = f"{file}: "
            if file and message.startswith(prefix):
                message = message[len(prefix):]
            for part in re.split(r'; (?=(?:Table\d+\.Area\d+|Area\s*\d+)(?:\.Row\d+)?:)',
                                 message):
                if part and part not in messages:
                    messages.append(part)

        def collect(batch, label):
            if not isinstance(batch, BatchResult):
                return
            for index, row in enumerate(batch.rows, 1):
                if row.error:
                    add(row.file, row.error)
                for column, value in zip(batch.areas, row.values, strict=True):
                    if value is None or value == "":
                        name = column.name or f"Area {column.number}"
                        if label != self.tr("main") and index > 1:
                            name += f".Row{index}"
                        if not any(message.startswith(name + ':')
                                   for message in entries.get(row.file, [])):
                            add(row.file, f"{name}: Empty result")
            for name, table in batch.tables.items():
                collect(table, name)

        collect(result, self.tr("main"))
        for file, message in self.messages:
            add(file, message)
        blocks = []
        for file, messages in entries.items():
            detailed = [message if 'confidence:' in message.lower() else
                        message + '\nNearest candidate: unavailable; confidence: unavailable'
                        for message in messages]
            blocks.append('\n'.join(([file] if file else []) + detailed))
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", "\n\n".join(blocks))
        self.text.configure(state="disabled")

    def add_error(self, result, file, message):
        self.messages.append((file, message))
        self.show(result)

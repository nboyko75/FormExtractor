"""Preview interactions for drawing and deleting page-relative recognition areas."""

from .areas import RecognitionArea, name_table_areas
from .recognition_types import AREA_KINDS
from .table_rows import first_row_cells


class AreaEditor:
    def __init__(self, canvas, changed, *, type_labels=None, page_image=None) -> None:
        self.canvas = canvas
        self.changed = changed
        self.page_image = page_image
        self.areas = []
        self.page = 1
        self.mode = None
        self.kind = "text"
        self.type_labels = type_labels or {kind: kind.title() for kind in AREA_KINDS}
        self.enabled = True
        self.image_box = None
        self.start = None
        self.end = None
        canvas.bind("<ButtonPress-1>", self.press)
        canvas.bind("<B1-Motion>", self.drag)
        canvas.bind("<ButtonRelease-1>", self.release)
        canvas.bind("<Motion>", self.pointer)
        canvas.bind("<Leave>", lambda event: canvas.delete("remove_pointer"))

    def renumber(self) -> None:
        for number, area in enumerate(self.areas, start=1):
            area.number = number
        name_table_areas(self.areas)

    def move(self, area, direction: int) -> None:
        self.move_many([area], direction)

    def move_many(self, areas, direction: int) -> None:
        if not self.enabled or direction not in (-1, 1):
            return
        selected = {id(area) for area in areas}
        indices = (
            range(1, len(self.areas)) if direction == -1
            else range(len(self.areas) - 2, -1, -1)
        )
        moved = False
        for index in indices:
            neighbor = index + direction
            if id(self.areas[index]) in selected and id(self.areas[neighbor]) not in selected:
                self.areas[index], self.areas[neighbor] = self.areas[neighbor], self.areas[index]
                moved = True
        if not moved:
            return
        self.renumber()
        self.render()
        self.changed()

    def remove(self, area) -> None:
        self.remove_many([area])

    def remove_many(self, areas) -> None:
        if not self.enabled:
            return
        selected = {id(area) for area in areas}
        remaining = [area for area in self.areas if id(area) not in selected]
        if len(remaining) == len(self.areas):
            return
        self.areas[:] = remaining
        self.renumber()
        self.render()
        self.changed()

    def set_mode(self, mode, kind="text") -> None:
        if kind not in AREA_KINDS:
            raise ValueError(f"Unknown area type: {kind}")
        self.mode = mode if self.enabled else None
        self.kind = kind
        self.start = self.end = None
        self.canvas.delete("remove_pointer")
        self.canvas.configure(cursor="crosshair" if self.mode == "add" else "arrow")
        self.render()

    def position(self, event, *, clamp=False):
        if self.image_box is None:
            return None
        left, top, width, height = self.image_box
        x = (self.canvas.canvasx(event.x) - left) / width
        y = (self.canvas.canvasy(event.y) - top) / height
        if not clamp and not (0 <= x <= 1 and 0 <= y <= 1):
            return None
        return max(0.0, min(1.0, x)), max(0.0, min(1.0, y))

    def pointer(self, event) -> None:
        self.canvas.delete("remove_pointer")
        if self.mode == "remove" and self.enabled:
            # Keep the native pointer and attach a minus badge to it. This also
            # works on platforms without a native "pointer-minus" cursor.
            x, y = self.canvas.canvasx(event.x) + 12, self.canvas.canvasy(event.y) + 16
            self.canvas.create_rectangle(
                x - 6,
                y - 6,
                x + 6,
                y + 6,
                fill="white",
                outline="#d00000",
                tags="remove_pointer",
            )
            self.canvas.create_text(
                x,
                y,
                text="−",
                fill="#d00000",
                font=("Segoe UI", 10, "bold"),
                tags="remove_pointer",
            )

    def press(self, event) -> None:
        point = self.position(event)
        if self.mode == "add" and self.enabled and point is not None:
            self.start = self.end = point
            self.render()
        elif self.mode == "remove" and self.enabled and point is not None:
            x, y = point
            for area in reversed(self.areas):
                if (
                    area.page == self.page
                    and area.kind == self.kind
                    and area.x1 <= x <= area.x2
                    and area.y1 <= y <= area.y2
                ):
                    self.remove(area)
                    break
        elif self.mode is None:
            self.canvas.scan_mark(event.x, event.y)

    def drag(self, event) -> None:
        if self.start is not None:
            self.end = self.position(event, clamp=True)
            self.render()
        elif self.mode is None:
            self.canvas.scan_dragto(event.x, event.y, gain=1)
        self.pointer(event)

    def release(self, event) -> None:
        if self.start is None:
            return
        self.end = self.position(event, clamp=True)
        x1, x2 = sorted((self.start[0], self.end[0]))
        y1, y2 = sorted((self.start[1], self.end[1]))
        self.start = self.end = None
        if (x2 - x1) * self.image_box[2] >= 3 and (y2 - y1) * self.image_box[3] >= 3:
            self.areas.append(
                RecognitionArea(
                    number=max((area.number for area in self.areas), default=0) + 1,
                    page=self.page,
                    kind=self.kind,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
            if self.kind == "table" and self.page_image is not None:
                image = self.page_image()
                if image is not None:
                    table = self.areas[-1]
                    for bounds in first_row_cells(image, table):
                        self.areas.append(RecognitionArea(
                            number=self.areas[-1].number + 1,
                            page=self.page, kind="text", **bounds,
                        ))
            self.renumber()
            self.changed()
        self.render()

    def rectangle(self, number, x1, y1, x2, y2, *, kind="text", draft=False) -> None:
        left, top, width, height = self.image_box
        box = left + x1 * width, top + y1 * height, left + x2 * width, top + y2 * height
        color = {
            "text": "#d00000", "text_with_digits": "#d00000", "number": "#1556b8",
            "integer": "#1556b8",
            "date": "#16713b", "table": "#8a32a8",
        }[kind]
        self.canvas.create_rectangle(
            *box,
            outline=color,
            width=2,
            dash=(4, 2) if draft else (),
            tags="areas",
        )
        self.canvas.create_text(
            box[0],
            box[1] - 3,
            text=f"{number}: {self.type_labels[kind]}",
            fill=color,
            anchor="sw",
            font=("Segoe UI", 10, "bold"),
            tags="areas",
        )

    def render(self) -> None:
        self.canvas.delete("areas")
        if self.image_box is None:
            return
        for area in self.areas:
            if area.page == self.page:
                self.rectangle(
                    area.name if area.name and area.name.startswith("Table") else area.number,
                    area.x1, area.y1, area.x2, area.y2, kind=area.kind,
                )
        if self.start is not None and self.end is not None:
            x1, x2 = sorted((self.start[0], self.end[0]))
            y1, y2 = sorted((self.start[1], self.end[1]))
            self.rectangle(
                max((area.number for area in self.areas), default=0) + 1,
                x1,
                y1,
                x2,
                y2,
                kind=self.kind,
                draft=True,
            )

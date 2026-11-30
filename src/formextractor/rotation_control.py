"""A viewport-pinned pair of draggable rotation arrows."""

import math
import tkinter as tk


class RotationControl(tk.Canvas):
    def __init__(self, parent, *, hint, changed, committed, cancelled):
        super().__init__(
            parent,
            width=150,
            height=210,
            background="#f8fafc",
            highlightthickness=1,
            highlightbackground="#a7b5c4",
        )
        self.changed = changed
        self.committed = committed
        self.cancelled = cancelled
        self.hint = hint
        self.active = False
        self.dragging = False
        self.angle = 0.0
        self.bind("<ButtonPress-1>", self.press)
        self.bind("<B1-Motion>", self.drag)
        self.bind("<ButtonRelease-1>", self.release)

    def show(self, angle):
        self.active = True
        self.angle = angle
        self.place(relx=1, rely=0.5, anchor="e", x=-10)
        self.tk.call("raise", self._w)
        self.draw()

    def hide(self):
        self.cancel_drag()
        self.active = False
        self.place_forget()

    def draw(self):
        self.delete("all")
        self.create_text(
            75, 20, text=f"{self.angle % 360:.1f}°", fill="#263648", font=("Segoe UI", 12, "bold")
        )
        for start, end in ((-75, 70), (250, 105)):
            points = []
            for step in range(31):
                angle = math.radians(start + (end - start) * step / 30)
                points.extend((75 + 48 * math.cos(angle), 85 + 48 * math.sin(angle)))
            self.create_line(
                *points,
                fill="#1556b8",
                width=5,
                smooth=True,
                arrow="last",
                arrowshape=(13, 16, 7),
                tags="handle",
            )
        self.create_text(
            75,
            173,
            width=138,
            text=self.hint,
            justify="center",
            fill="#334155",
            font=("Segoe UI", 9),
        )
        self.tag_bind("handle", "<Enter>", lambda event: self.configure(cursor="hand2"))
        self.tag_bind("handle", "<Leave>", lambda event: self.configure(cursor="arrow"))

    def pointer_angle(self, event):
        return math.degrees(math.atan2(event.y - 85, event.x - 75))

    def press(self, event):
        if not self.active or not any(
            "handle" in self.gettags(item)
            for item in self.find_overlapping(event.x - 7, event.y - 7, event.x + 7, event.y + 7)
        ):
            return
        self.focus_set()
        self.dragging = True
        self.start_angle = self.angle
        self.last_pointer = self.pointer_angle(event)
        self.grab_set()

    def drag(self, event):
        if not self.dragging:
            return
        if math.hypot(event.x - 75, event.y - 85) < 12:
            return
        pointer = self.pointer_angle(event)
        delta = (pointer - self.last_pointer + 180) % 360 - 180
        self.last_pointer = pointer
        self.angle = round((self.angle + delta) % 360, 1)
        self.changed(self.angle)
        self.draw()

    def release(self, event):
        if not self.dragging:
            return
        self.drag(event)
        self.dragging = False
        self.grab_release()
        self.committed(self.angle)

    def cancel_drag(self):
        if self.dragging:
            self.dragging = False
            self.grab_release()
            self.angle = self.start_angle
            self.cancelled()
            self.draw()

from types import SimpleNamespace

import pytest

from formextractor.widgets import bind_clipboard_shortcuts, clipboard_shortcut

tk = pytest.importorskip("tkinter")
from tkinter import ttk  # noqa: E402


@pytest.mark.parametrize("keysym", ["c", "Cyrillic_es", "Greek_psi", "NoSymbol"])
@pytest.mark.parametrize("code,action", [(67, "Copy"), (88, "Cut"), (86, "Paste")])
def test_clipboard_dispatch_uses_virtual_key_not_layout(keysym, code, action):
    events = []
    widget = SimpleNamespace(
        tk=SimpleNamespace(call=lambda *args: "win32"), event_generate=events.append,
    )
    assert clipboard_shortcut(SimpleNamespace(
        widget=widget, state=4, keycode=code, keysym=keysym,
    )) == "break"
    assert events == [f"<<{action}>>"]


@pytest.mark.parametrize("system,state,code", [
    ("win32", 0, 67), ("win32", 12, 67), ("win32", 0x20004, 86),
    ("win32", 4, 65), ("x11", 4, 67), ("aqua", 4, 67),
])
def test_unrelated_keys_altgr_and_other_platforms_keep_native_handling(system, state, code):
    events = []
    widget = SimpleNamespace(
        tk=SimpleNamespace(call=lambda *args: system), event_generate=events.append,
    )
    assert clipboard_shortcut(SimpleNamespace(widget=widget, state=state, keycode=code)) is None
    assert events == []


@pytest.fixture(scope="module")
def desktop():
    root = tk.Tk()
    if root.tk.call("tk", "windowingsystem") != "win32":
        root.destroy()
        pytest.skip("Windows virtual key codes")
    root.withdraw()
    try:
        previous = root.clipboard_get()
    except tk.TclError:
        previous = None
    yield root
    root.clipboard_clear()
    if previous is not None:
        root.clipboard_append(previous)
    root.destroy()


@pytest.mark.parametrize("widget_type,locked_state", [
    (tk.Text, "disabled"), (ttk.Entry, "disabled"), (ttk.Combobox, "disabled"),
    (ttk.Entry, "readonly"), (ttk.Combobox, "readonly"),
])
def test_native_clipboard_actions_edit_once_and_respect_locked_state(
    desktop, widget_type, locked_state
):
    widget = widget_type(desktop)
    widget.pack()
    bind_clipboard_shortcuts(widget)
    text = isinstance(widget, tk.Text)

    def content():
        return widget.get("1.0", "end-1c") if text else widget.get()

    def select():
        if text:
            widget.tag_add("sel", "1.0", "end-1c")
        else:
            widget.selection_range(0, "end")

    def shortcut(code):
        clipboard_shortcut(SimpleNamespace(widget=widget, state=4, keycode=code))

    widget.insert("1.0" if text else 0, "example")
    select()
    shortcut(67)
    assert desktop.clipboard_get() == "example"
    shortcut(88)
    assert content() == ""
    shortcut(86)
    assert content() == "example"
    widget.configure(state=locked_state)
    select()
    shortcut(88)
    shortcut(86)
    assert content() == "example"


def test_physical_key_binding_does_not_paste_twice(desktop):
    widget = ttk.Entry(desktop)
    widget.pack()
    bind_clipboard_shortcuts(widget)
    desktop.deiconify()
    desktop.update()
    widget.focus_force()
    desktop.update()
    desktop.clipboard_clear()
    desktop.clipboard_append("once")
    # Supply the virtual key explicitly: synthesizing the Latin keysym alone
    # produces keycode 0 when that symbol is absent from the active layout.
    widget.event_generate("<KeyPress>", keycode=86, state=4)
    desktop.update()
    assert widget.get() == "once"

"""Localized short regex reference for area formats."""

import re
from tkinter import Toplevel, messagebox, ttk

from .settings import load_settings, update_settings

LABELS = {
    "en": ("Decimal", "Integer", "Format reference", "Pattern", "Meaning",
           "Any text (application wildcard)", "Digit", "Non-digit", "One or more",
           "Optional group", "Exactly 4 digits"),
    "de": ("Dezimalzahl", "Ganzzahl", "Formatreferenz", "Muster", "Bedeutung",
           "Beliebiger Text (Platzhalter der Anwendung)", "Ziffer", "Keine Ziffer",
           "Einmal oder öfter", "Optionale Gruppe", "Genau 4 Ziffern"),
    "fr": ("Décimal", "Entier", "Référence des formats", "Motif", "Signification",
           "Tout texte (joker de l’application)", "Chiffre", "Caractère non numérique",
           "Une fois ou plus", "Groupe facultatif", "Exactement 4 chiffres"),
    "es": ("Decimal", "Entero", "Referencia de formatos", "Patrón", "Significado",
           "Cualquier texto (comodín de la aplicación)", "Dígito", "Carácter no numérico",
           "Una o más veces", "Grupo opcional", "Exactamente 4 dígitos"),
    "pt": ("Decimal", "Inteiro", "Referência de formatos", "Padrão", "Significado",
           "Qualquer texto (curinga da aplicação)", "Dígito", "Carácter não numérico",
           "Uma ou mais vezes", "Grupo opcional", "Exatamente 4 dígitos"),
    "it": ("Decimale", "Intero", "Guida ai formati", "Espressione", "Significato",
           "Qualsiasi testo (jolly dell’applicazione)", "Cifra", "Carattere non numerico",
           "Una o più volte", "Gruppo facoltativo", "Esattamente 4 cifre"),
    "uk": ("Десяткове", "Ціле", "Довідка форматів", "Вираз", "Значення",
           "Будь-який текст (шаблон програми)", "Цифра", "Не цифра",
           "Один або більше разів", "Необов’язкова група", "Рівно 4 цифри"),
    "ru": ("Десятичное", "Целое", "Справка форматов", "Выражение", "Значение",
           "Любой текст (шаблон программы)", "Цифра", "Не цифра",
           "Один или более раз", "Необязательная группа", "Ровно 4 цифры"),
}


def show_regex_help(parent, tr, *, preferences_path=None):
    labels = LABELS[tr.language]
    window = Toplevel(parent)
    window.withdraw()
    window.title(labels[2])
    window.transient(parent.winfo_toplevel())
    table = ttk.Treeview(window, columns=("pattern", "meaning"), show="headings", height=6)
    table.heading("pattern", text=labels[3])
    table.heading("meaning", text=labels[4])
    table.column("pattern", width=150)
    table.column("meaning", width=420)
    for pattern, meaning in zip(
        ("*", "[0-9]", "[^0-9]", "+", "(...)?", "[0-9]{4}"), labels[5:], strict=True,
    ):
        table.insert("", "end", values=(pattern, meaning))
    table.pack(fill="both", expand=True, padx=12, pady=12)
    def close():
        try:
            update_settings({"regex_help_geometry": window.geometry()}, preferences_path)
        except OSError as exc:
            messagebox.showerror(labels[2], str(exc), parent=window)
            return
        window.destroy()

    ttk.Button(window, text=tr("close"), command=close).pack(pady=(0, 12))
    window.bind("<Escape>", lambda event: close())
    window.protocol("WM_DELETE_WINDOW", close)
    window.update_idletasks()
    geometry = load_settings(preferences_path).get("regex_help_geometry")
    if not isinstance(geometry, str) or not re.fullmatch(
        r"[1-9]\d*x[1-9]\d*[+-]\d+[+-]\d+", geometry,
    ):
        width, height = window.winfo_reqwidth(), window.winfo_reqheight()
        x = max(0, (window.winfo_screenwidth() - width) // 2)
        y = max(0, (window.winfo_screenheight() - height) // 2)
        geometry = f"{width}x{height}+{x}+{y}"
    window.geometry(geometry)
    window.deiconify()
    window.wait_visibility()
    window.grab_set()
    window.focus_set()
    parent.wait_window(window)

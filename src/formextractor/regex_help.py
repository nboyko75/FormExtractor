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

SYMBOLS = (".", r"\d / \D", r"\w / \W", r"\s / \S", "*", "?", "{n,m}",
           "^ / $", "[abc] / [^abc]", "(...) / a|b", r"\.")
SYMBOL_MEANINGS = {
    "en": ("Any character except newline", "Digit / non-digit", "Word / non-word character",
           "Whitespace / non-whitespace", "Zero or more repetitions", "Zero or one repetition",
           "Between n and m repetitions", "Start / end of text", "Listed / unlisted character",
           "Group / alternative", "Escaped symbol (literal dot)"),
    "de": ("Beliebiges Zeichen außer Zeilenumbruch", "Ziffer / keine Ziffer",
           "Wortzeichen / kein Wortzeichen", "Leerraum / kein Leerraum",
           "Null oder mehr Wiederholungen", "Null oder eine Wiederholung",
           "Zwischen n und m Wiederholungen", "Textanfang / Textende",
           "Aufgeführtes / nicht aufgeführtes Zeichen", "Gruppe / Alternative",
           "Maskiertes Zeichen (wörtlicher Punkt)"),
    "fr": ("Tout caractère sauf un saut de ligne", "Chiffre / non-chiffre",
           "Caractère de mot / autre", "Espace blanc / autre", "Zéro répétition ou plus",
           "Zéro ou une répétition", "Entre n et m répétitions", "Début / fin du texte",
           "Caractère indiqué / exclu", "Groupe / alternative", "Symbole échappé (point littéral)"),
    "es": ("Cualquier carácter salvo salto de línea", "Dígito / no dígito",
           "Carácter de palabra / otro", "Espacio en blanco / otro", "Cero o más repeticiones",
           "Cero o una repetición", "Entre n y m repeticiones", "Inicio / fin del texto",
           "Carácter incluido / excluido", "Grupo / alternativa",
           "Símbolo escapado (punto literal)"),
    "pt": ("Qualquer carácter exceto quebra de linha", "Dígito / não dígito",
           "Carácter de palavra / outro", "Espaço em branco / outro", "Zero ou mais repetições",
           "Zero ou uma repetição", "Entre n e m repetições", "Início / fim do texto",
           "Carácter incluído / excluído", "Grupo / alternativa",
           "Símbolo escapado (ponto literal)"),
    "it": ("Qualsiasi carattere tranne a capo", "Cifra / non cifra",
           "Carattere di parola / altro", "Spazio bianco / altro", "Zero o più ripetizioni",
           "Zero o una ripetizione", "Tra n e m ripetizioni", "Inizio / fine del testo",
           "Carattere incluso / escluso", "Gruppo / alternativa",
           "Simbolo di escape (punto letterale)"),
    "uk": ("Будь-який символ, крім нового рядка", "Цифра / не цифра",
           "Символ слова / інший символ", "Пробільний / непробільний символ",
           "Нуль або більше повторень", "Нуль або одне повторення", "Від n до m повторень",
           "Початок / кінець тексту", "Символ із набору / поза набором",
           "Група / альтернатива", "Екранований символ (буквальна крапка)"),
    "ru": ("Любой символ, кроме новой строки", "Цифра / не цифра",
           "Символ слова / другой символ", "Пробельный / непробельный символ",
           "Ноль или больше повторений", "Ноль или одно повторение", "От n до m повторений",
           "Начало / конец текста", "Символ из набора / вне набора",
           "Группа / альтернатива", "Экранированный символ (буквальная точка)"),
}


def show_regex_help(parent, tr, *, preferences_path=None):
    labels = LABELS[tr.language]
    window = Toplevel(parent)
    window.withdraw()
    window.title(labels[2])
    window.transient(parent.winfo_toplevel())
    table = ttk.Treeview(window, columns=("pattern", "meaning"), show="headings", height=17)
    table.heading("pattern", text=labels[3])
    table.heading("meaning", text=labels[4])
    table.column("pattern", width=150)
    table.column("meaning", width=420)
    for pattern, meaning in zip(
        ("*", "[0-9]", "[^0-9]", "+", "(...)?", "[0-9]{4}"), labels[5:], strict=True,
    ):
        table.insert("", "end", values=(pattern, meaning))
    for pattern, meaning in zip(SYMBOLS, SYMBOL_MEANINGS[tr.language], strict=True):
        table.insert("", "end", values=(pattern, meaning))
    scrollbar = ttk.Scrollbar(window, orient="vertical", command=table.yview)
    scrollbar.pack(side="right", fill="y")
    table.configure(yscrollcommand=scrollbar.set)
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

"""Per-user desktop and recognition preferences."""

import json
import os
import tempfile
from pathlib import Path

LANGUAGES = {
    "en": "English",
    "de": "Deutsch",
    "fr": "Français",
    "es": "Español",
    "pt": "Português",
    "it": "Italiano",
    "uk": "Українська",
    "ru": "Русский",
}


def candidate_threshold(value=0.5):
    """Validate the comparison confidence threshold shared by UI and workers."""
    if isinstance(value, bool):
        raise ValueError("Comparison confidence threshold must be between 0.01 and 0.9")
    value = float(value)
    if not 0.01 <= value <= 0.9:
        raise ValueError("Comparison confidence threshold must be between 0.01 and 0.9")
    return value


def load_candidate_threshold(path=None):
    try:
        return candidate_threshold(load_settings(path).get("candidate_threshold", 0.5))
    except (ValueError, TypeError):
        return 0.5


def settings_path() -> Path:
    base = os.environ.get("APPDATA") or os.environ.get("XDG_CONFIG_HOME")
    return (Path(base) if base else Path.home() / ".config") / "FormExtractor" / "settings.json"


def load_settings(path: Path | None = None) -> dict:
    try:
        value = json.loads((path or settings_path()).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def load_language(path: Path | None = None) -> str:
    language = load_settings(path).get("interface_language")
    return language if isinstance(language, str) and language in LANGUAGES else "en"


def save_language(language: str, path: Path | None = None) -> None:
    if language not in LANGUAGES:
        raise ValueError(f"Unknown interface language: {language}")
    update_settings({"interface_language": language}, path)


def update_settings(changes: dict, path: Path | None = None) -> None:
    """Merge preferences and remove obsolete copies of area definitions."""
    value = load_settings(path)
    value.update(changes)
    files = value.get("files")
    if isinstance(files, dict):
        value["files"] = {
            key: {name: item for name, item in preferences.items() if name != "areas"}
            for key, preferences in files.items()
            if isinstance(preferences, dict)
        }
    destination = path or settings_path()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=destination.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary, destination)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

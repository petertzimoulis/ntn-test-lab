from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from .release_info import APP_NAME


def _app_slug(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return text or "neutrino_test_lab"


def get_project_root() -> Path:
    if getattr(sys, "frozen", False):
        bundle_root = getattr(sys, "_MEIPASS", None)
        if bundle_root:
            return Path(bundle_root)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[1]


def get_app_state_root() -> Path:
    if getattr(sys, "frozen", False):
        if sys.platform == "darwin":
            return Path.home() / "Library" / "Application Support" / APP_NAME
        if sys.platform == "win32":
            appdata = os.environ.get("APPDATA")
            base_dir = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
            return base_dir / APP_NAME
        xdg_data_home = os.environ.get("XDG_DATA_HOME")
        base_dir = Path(xdg_data_home) if xdg_data_home else Path.home() / ".local" / "share"
        return base_dir / _app_slug(APP_NAME)
    return get_project_root() / ".neutrino_lab_state"


ROOT = get_project_root()
APP_STATE_DIR = get_app_state_root()
DEFAULT_EXPORT_DIR = APP_STATE_DIR / "exports" / "lab_exports"
UPDATES_DIR = APP_STATE_DIR / "updates"
UPDATE_DOWNLOADS_DIR = UPDATES_DIR / "downloads"
UPDATE_STAGING_DIR = UPDATES_DIR / "staged"
UPDATE_SCRIPT_DIR = UPDATES_DIR / "scripts"
SETTINGS_FILE = APP_STATE_DIR / "settings.json"
CUSTOM_DATASETS_DIR = APP_STATE_DIR / "datasets"


def ensure_state_dirs() -> None:
    APP_STATE_DIR.mkdir(parents=True, exist_ok=True)
    DEFAULT_EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    CUSTOM_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
    UPDATE_DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
    UPDATE_STAGING_DIR.mkdir(parents=True, exist_ok=True)
    UPDATE_SCRIPT_DIR.mkdir(parents=True, exist_ok=True)


def load_json_file(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return default


def save_json_file(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

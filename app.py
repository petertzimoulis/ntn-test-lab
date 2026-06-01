from __future__ import annotations

import io
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime
import hashlib
from html import escape as html_escape
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
import zipfile

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from packaging.version import InvalidVersion, Version
import pandas as pd
import streamlit as st
from streamlit.components.v1 import html

from src.dataset_workspaces import DatasetWorkspace, built_in_dataset_workspaces, slugify_dataset_key
from src.release_info import APP_NAME, APP_VERSION, DEFAULT_BETA_RELEASE_TAG, DEFAULT_GITHUB_REPO
from src.run_analysis import run_analysis_for_workspace
from src.plots import slugify


def get_project_root() -> Path:
    if getattr(sys, "frozen", False):
        bundle_root = getattr(sys, "_MEIPASS", None)
        if bundle_root:
            return Path(bundle_root)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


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
        return base_dir / slugify(APP_NAME)
    return get_project_root() / ".neutrino_lab_state"


ROOT = get_project_root()
APP_STATE_DIR = get_app_state_root()
DEFAULT_EXPORT_DIR = APP_STATE_DIR / "exports" / "lab_exports"
UPDATES_DIR = APP_STATE_DIR / "updates"
UPDATE_DOWNLOADS_DIR = UPDATES_DIR / "downloads"
UPDATE_STAGING_DIR = UPDATES_DIR / "staged"
UPDATE_SCRIPT_DIR = UPDATES_DIR / "scripts"
PRESETS_FILE = APP_STATE_DIR / "presets.json"
ANNOTATIONS_FILE = APP_STATE_DIR / "annotations.json"
SETTINGS_FILE = APP_STATE_DIR / "settings.json"
EXPORT_LOG_FILE = APP_STATE_DIR / "export_log.json"
CUSTOM_DATASETS_DIR = APP_STATE_DIR / "datasets"
NAVIGATION_HISTORY_LIMIT = 24
HOME_VIEW = "Test Explorer"
MAIN_VIEW_OPTIONS = [
    "Test Explorer",
    "Compare",
    "Sweeps",
    "Inspectors",
    "Gold Medal Lab",
    "Graph Studio",
    "Consensus Lab",
    "Table Lab",
    "Settings & Exports",
]

VIEW_METADATA = {
    "Test Explorer": {
        "subtitle": "Review the active test, audit confusion matrices, and inspect subject-level predictions.",
        "shortcut": "g",
    },
    "Compare": {
        "subtitle": "Place multiple tests side by side and measure where they disagree.",
        "shortcut": "c",
    },
    "Sweeps": {
        "subtitle": "Trace how metrics move as thresholds, depth, and formulas are adjusted.",
        "shortcut": "w",
    },
    "Inspectors": {
        "subtitle": "Drill into subject-level outcomes and raw evidence tables.",
        "shortcut": "i",
    },
    "Gold Medal Lab": {
        "subtitle": "Tune bell-curve style cutoffs and inspect who stays inside each gate.",
        "shortcut": "l",
    },
    "Graph Studio": {
        "subtitle": "Plot formulas and dataset curves with an exploratory graphing workflow.",
        "shortcut": "v",
    },
    "Consensus Lab": {
        "subtitle": "Build ensemble-style combinations and inspect agreement at the subject level.",
        "shortcut": "n",
    },
    "Table Lab": {
        "subtitle": "Filter, export, and temporarily edit loaded tables in one place.",
        "shortcut": "t",
    },
    "Settings & Exports": {
        "subtitle": "Manage datasets, appearance, exports, and saved workspace settings.",
        "shortcut": "e",
    },
}

VIEW_SHORT_LABELS = {
    "Test Explorer": "Explorer",
    "Compare": "Compare",
    "Sweeps": "Sweeps",
    "Inspectors": "Inspectors",
    "Gold Medal Lab": "Gold Medal",
    "Graph Studio": "Graphs",
    "Consensus Lab": "Consensus",
    "Table Lab": "Tables",
    "Settings & Exports": "Settings",
}

TEST_COLUMNS = [
    "method_name",
    "method_family",
    "mapping_type",
    "threshold",
    "subset_group",
    "count_unit",
    "matrix_count_basis",
    "notes",
    "TP",
    "FP",
    "FN",
    "TN",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "track_recall",
    "cascade_recall",
    "subjects_counted",
    "subjects_skipped",
    "classification_depth",
    "eligible_subjects",
    "raw_classification_cap_per_video",
]

NUMERIC_METRICS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "track_recall",
    "cascade_recall",
    "subjects_counted",
    "subjects_skipped",
    "coverage",
    "threshold",
    "classification_depth",
    "user_z_threshold",
]

FILTERABLE_COLUMNS = [
    "method_name",
    "method_family",
    "mapping_type",
    "subset_group",
    "count_unit",
    "matrix_count_basis",
    "source_table",
    "notes",
    "threshold",
    "classification_depth",
    "user_z_threshold",
    "accuracy",
    "balanced_accuracy",
    "f1",
    "subjects_counted",
]

GOLD_SCORE_COLUMNS = [
    "user_identifier",
    "accuracy",
    "smoothed_accuracy",
    "centered_accuracy",
    "user_vote_count",
    "mean_duration_seconds",
    "median_duration_seconds",
    "std_duration_seconds",
    "dominant_answer_fraction",
    "experience_weight",
    "derived_accuracy_floor",
    "population_duration_band_lower_seconds",
    "population_duration_band_upper_seconds",
    "is_genuine_user",
]

PERSISTED_SETTING_KEYS = [
    "selected_dataset_key",
    "theme_mode",
    "accent_color",
    "highlight_color",
    "surface_tint",
    "compact_mode",
    "layout_mode",
    "export_folder",
    "github_repo",
    "beta_release_tag",
    "check_updates_on_launch",
    "auto_download_updates",
]

FORMULA_PRESETS = {
    "Bell Curve": "\n".join(
        [
            "Standard normal: exp(-0.5 * x**2) / sqrt(2*pi)",
            "Wide bell: exp(-0.5 * (x / 1.8)**2) / (1.8 * sqrt(2*pi))",
        ]
    ),
    "Signal Playground": "\n".join(
        [
            "Damped sine: exp(-0.12 * x) * sin(2.3 * x)",
            "Shifted cosine: 0.45 * cos(1.2 * x - 1.4)",
            "Trend: 0.08 * x - 0.3",
        ]
    ),
    "Classification Curves": "\n".join(
        [
            "Sigmoid: 1 / (1 + exp(-x))",
            "Tanh: tanh(x)",
            "Thresholded score: where(x > 0.8, 1.0, 0.15)",
        ]
    ),
    "Polynomial Mix": "\n".join(
        [
            "Cubic: 0.015*x**3 - 0.12*x",
            "Quadratic: -0.08*(x-1.8)**2 + 0.6",
        ]
    ),
}

SAFE_MATH_NAMESPACE = {
    "np": np,
    "abs": np.abs,
    "arctan": np.arctan,
    "ceil": np.ceil,
    "clip": np.clip,
    "cos": np.cos,
    "cosh": np.cosh,
    "e": np.e,
    "exp": np.exp,
    "floor": np.floor,
    "log": np.log,
    "log10": np.log10,
    "maximum": np.maximum,
    "minimum": np.minimum,
    "pi": np.pi,
    "power": np.power,
    "sign": np.sign,
    "sin": np.sin,
    "sinh": np.sinh,
    "sqrt": np.sqrt,
    "tan": np.tan,
    "tanh": np.tanh,
    "where": np.where,
}

THEME_DEFAULTS = {
    "selected_dataset_key": "",
    "theme_mode": "Light",
    "accent_color": "#0f766e",
    "highlight_color": "#1d4ed8",
    "surface_tint": "#f3f4f6",
    "compact_mode": False,
    "layout_mode": "Split",
    "export_folder": str(DEFAULT_EXPORT_DIR),
    "github_repo": DEFAULT_GITHUB_REPO,
    "beta_release_tag": DEFAULT_BETA_RELEASE_TAG,
    "check_updates_on_launch": True,
    "auto_download_updates": True,
}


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


def normalize_github_repo(value: str) -> str:
    return value.strip().strip("/")


def github_release_page_url(repo: str, tag: str) -> str:
    return f"https://github.com/{repo}/releases/tag/{tag}"


def github_releases_url(repo: str) -> str:
    return f"https://github.com/{repo}/releases"


@st.cache_data(show_spinner=False, ttl=300)
def fetch_github_release(repo: str, tag: str) -> dict[str, Any]:
    normalized_repo = normalize_github_repo(repo)
    normalized_tag = tag.strip()
    if not normalized_repo or not normalized_tag:
        return {}

    request = Request(
        f"https://api.github.com/repos/{normalized_repo}/releases/tags/{normalized_tag}",
        headers={
            "Accept": "application/vnd.github+json",
            "User-Agent": APP_NAME,
        },
    )
    try:
        with urlopen(request, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        if exc.code == 404:
            return {"error": "Release tag not found on GitHub yet."}
        return {"error": f"GitHub API returned HTTP {exc.code}."}
    except (URLError, TimeoutError, OSError, json.JSONDecodeError):
        return {"error": "GitHub release metadata could not be loaded right now."}


@st.cache_data(show_spinner=False, ttl=300)
def fetch_remote_json(url: str) -> dict[str, Any]:
    request = Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": APP_NAME,
        },
    )
    try:
        with urlopen(request, timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError):
        return {}


def parse_version_text(value: str | None) -> Version | None:
    if not value:
        return None
    cleaned = str(value).strip()
    if cleaned.lower().startswith("v"):
        cleaned = cleaned[1:]
    try:
        return Version(cleaned)
    except InvalidVersion:
        return None


def extract_version_text(value: str | None) -> str:
    if not value:
        return ""
    match = re.search(r"\d+\.\d+\.\d+(?:[-+._a-zA-Z0-9]*)?", str(value))
    return match.group(0) if match else ""


def current_platform_key() -> str:
    if sys.platform == "darwin":
        return "macos"
    if sys.platform == "win32":
        return "windows"
    if sys.platform.startswith("linux"):
        return "linux"
    return "unknown"


def current_platform_label() -> str:
    return {
        "macos": "macOS",
        "windows": "Windows",
        "linux": "Linux",
    }.get(current_platform_key(), sys.platform)


def current_platform_archive_suffix() -> str:
    return ".tar.gz" if current_platform_key() == "linux" else ".zip"


def current_platform_asset_token() -> str:
    return {
        "macos": "macOS",
        "windows": "Windows",
        "linux": "Linux",
    }.get(current_platform_key(), "")


def find_release_asset(release_payload: dict[str, Any], asset_name: str) -> dict[str, Any] | None:
    for asset in release_payload.get("assets") or []:
        if str(asset.get("name") or "") == asset_name:
            return asset
    return None


def find_platform_release_asset(release_payload: dict[str, Any]) -> dict[str, Any] | None:
    token = current_platform_asset_token()
    suffix = current_platform_archive_suffix()
    for asset in release_payload.get("assets") or []:
        asset_name = str(asset.get("name") or "")
        if token and token in asset_name and asset_name.endswith(suffix):
            return asset
    return None


def current_installation_target() -> Path | None:
    if not getattr(sys, "frozen", False):
        return None

    exec_path = Path(sys.executable).resolve()
    if current_platform_key() == "macos":
        for parent in exec_path.parents:
            if parent.suffix == ".app":
                return parent
        return exec_path.parent
    return exec_path.parent


def relaunch_target_for_install(target_path: Path) -> Path:
    if current_platform_key() == "macos":
        return target_path
    return target_path / Path(sys.executable).name


def downloaded_update_path(asset_name: str, latest_version: str) -> Path:
    return UPDATE_DOWNLOADS_DIR / latest_version / asset_name


def verify_download_digest(file_path: Path, digest_text: str | None) -> bool:
    if not digest_text or not str(digest_text).startswith("sha256:"):
        return True
    expected = str(digest_text).split(":", 1)[1].strip().lower()
    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest().lower() == expected


def download_update_asset(asset: dict[str, Any], latest_version: str) -> Path:
    asset_name = str(asset.get("name") or "update_package")
    target_path = downloaded_update_path(asset_name, latest_version)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    expected_size = int(asset.get("size") or 0)
    digest_text = str(asset.get("digest") or "")

    if target_path.exists():
        size_matches = expected_size <= 0 or target_path.stat().st_size == expected_size
        digest_matches = verify_download_digest(target_path, digest_text)
        if size_matches and digest_matches:
            return target_path
        target_path.unlink(missing_ok=True)

    request = Request(
        str(asset.get("browser_download_url") or ""),
        headers={"User-Agent": APP_NAME},
    )
    with urlopen(request, timeout=60) as response, target_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)

    if not verify_download_digest(target_path, digest_text):
        target_path.unlink(missing_ok=True)
        raise RuntimeError("Downloaded update digest did not match the GitHub release asset.")

    return target_path


def extract_update_archive(archive_path: Path, latest_version: str) -> Path:
    staging_dir = UPDATE_STAGING_DIR / latest_version / current_platform_key()
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)

    if archive_path.name.endswith(".tar.gz"):
        with tarfile.open(archive_path, "r:gz") as archive:
            archive.extractall(staging_dir)
    else:
        with zipfile.ZipFile(archive_path) as archive:
            archive.extractall(staging_dir)

    return staging_dir


def locate_staged_install_source(staging_dir: Path) -> Path:
    if current_platform_key() == "macos":
        apps = sorted(staging_dir.rglob("*.app"))
        if apps:
            return apps[0]
    direct_match = staging_dir / APP_NAME
    if direct_match.exists():
        return direct_match
    children = [path for path in staging_dir.iterdir() if path.name != "__MACOSX"]
    if len(children) == 1:
        return children[0]
    named_match = sorted(staging_dir.rglob(APP_NAME))
    if named_match:
        return named_match[0]
    raise FileNotFoundError("The downloaded update package did not contain an installable app folder.")


def stage_downloaded_update(archive_path: Path, latest_version: str) -> Path:
    staging_dir = extract_update_archive(archive_path, latest_version)
    return locate_staged_install_source(staging_dir)


def write_posix_update_script() -> Path:
    script_path = UPDATE_SCRIPT_DIR / "install_update.sh"
    script_path.write_text(
        "\n".join(
            [
                "#!/bin/sh",
                'PID_TO_WAIT="$1"',
                'SOURCE_PATH="$2"',
                'DESTINATION_PATH="$3"',
                'PLATFORM_KEY="$4"',
                'RELAUNCH_PATH="$5"',
                'while kill -0 "$PID_TO_WAIT" 2>/dev/null; do',
                "  sleep 1",
                "done",
                'mkdir -p "$(dirname "$DESTINATION_PATH")"',
                'rm -rf "$DESTINATION_PATH"',
                'cp -R "$SOURCE_PATH" "$DESTINATION_PATH"',
                'if [ "$PLATFORM_KEY" = "macos" ]; then',
                '  open "$DESTINATION_PATH"',
                "else",
                '  "$RELAUNCH_PATH" >/dev/null 2>&1 &',
                "fi",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    script_path.chmod(0o755)
    return script_path


def write_windows_update_script() -> Path:
    script_path = UPDATE_SCRIPT_DIR / "install_update.ps1"
    script_path.write_text(
        "\n".join(
            [
                "param(",
                "  [int]$PidToWait,",
                "  [string]$SourcePath,",
                "  [string]$DestinationPath,",
                "  [string]$ExecutablePath",
                ")",
                "while (Get-Process -Id $PidToWait -ErrorAction SilentlyContinue) {",
                "  Start-Sleep -Milliseconds 500",
                "}",
                "$parent = Split-Path -Parent $DestinationPath",
                "New-Item -ItemType Directory -Force -Path $parent | Out-Null",
                "if (Test-Path $DestinationPath) {",
                "  Remove-Item $DestinationPath -Recurse -Force",
                "}",
                "Copy-Item $SourcePath $DestinationPath -Recurse -Force",
                "Start-Process $ExecutablePath",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return script_path


def launch_installer_for_staged_update(staged_source: Path) -> None:
    install_target = current_installation_target()
    if install_target is None:
        raise RuntimeError("Automatic install is available only in packaged desktop builds.")

    relaunch_target = relaunch_target_for_install(install_target)
    if current_platform_key() == "windows":
        script_path = write_windows_update_script()
        creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        subprocess.Popen(
            [
                "powershell",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script_path),
                str(os.getpid()),
                str(staged_source),
                str(install_target),
                str(relaunch_target),
            ],
            creationflags=creationflags,
            close_fds=True,
        )
    else:
        script_path = write_posix_update_script()
        subprocess.Popen(
            [
                "/bin/sh",
                str(script_path),
                str(os.getpid()),
                str(staged_source),
                str(install_target),
                current_platform_key(),
                str(relaunch_target),
            ],
            start_new_session=True,
            close_fds=True,
        )

    os._exit(0)


def build_update_status(repo: str, tag: str) -> dict[str, Any]:
    normalized_repo = normalize_github_repo(repo)
    normalized_tag = tag.strip()
    if not normalized_repo or not normalized_tag:
        return {}

    release_payload = fetch_github_release(normalized_repo, normalized_tag)
    release_url = github_release_page_url(normalized_repo, normalized_tag)
    if release_payload.get("error"):
        return {
            "error": str(release_payload["error"]),
            "release_url": release_url,
            "current_version": APP_VERSION,
            "platform_label": current_platform_label(),
        }

    manifest_asset = find_release_asset(release_payload, "release-manifest.json")
    manifest_payload = {}
    if manifest_asset and manifest_asset.get("browser_download_url"):
        manifest_payload = fetch_remote_json(str(manifest_asset["browser_download_url"]))

    latest_version = str(
        manifest_payload.get("version")
        or extract_version_text(release_payload.get("name"))
        or extract_version_text(release_payload.get("tag_name"))
        or APP_VERSION
    )
    latest_parsed = parse_version_text(latest_version)
    current_parsed = parse_version_text(APP_VERSION)
    asset = find_platform_release_asset(release_payload)

    update_available = False
    if latest_parsed is not None and current_parsed is not None:
        update_available = latest_parsed > current_parsed
    elif latest_version and latest_version != APP_VERSION:
        update_available = True

    status = {
        "current_version": APP_VERSION,
        "latest_version": latest_version,
        "platform_label": current_platform_label(),
        "release_name": str(release_payload.get("name") or normalized_tag),
        "release_url": release_url,
        "published_at": str(release_payload.get("published_at") or release_payload.get("created_at") or "unknown"),
        "asset": asset,
        "manifest": manifest_payload,
        "update_available": update_available,
        "downloaded_path": "",
        "install_supported": bool(getattr(sys, "frozen", False)),
    }

    if asset is None:
        status["error"] = f"No {current_platform_label()} release asset was found in the GitHub release."
        return status

    download_path = downloaded_update_path(str(asset.get("name") or "update_package"), latest_version)
    if download_path.exists():
        status["downloaded_path"] = str(download_path)

    return status


def maybe_run_update_check(force: bool = False) -> None:
    repo_value = normalize_github_repo(st.session_state.get("github_repo", THEME_DEFAULTS["github_repo"]))
    tag_value = str(st.session_state.get("beta_release_tag", THEME_DEFAULTS["beta_release_tag"])).strip()
    check_on_launch = bool(st.session_state.get("check_updates_on_launch", True))
    auto_download = bool(st.session_state.get("auto_download_updates", True))
    signature = "|".join(
        [
            repo_value,
            tag_value,
            APP_VERSION,
            str(check_on_launch),
            str(auto_download),
            str(force),
        ]
    )
    if st.session_state.get("_update_check_signature") == signature:
        return

    st.session_state["_update_check_signature"] = signature
    if not repo_value:
        st.session_state["update_status"] = {}
        return
    if not force and not check_on_launch:
        st.session_state["update_status"] = {}
        return

    status = build_update_status(repo_value, tag_value)
    if (
        status
        and status.get("update_available")
        and (force or check_on_launch)
        and auto_download
        and status.get("asset")
        and not status.get("downloaded_path")
    ):
        try:
            download_path = download_update_asset(status["asset"], str(status.get("latest_version") or APP_VERSION))
            status["downloaded_path"] = str(download_path)
        except Exception as exc:  # noqa: BLE001
            status["download_error"] = str(exc)

    st.session_state["update_status"] = status


def render_beta_update_panel() -> None:
    repo_value = normalize_github_repo(st.session_state.get("github_repo", THEME_DEFAULTS["github_repo"]))
    tag_value = str(st.session_state.get("beta_release_tag", THEME_DEFAULTS["beta_release_tag"])).strip()

    st.markdown("**Beta Updates**")
    st.caption("Use a rolling GitHub prerelease so testers can check, download, and install the newest desktop build from inside the app.")
    st.text_input("GitHub repo", key="github_repo", placeholder="owner/repo")
    st.text_input("Beta release tag", key="beta_release_tag")
    toggle_cols = st.columns(2)
    with toggle_cols[0]:
        st.toggle("Check on launch", key="check_updates_on_launch")
    with toggle_cols[1]:
        st.toggle("Auto-download updates", key="auto_download_updates")
    st.caption(f"Current app version: `{APP_VERSION}`")

    action_cols = st.columns(2)
    with action_cols[0]:
        if st.button("Refresh update status", key="refresh_beta_update_status", use_container_width=True):
            fetch_github_release.clear()
            fetch_remote_json.clear()
            st.session_state.pop("_update_check_signature", None)
            maybe_run_update_check(force=True)
            st.rerun()

    if not repo_value:
        st.info("Add a GitHub repo slug such as `owner/repo` to turn on beta release links in the app.")
        return

    maybe_run_update_check(force=True)
    status = st.session_state.get("update_status", {})
    release_url = str(status.get("release_url") or github_release_page_url(repo_value, tag_value))
    releases_url = github_releases_url(repo_value)

    with action_cols[1]:
        st.link_button("Open GitHub releases", releases_url, use_container_width=True)

    if status.get("error"):
        st.warning(str(status["error"]))
        return

    release_name = str(status.get("release_name") or tag_value)
    latest_version = str(status.get("latest_version") or APP_VERSION)
    published_at = str(status.get("published_at") or "unknown")
    asset = status.get("asset") or {}
    st.caption(f"Latest beta: `{release_name}`")
    st.caption(f"Latest version: `{latest_version}`")
    st.caption(f"Published: `{published_at}`")
    st.caption(f"Platform package: `{asset.get('name', 'not found')}`")

    if status.get("update_available"):
        st.warning(f"An update is available for {status.get('platform_label', current_platform_label())}: `{APP_VERSION}` -> `{latest_version}`")
    else:
        st.success("This build is up to date with the configured GitHub beta release.")

    downloaded_path = Path(str(status.get("downloaded_path") or "")) if status.get("downloaded_path") else None
    if status.get("download_error"):
        st.warning(str(status["download_error"]))

    manual_download_url = str(asset.get("browser_download_url") or release_url)
    if downloaded_path and downloaded_path.exists():
        st.caption(f"Downloaded update package: `{downloaded_path}`")
    else:
        if st.button("Download latest update", key="download_latest_update", use_container_width=True, disabled=not bool(status.get("update_available"))):
            try:
                download_path = download_update_asset(asset, latest_version)
                status["downloaded_path"] = str(download_path)
                st.session_state["update_status"] = status
                st.success(f"Downloaded update to {download_path}")
                st.rerun()
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
        st.link_button("Download from GitHub in browser", manual_download_url, use_container_width=True)

    if downloaded_path and downloaded_path.exists():
        if status.get("install_supported"):
            if st.button("Install downloaded update and relaunch", key="install_downloaded_update", use_container_width=True):
                try:
                    staged_source = stage_downloaded_update(downloaded_path, latest_version)
                    launch_installer_for_staged_update(staged_source)
                except Exception as exc:  # noqa: BLE001
                    st.error(str(exc))
        else:
            st.info("Automatic install is available in packaged desktop builds. When running from source, use the downloaded archive manually.")

def build_catalog_files(summary_dir: Path) -> dict[str, Path]:
    return {
        "method_comparison": summary_dir / "method_comparison.csv",
        "threshold_results": summary_dir / "threshold_results.csv",
        "summary_matrix_selection": summary_dir / "summary_matrix_selection.csv",
        "gold_medal_summary": summary_dir / "gold_medal_summary_matrix_selection.csv",
        "gold_medal_literature_summary": summary_dir / "gold_medal_literature_summary_matrix_selection.csv",
        "classification_depth_summary": summary_dir / "classification_depth_summary_matrix_selection.csv",
        "classification_depth_results": summary_dir / "classification_depth_results.csv",
        "multiclass_method_comparison": summary_dir / "multiclass_method_comparison.csv",
        "recommended_test_shortlist": summary_dir / "recommended_test_shortlist.csv",
    }


def build_prediction_files(summary_dir: Path) -> dict[str, Path]:
    return {
        "subject_level_predictions": summary_dir / "subject_level_predictions.csv",
        "classification_depth_predictions": summary_dir / "classification_depth_predictions.csv",
        "meta_subject_level_predictions": summary_dir / "meta_subject_level_predictions.csv",
    }


def build_raw_table_files(summary_dir: Path, processed_dir: Path) -> dict[str, Path]:
    return {
        "method_comparison": summary_dir / "method_comparison.csv",
        "threshold_results": summary_dir / "threshold_results.csv",
        "recommended_test_shortlist": summary_dir / "recommended_test_shortlist.csv",
        "confidence_results": summary_dir / "confidence_results.csv",
        "summary_matrix_selection": summary_dir / "summary_matrix_selection.csv",
        "gold_medal_genuine_user_scores": summary_dir / "gold_medal_genuine_user_scores.csv",
        "gold_medal_literature_diagnostics": summary_dir / "gold_medal_literature_diagnostics.csv",
        "christy_genuine_user_scores": summary_dir / "gold_medal_genuine_user_scores.csv",
        "classification_depth_results": summary_dir / "classification_depth_results.csv",
        "subject_vote_table": processed_dir / "subject_vote_table.csv",
        "behavior_flagged_votes": processed_dir / "behavior_flagged_votes.csv",
        "votes_with_truth": processed_dir / "votes_with_truth.csv",
    }


def custom_dataset_manifest_path(key: str) -> Path:
    return CUSTOM_DATASETS_DIR / key / "workspace.json"


def serialize_workspace(workspace: DatasetWorkspace, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "key": workspace.key,
        "label": workspace.label,
        "raw_dir": str(workspace.raw_dir),
        "processed_dir": str(workspace.processed_dir),
        "outputs_root": str(workspace.outputs_root),
    }
    if extra:
        payload.update(extra)
    return payload


def deserialize_workspace(payload: dict[str, Any]) -> DatasetWorkspace | None:
    required = {"key", "label", "raw_dir", "processed_dir", "outputs_root"}
    if not required.issubset(payload):
        return None
    return DatasetWorkspace(
        key=str(payload["key"]),
        label=str(payload["label"]),
        raw_dir=Path(str(payload["raw_dir"])),
        processed_dir=Path(str(payload["processed_dir"])),
        outputs_root=Path(str(payload["outputs_root"])),
    )


def built_in_workspace_keys() -> set[str]:
    return set(built_in_dataset_workspaces(ROOT))


def load_dataset_workspaces(include_built_ins: bool = True) -> dict[str, DatasetWorkspace]:
    workspaces = built_in_dataset_workspaces(ROOT) if include_built_ins else {}
    for manifest in sorted(CUSTOM_DATASETS_DIR.glob("*/workspace.json")):
        payload = load_json_file(manifest, {})
        if not isinstance(payload, dict):
            continue
        workspace = deserialize_workspace(payload)
        if workspace is not None:
            workspaces[workspace.key] = workspace
    return workspaces


def dataset_options() -> list[str]:
    return sorted(load_dataset_workspaces().keys(), key=lambda key: load_dataset_workspaces()[key].label.lower())


def custom_dataset_keys() -> list[str]:
    keys: list[str] = []
    for manifest in sorted(CUSTOM_DATASETS_DIR.glob("*/workspace.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        payload = load_json_file(manifest, {})
        if isinstance(payload, dict) and payload.get("key"):
            keys.append(str(payload["key"]))
    return keys


def choose_default_dataset_key(saved_key: str | None = None) -> str:
    workspaces = load_dataset_workspaces()
    if saved_key and saved_key in workspaces and saved_key not in built_in_workspace_keys():
        return saved_key
    custom_keys = [key for key in custom_dataset_keys() if key in workspaces]
    if custom_keys:
        return custom_keys[0]
    return ""


def resolve_current_workspace() -> DatasetWorkspace | None:
    workspaces = load_dataset_workspaces()
    selected_key = st.session_state.get("selected_dataset_key", "")
    if selected_key not in workspaces:
        selected_key = choose_default_dataset_key(selected_key)
        st.session_state["selected_dataset_key"] = selected_key
    if not selected_key:
        return None
    return workspaces[selected_key]


def dataset_status(workspace: DatasetWorkspace) -> tuple[int, int]:
    raw_files = len(list(workspace.raw_dir.glob("*"))) if workspace.raw_dir.exists() else 0
    summary_files = len(list(workspace.summary_dir.glob("*.csv"))) if workspace.summary_dir.exists() else 0
    return raw_files, summary_files


def dataset_has_results(workspace: DatasetWorkspace) -> bool:
    return (workspace.summary_dir / "method_comparison.csv").exists()


def save_uploaded_dataset(upload_name: str, uploaded_files: list[Any]) -> DatasetWorkspace:
    key = slugify_dataset_key(upload_name)
    base_dir = CUSTOM_DATASETS_DIR / key
    raw_dir = base_dir / "raw"
    processed_dir = base_dir / "processed"
    outputs_root = base_dir / "outputs"

    if base_dir.exists():
        shutil.rmtree(base_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_root.mkdir(parents=True, exist_ok=True)

    for uploaded_file in uploaded_files:
        target = raw_dir / Path(uploaded_file.name).name
        target.write_bytes(uploaded_file.getbuffer())

    workspace = DatasetWorkspace(
        key=key,
        label=upload_name.strip() or key,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        outputs_root=outputs_root,
    )
    save_json_file(
        custom_dataset_manifest_path(key),
        serialize_workspace(
            workspace,
            extra={
                "dataset_type": "uploaded",
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "uploaded_files": [Path(uploaded_file.name).name for uploaded_file in uploaded_files],
            },
        ),
    )
    return workspace


def delete_uploaded_dataset(dataset_key: str) -> None:
    if dataset_key in built_in_workspace_keys():
        return
    target_dir = CUSTOM_DATASETS_DIR / dataset_key
    if target_dir.exists():
        shutil.rmtree(target_dir)


def workspace_origin_label(dataset_key: str) -> str:
    return "Sample dataset" if dataset_key in built_in_workspace_keys() else "Saved upload"


def extract_user_z(value: str) -> float | None:
    if not isinstance(value, str):
        return None
    match = re.search(r"user-z<=([0-9.]+)", value)
    if not match:
        return None
    return float(match.group(1))


def normalize_columns(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    normalized = df.copy()
    for column in TEST_COLUMNS:
        if column not in normalized.columns:
            normalized[column] = np.nan
    if "f1" not in df.columns and "macro_f1" in df.columns:
        normalized["f1"] = normalized["macro_f1"]
    if "precision" not in df.columns and "macro_precision" in df.columns:
        normalized["precision"] = normalized["macro_precision"]
    if "recall" not in df.columns and "macro_recall" in df.columns:
        normalized["recall"] = normalized["macro_recall"]
    if "method_family" not in df.columns:
        normalized["method_family"] = source_name.replace("_", " ").title()
    if "coverage" not in normalized.columns:
        counted = pd.to_numeric(normalized["subjects_counted"], errors="coerce")
        skipped = pd.to_numeric(normalized["subjects_skipped"], errors="coerce")
        total = counted + skipped
        normalized["coverage"] = np.where(total > 0, counted / total, np.nan)
    return normalized


def build_row_key(row: pd.Series) -> str:
    threshold = "default" if pd.isna(row.get("threshold")) else f"{float(row['threshold']):.2f}"
    depth = "none" if pd.isna(row.get("classification_depth")) else str(int(float(row["classification_depth"])))
    return " | ".join(
        [
            str(row.get("method_name", "")),
            str(row.get("mapping_type", "")),
            str(row.get("subset_group", "")),
            str(row.get("count_unit", "")),
            threshold,
            depth,
        ]
    )


def build_variant_label(row: pd.Series) -> str:
    bits = [str(row.get("method_name", "Unknown"))]
    if pd.notna(row.get("mapping_type")):
        bits.append(f"map={row['mapping_type']}")
    if pd.notna(row.get("threshold")):
        bits.append(f"thr={float(row['threshold']):.2f}")
    if pd.notna(row.get("classification_depth")):
        bits.append(f"depth={int(float(row['classification_depth']))}")
    if pd.notna(row.get("user_z_threshold")):
        bits.append(f"z={float(row['user_z_threshold']):.1f}")
    if pd.notna(row.get("subset_group")):
        bits.append(str(row["subset_group"]).replace("_", " "))
    bits.append(f"src={row['source_table']}")
    return " | ".join(bits)


def build_confusion_index(confusion_dir: Path) -> dict[str, str]:
    index: dict[str, str] = {}
    for image_path in confusion_dir.rglob("*.png"):
        index.setdefault(image_path.name, str(image_path))
    return index


def expected_confusion_filename(row: pd.Series) -> str:
    threshold_text = "default" if pd.isna(row.get("threshold")) else f"thr_{float(row['threshold']):.2f}"
    suffix = "__5x5.png" if str(row.get("mapping_type")) == "5_class" else ".png"
    return (
        f"{slugify(str(row['method_name']))}__"
        f"{slugify(str(row.get('mapping_type', 'all')))}__"
        f"{slugify(str(row.get('subset_group', 'all')))}__"
        f"{slugify(threshold_text)}{suffix}"
    )


def median_or_default(series: pd.Series, fallback: float) -> float:
    numeric = pd.to_numeric(series, errors="coerce").dropna()
    if numeric.empty:
        return fallback
    return float(numeric.median())


def to_numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    color = hex_color.lstrip("#")
    if len(color) != 6:
        return f"rgba(15, 118, 110, {alpha})"
    red = int(color[0:2], 16)
    green = int(color[2:4], 16)
    blue = int(color[4:6], 16)
    return f"rgba({red}, {green}, {blue}, {alpha})"


def hex_to_mpl_rgba(hex_color: str, alpha: float) -> tuple[float, float, float, float]:
    color = hex_color.lstrip("#")
    if len(color) != 6:
        return (15 / 255, 118 / 255, 110 / 255, alpha)
    red = int(color[0:2], 16) / 255
    green = int(color[2:4], 16) / 255
    blue = int(color[4:6], 16) / 255
    return (red, green, blue, alpha)


def clamp_float(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def slider_step(minimum: float, maximum: float) -> float:
    span = abs(maximum - minimum)
    if span <= 1:
        return max(span / 200, 0.001)
    if span <= 10:
        return max(span / 200, 0.01)
    if span <= 200:
        return max(span / 200, 0.1)
    return max(span / 250, 1.0)


def percentile_for_value(series: pd.Series, value: float) -> float:
    numeric = to_numeric_series(series).dropna()
    if numeric.empty:
        return 0.0
    return float((numeric <= value).mean() * 100)


def plot_palette(accent_color: str, highlight_color: str) -> list[str]:
    return [
        accent_color,
        highlight_color,
        "#f97316",
        "#0891b2",
        "#dc2626",
        "#16a34a",
        "#7c3aed",
        "#ca8a04",
    ]


def is_track_like(value: Any) -> bool | None:
    if pd.isna(value):
        return None
    text = str(value).strip().lower()
    if "track" in text:
        return True
    if "cascade" in text:
        return False
    return None


def compute_binary_metrics(prediction_df: pd.DataFrame) -> dict[str, float]:
    if prediction_df.empty:
        return {}
    working = prediction_df.copy()
    working["true_is_track"] = working["true_label"].apply(is_track_like)
    working["pred_is_track"] = working["prediction"].apply(is_track_like)
    working = working[working["true_is_track"].notna() & working["pred_is_track"].notna()]
    if working.empty:
        return {}

    true_track = working["true_is_track"].astype(bool)
    pred_track = working["pred_is_track"].astype(bool)

    tp = int((true_track & pred_track).sum())
    fn = int((true_track & ~pred_track).sum())
    fp = int((~true_track & pred_track).sum())
    tn = int((~true_track & ~pred_track).sum())
    total = tp + fn + fp + tn
    accuracy = (tp + tn) / total if total else np.nan
    recall_track = tp / (tp + fn) if (tp + fn) else np.nan
    recall_cascade = tn / (tn + fp) if (tn + fp) else np.nan
    balanced = np.nanmean([recall_track, recall_cascade])
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    f1 = (2 * precision * recall_track / (precision + recall_track)) if precision and recall_track else np.nan
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "precision": precision,
        "recall": recall_track,
        "f1": f1,
        "subjects_counted": total,
        "subjects_skipped": 0,
    }


def build_binary_confusion_table(row: pd.Series, normalization: str) -> pd.DataFrame:
    matrix = pd.DataFrame(
        [
            [float(row.get("TP", np.nan) or 0), float(row.get("FN", np.nan) or 0)],
            [float(row.get("FP", np.nan) or 0), float(row.get("TN", np.nan) or 0)],
        ],
        index=["True Track", "True Cascade"],
        columns=["Pred Track", "Pred Cascade"],
    )
    if normalization == "Counts":
        return matrix
    if normalization == "Row %":
        return matrix.div(matrix.sum(axis=1).replace(0, np.nan), axis=0)
    if normalization == "Column %":
        return matrix.div(matrix.sum(axis=0).replace(0, np.nan), axis=1)
    total = matrix.to_numpy().sum()
    return matrix / total if total else matrix


def plot_confusion_matrix(
    matrix: pd.DataFrame,
    title: str,
    accent_color: str,
    highlight_color: str,
    normalization: str,
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    cmap = LinearSegmentedColormap.from_list("neutrino", ["#f8fafc", accent_color, highlight_color])
    values = matrix.fillna(0).to_numpy(dtype=float)
    image = ax.imshow(values, cmap=cmap)
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix.iloc[row_index, col_index]
            if normalization == "Counts":
                label = f"{value:.0f}"
            else:
                label = f"{value:.1%}" if pd.notna(value) else "n/a"
            ax.text(col_index, row_index, label, ha="center", va="center", color="#111111", fontsize=11)
    ax.set_xticks(range(matrix.shape[1]), matrix.columns)
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def figure_to_png_bytes(fig: plt.Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


def plot_metric_curve(
    df: pd.DataFrame,
    x_column: str,
    selected_value: float | None,
    title: str,
    accent_color: str,
    highlight_color: str,
    metrics: list[str] | None = None,
    separate_panels: bool = False,
    log_x: bool = False,
    log_y: bool = False,
    smoothing_window: int = 1,
) -> plt.Figure | None:
    plot_df = df.dropna(subset=[x_column]).sort_values(x_column)
    if plot_df.empty:
        return None

    default_metrics = metrics or ["accuracy", "balanced_accuracy", "f1"]
    active_metrics = [metric_name for metric_name in default_metrics if metric_name in plot_df.columns]
    if not active_metrics:
        return None

    colors = plot_palette(accent_color, highlight_color)
    axis_count = len(active_metrics) if separate_panels else 1
    fig, axes = plt.subplots(
        axis_count,
        1,
        figsize=(7.8, 3.8 * axis_count),
        sharex=True if axis_count > 1 else False,
    )
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for axis_index, metric_name in enumerate(active_metrics):
        ax = axes[axis_index if separate_panels else 0]
        y_values = to_numeric_series(plot_df[metric_name]).copy()
        if smoothing_window > 1:
            y_values = y_values.rolling(window=smoothing_window, min_periods=1).mean()
        ax.plot(
            plot_df[x_column],
            y_values,
            marker="o",
            linewidth=2.1,
            color=colors[axis_index % len(colors)],
            label=metric_name.replace("_", " ").title(),
        )
        ax.fill_between(
            plot_df[x_column],
            y_values,
            alpha=0.08,
            color=colors[axis_index % len(colors)],
        )
        if selected_value is not None:
            ax.axvline(selected_value, color="#111111", linestyle="--", linewidth=1.1)
        ax.set_ylim(0, 1.05 if not log_y else max(1.05, float(np.nanmax(y_values) * 1.1)))
        ax.set_ylabel("Score")
        ax.grid(alpha=0.22)
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        if separate_panels:
            ax.set_title(metric_name.replace("_", " ").title())
        else:
            ax.legend(frameon=False)

    axes[-1].set_xlabel(x_column.replace("_", " ").title())
    if not separate_panels:
        axes[0].set_title(title)
    else:
        fig.suptitle(title, y=0.995)
    fig.tight_layout()
    return fig


def plot_distribution(
    df: pd.DataFrame,
    metric: str,
    accent_color: str,
    highlight_color: str,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    highlight_mask: pd.Series | None = None,
) -> plt.Figure | None:
    series = to_numeric_series(df[metric]).dropna()
    if len(series) < 2:
        return None

    mean = series.mean()
    std = series.std(ddof=0)
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    bins = min(18, max(8, int(math.sqrt(len(series)))))
    ax.hist(series, bins=bins, density=True, color=hex_to_mpl_rgba(accent_color, 0.45), edgecolor=accent_color)

    if std > 0:
        x_values = np.linspace(series.min(), series.max(), 300)
        pdf = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_values - mean) / std) ** 2)
        ax.plot(x_values, pdf, color=highlight_color, linewidth=2.0, label="Normal fit")

    ax.axvline(mean, color=accent_color, linestyle="--", linewidth=1.6, label=f"Mean {mean:.3g}")
    if lower_bound is not None:
        ax.axvline(lower_bound, color="#f97316", linestyle=":", linewidth=1.6, label="Lower gate")
    if upper_bound is not None:
        ax.axvline(upper_bound, color="#ea580c", linestyle=":", linewidth=1.6, label="Upper gate")
    if highlight_mask is not None and highlight_mask.any():
        highlighted = to_numeric_series(df.loc[highlight_mask, metric]).dropna()
        if not highlighted.empty:
            ax.scatter(highlighted, np.zeros(len(highlighted)), color=highlight_color, s=28, alpha=0.7)

    ax.set_title(metric.replace("_", " ").title())
    ax.set_ylabel("Density")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_distribution_suite(
    df: pd.DataFrame,
    metric: str,
    accent_color: str,
    highlight_color: str,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    highlight_mask: pd.Series | None = None,
    title: str | None = None,
) -> plt.Figure | None:
    series = to_numeric_series(df[metric]).dropna()
    if len(series) < 2:
        return None

    mean = float(series.mean())
    std = float(series.std(ddof=0))
    sorted_values = np.sort(series.to_numpy(dtype=float))
    cdf_values = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    bins = min(20, max(10, int(math.sqrt(len(series)))))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    hist_ax, cdf_ax = axes

    hist_ax.hist(series, bins=bins, density=True, color=hex_to_mpl_rgba(accent_color, 0.38), edgecolor=accent_color, linewidth=1.1)
    hist_ax.axvline(mean, color=accent_color, linestyle="--", linewidth=1.6, label=f"Mean {mean:.3g}")

    if std > 0:
        x_values = np.linspace(series.min(), series.max(), 320)
        pdf = (1 / (std * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x_values - mean) / std) ** 2)
        hist_ax.plot(x_values, pdf, color=highlight_color, linewidth=2.1, label="Normal fit")

    if lower_bound is not None and upper_bound is not None:
        hist_ax.axvspan(lower_bound, upper_bound, color=hex_to_mpl_rgba(highlight_color, 0.12))
    elif lower_bound is not None:
        hist_ax.axvspan(lower_bound, float(series.max()), color=hex_to_mpl_rgba(highlight_color, 0.12))

    if lower_bound is not None:
        hist_ax.axvline(lower_bound, color="#f97316", linestyle=":", linewidth=1.7, label="Lower cutoff")
        cdf_ax.axvline(lower_bound, color="#f97316", linestyle=":", linewidth=1.7)
    if upper_bound is not None:
        hist_ax.axvline(upper_bound, color="#ea580c", linestyle=":", linewidth=1.7, label="Upper cutoff")
        cdf_ax.axvline(upper_bound, color="#ea580c", linestyle=":", linewidth=1.7)

    if highlight_mask is not None and highlight_mask.any():
        highlighted = to_numeric_series(df.loc[highlight_mask, metric]).dropna()
        if not highlighted.empty:
            hist_ax.scatter(highlighted, np.zeros(len(highlighted)), color=highlight_color, s=20, alpha=0.65)

    cdf_ax.plot(sorted_values, cdf_values, color=highlight_color, linewidth=2.2)
    cdf_ax.fill_between(sorted_values, cdf_values, alpha=0.08, color=highlight_color)
    if lower_bound is not None and upper_bound is not None:
        cdf_ax.axvspan(lower_bound, upper_bound, color=hex_to_mpl_rgba(highlight_color, 0.1))
    elif lower_bound is not None:
        cdf_ax.axvspan(lower_bound, float(series.max()), color=hex_to_mpl_rgba(highlight_color, 0.1))
    cdf_ax.set_ylim(0, 1.02)
    cdf_ax.set_ylabel("Empirical CDF")

    selected_mask = pd.Series(True, index=series.index)
    if lower_bound is not None:
        selected_mask &= series >= lower_bound
    if upper_bound is not None:
        selected_mask &= series <= upper_bound
    selected_share = float(selected_mask.mean()) if len(selected_mask) else 0.0

    hist_ax.set_title((title or metric).replace("_", " ").title())
    hist_ax.set_ylabel("Density")
    cdf_ax.set_title(f"Selected band: {selected_share:.1%}")
    for ax in axes:
        ax.grid(alpha=0.18)
    hist_ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_gate_scatter(
    df: pd.DataFrame,
    x_metric: str,
    y_metric: str,
    highlight_mask: pd.Series,
    accent_color: str,
    highlight_color: str,
) -> plt.Figure | None:
    working = df[[x_metric, y_metric]].copy()
    working[x_metric] = to_numeric_series(working[x_metric])
    working[y_metric] = to_numeric_series(working[y_metric])
    working = working.dropna()
    if working.empty:
        return None

    aligned_mask = highlight_mask.reindex(working.index, fill_value=False)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.scatter(
        working.loc[~aligned_mask, x_metric],
        working.loc[~aligned_mask, y_metric],
        color=hex_to_mpl_rgba(accent_color, 0.42),
        edgecolor=accent_color,
        s=38,
        linewidth=0.8,
        label="Outside gate",
    )
    if aligned_mask.any():
        ax.scatter(
            working.loc[aligned_mask, x_metric],
            working.loc[aligned_mask, y_metric],
            color=highlight_color,
            s=54,
            linewidth=0.8,
            edgecolor="#ffffff",
            label="Passing gate",
        )
    ax.set_xlabel(x_metric.replace("_", " ").title())
    ax.set_ylabel(y_metric.replace("_", " ").title())
    ax.set_title(f"{y_metric.replace('_', ' ').title()} vs {x_metric.replace('_', ' ').title()}")
    ax.grid(alpha=0.18)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def parse_formula_lines(raw_text: str) -> list[tuple[str, str]]:
    formulas: list[tuple[str, str]] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if ":" in line:
            label, expression = line.split(":", 1)
            formulas.append((label.strip(), expression.strip()))
        else:
            formulas.append((line, line))
    return formulas


def evaluate_formula_expression(expression: str, x_values: np.ndarray) -> np.ndarray:
    namespace = dict(SAFE_MATH_NAMESPACE)
    namespace["x"] = x_values
    result = eval(expression, {"__builtins__": {}}, namespace)
    if np.isscalar(result):
        return np.full_like(x_values, float(result), dtype=float)
    values = np.asarray(result, dtype=float)
    if values.shape != x_values.shape:
        raise ValueError("expression must return one y-value per x-value")
    return values


def plot_formula_studio(
    raw_text: str,
    x_min: float,
    x_max: float,
    samples: int,
    accent_color: str,
    highlight_color: str,
    separate_panels: bool = False,
    fill_area: bool = False,
    log_y: bool = False,
    step_mode: bool = False,
) -> tuple[plt.Figure | None, list[str]]:
    formulas = parse_formula_lines(raw_text)
    if not formulas:
        return None, ["Add at least one expression to plot."]

    x_values = np.linspace(x_min, x_max, samples)
    palette = plot_palette(accent_color, highlight_color)
    errors: list[str] = []
    evaluated: list[tuple[str, np.ndarray]] = []
    for label, expression in formulas:
        try:
            y_values = evaluate_formula_expression(expression, x_values)
            finite_mask = np.isfinite(y_values)
            if finite_mask.any():
                evaluated.append((label, y_values))
            else:
                errors.append(f"{label}: produced no finite y-values.")
        except Exception as exc:
            errors.append(f"{label}: {exc}")

    if not evaluated:
        return None, errors or ["No valid expressions were plotted."]

    axis_count = len(evaluated) if separate_panels else 1
    fig, axes = plt.subplots(axis_count, 1, figsize=(8.2, 3.7 * axis_count), sharex=axis_count > 1)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for index, (label, y_values) in enumerate(evaluated):
        ax = axes[index if separate_panels else 0]
        color = palette[index % len(palette)]
        if step_mode:
            ax.step(x_values, y_values, where="mid", color=color, linewidth=2.0, label=label)
        else:
            ax.plot(x_values, y_values, color=color, linewidth=2.1, label=label)
        if fill_area:
            ax.fill_between(x_values, y_values, alpha=0.08, color=color)
        ax.grid(alpha=0.18)
        if log_y:
            ax.set_yscale("log")
        if separate_panels:
            ax.set_title(label)
        else:
            ax.legend(frameon=False)

    axes[-1].set_xlabel("x")
    axes[0].set_ylabel("y")
    if not separate_panels:
        axes[0].set_title("Function Graphs")
    fig.tight_layout()
    return fig, errors


def plot_dataset_graph(
    df: pd.DataFrame,
    chart_type: str,
    accent_color: str,
    highlight_color: str,
    x_column: str | None = None,
    y_columns: list[str] | None = None,
    metric_columns: list[str] | None = None,
    group_column: str | None = None,
    error_column: str | None = None,
    separate_panels: bool = False,
    log_x: bool = False,
    log_y: bool = False,
    smoothing_window: int = 1,
) -> tuple[plt.Figure | None, list[str]]:
    warnings: list[str] = []
    palette = plot_palette(accent_color, highlight_color)
    group_values: list[tuple[str, pd.DataFrame]]
    if group_column and group_column in df.columns:
        grouped = []
        for group_name, group_frame in df.groupby(group_column, dropna=False):
            label = "missing" if pd.isna(group_name) else str(group_name)
            grouped.append((label, group_frame.copy()))
        if len(grouped) > 8:
            warnings.append("Showing the first 8 groups to keep the chart readable.")
        group_values = grouped[:8]
    else:
        group_values = [("All rows", df.copy())]

    distribution_kinds = {"Histogram", "Density", "CDF", "CCDF", "Box", "Violin"}
    if chart_type in distribution_kinds:
        columns = [column for column in (metric_columns or []) if column in df.columns]
        if not columns:
            return None, ["Choose at least one numeric metric to graph."]
        axis_count = len(columns) if separate_panels else 1
        fig, axes = plt.subplots(axis_count, 1, figsize=(8.2, 3.8 * axis_count), sharex=False)
        if not isinstance(axes, np.ndarray):
            axes = np.array([axes])
        for metric_index, metric_name in enumerate(columns):
            ax = axes[metric_index if separate_panels else 0]
            for group_index, (group_label, group_frame) in enumerate(group_values):
                values = to_numeric_series(group_frame[metric_name]).dropna()
                if values.empty:
                    continue
                color = palette[group_index % len(palette)]
                label = group_label if len(columns) == 1 else f"{group_label} | {metric_name}"
                if chart_type == "Histogram":
                    ax.hist(values, bins=min(24, max(8, int(math.sqrt(len(values))))), alpha=0.32, color=color, edgecolor=color, label=label)
                elif chart_type == "Density":
                    hist, edges = np.histogram(values, bins=min(28, max(10, int(math.sqrt(len(values))))), density=True)
                    centers = (edges[:-1] + edges[1:]) / 2
                    ax.plot(centers, hist, linewidth=2.0, color=color, label=label)
                    ax.fill_between(centers, hist, alpha=0.08, color=color)
                elif chart_type == "CDF":
                    sorted_values = np.sort(values.to_numpy(dtype=float))
                    cdf = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
                    ax.plot(sorted_values, cdf, linewidth=2.0, color=color, label=label)
                elif chart_type == "CCDF":
                    sorted_values = np.sort(values.to_numpy(dtype=float))
                    ccdf = 1 - (np.arange(1, len(sorted_values) + 1) / len(sorted_values))
                    ax.plot(sorted_values, ccdf, linewidth=2.0, color=color, label=label)
                elif chart_type == "Box":
                    ax.boxplot(values, positions=[group_index + 1], widths=0.55, patch_artist=True, boxprops={"facecolor": hex_to_mpl_rgba(color, 0.25), "edgecolor": color}, medianprops={"color": color}, whiskerprops={"color": color}, capprops={"color": color})
                elif chart_type == "Violin":
                    violin = ax.violinplot(values, positions=[group_index + 1], widths=0.75, showmeans=True)
                    for body in violin["bodies"]:
                        body.set_facecolor(color)
                        body.set_edgecolor(color)
                        body.set_alpha(0.18)
                    violin["cmeans"].set_color(color)
            if chart_type in {"Box", "Violin"}:
                ax.set_xticks(range(1, len(group_values) + 1), [label for label, _ in group_values], rotation=20)
            if separate_panels:
                ax.set_title(metric_name.replace("_", " ").title())
            ax.set_ylabel(metric_name.replace("_", " ").title() if separate_panels else "")
            ax.grid(alpha=0.16)
            if chart_type == "CCDF" and log_y:
                ax.set_yscale("log")
            elif log_y and chart_type not in {"Box", "Violin"}:
                ax.set_yscale("log")
            if log_x and chart_type not in {"Box", "Violin"}:
                ax.set_xscale("log")
            if chart_type not in {"Box", "Violin"}:
                ax.legend(frameon=False)
        if not separate_panels:
            axes[0].set_title(chart_type)
        fig.tight_layout()
        return fig, warnings

    if not x_column or x_column not in df.columns:
        return None, ["Choose an x-axis column."]
    y_names = [column for column in (y_columns or []) if column in df.columns]
    if not y_names:
        return None, ["Choose at least one y-axis column."]

    axis_count = len(y_names) if separate_panels else 1
    fig, axes = plt.subplots(axis_count, 1, figsize=(8.4, 3.8 * axis_count), sharex=axis_count > 1)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for y_index, y_name in enumerate(y_names):
        ax = axes[y_index if separate_panels else 0]
        for group_index, (group_label, group_frame) in enumerate(group_values):
            working = group_frame.copy()
            working[x_column] = to_numeric_series(working[x_column])
            working[y_name] = to_numeric_series(working[y_name])
            if error_column and error_column in working.columns:
                working[error_column] = to_numeric_series(working[error_column])
            subset_columns = [x_column, y_name] + ([error_column] if error_column and error_column in working.columns else [])
            working = working.dropna(subset=[column for column in subset_columns if column])
            if working.empty:
                continue
            working = working.sort_values(x_column)
            plot_y = working[y_name]
            if smoothing_window > 1:
                plot_y = plot_y.rolling(window=smoothing_window, min_periods=1).mean()
            color = palette[group_index % len(palette)]
            label = group_label if len(y_names) == 1 else f"{group_label} | {y_name}"
            if chart_type == "Line":
                ax.plot(working[x_column], plot_y, linewidth=2.0, marker="o", color=color, label=label)
            elif chart_type == "Scatter":
                ax.scatter(working[x_column], plot_y, s=38, color=color, edgecolor="#ffffff", linewidth=0.4, label=label)
            else:
                yerr = working[error_column] if error_column and error_column in working.columns else None
                ax.errorbar(working[x_column], plot_y, yerr=yerr, fmt="o-", linewidth=1.7, markersize=4.2, color=color, alpha=0.95, label=label)
        ax.grid(alpha=0.18)
        if log_x:
            ax.set_xscale("log")
        if log_y:
            ax.set_yscale("log")
        if separate_panels:
            ax.set_title(y_name.replace("_", " ").title())
            ax.set_ylabel(y_name.replace("_", " ").title())
        else:
            ax.legend(frameon=False)

    axes[-1].set_xlabel(x_column.replace("_", " ").title())
    if not separate_panels:
        axes[0].set_title(chart_type)
        axes[0].set_ylabel("Value")
    fig.tight_layout()
    return fig, warnings


@st.cache_data(show_spinner=False)
def load_catalog(
    summary_dir_str: str,
    processed_dir_str: str,
    confusion_dir_str: str,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    summary_dir = Path(summary_dir_str)
    processed_dir = Path(processed_dir_str)
    confusion_dir = Path(confusion_dir_str)
    confusion_index = build_confusion_index(confusion_dir)
    catalog_files = build_catalog_files(summary_dir)
    prediction_files = build_prediction_files(summary_dir)
    raw_table_files = build_raw_table_files(summary_dir, processed_dir)

    catalog_frames: list[pd.DataFrame] = []
    for source_name, path in catalog_files.items():
        if not path.exists():
            continue
        frame = normalize_columns(pd.read_csv(path), source_name)
        frame["source_table"] = source_name
        frame["user_z_threshold"] = frame["method_name"].apply(extract_user_z)
        frame["comparison_key"] = frame.apply(build_row_key, axis=1)
        frame["variant_label"] = frame.apply(build_variant_label, axis=1)
        frame["confusion_matrix_path"] = frame.apply(
            lambda row: confusion_index.get(expected_confusion_filename(row), ""),
            axis=1,
        )
        catalog_frames.append(frame)

    if catalog_frames:
        catalog = pd.concat(catalog_frames, ignore_index=True, sort=False)
        catalog["catalog_row_id"] = np.arange(len(catalog))
        catalog["variant_handle"] = catalog["variant_label"] + " | id=" + catalog["catalog_row_id"].astype(str)
    else:
        catalog = pd.DataFrame(
            columns=TEST_COLUMNS
            + [
                "source_table",
                "comparison_key",
                "variant_label",
                "confusion_matrix_path",
                "catalog_row_id",
                "variant_handle",
                "coverage",
                "user_z_threshold",
            ]
        )

    prediction_frames: list[pd.DataFrame] = []
    for source_name, path in prediction_files.items():
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        if "classification_depth" not in frame.columns:
            frame["classification_depth"] = np.nan
        frame["prediction_source"] = source_name
        frame["comparison_key"] = frame.apply(build_row_key, axis=1)
        frame["user_z_threshold"] = frame["method_name"].apply(extract_user_z)
        prediction_frames.append(frame)
    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True, sort=False)
    else:
        predictions = pd.DataFrame(
            columns=[
                "comparison_key",
                "method_name",
                "method_family",
                "mapping_type",
                "subset_group",
                "count_unit",
                "threshold",
                "classification_depth",
                "prediction",
                "notes",
                "user_z_threshold",
            ]
        )

    raw_tables = {
        name: pd.read_csv(path)
        for name, path in raw_table_files.items()
        if path.exists()
    }

    subject_vote_table = raw_tables.get("subject_vote_table", pd.DataFrame()).copy()
    if not subject_vote_table.empty:
        vote_context = subject_vote_table[subject_vote_table["table_type"].eq("full_votes")].copy()
        keep_columns = [
            "subject_id",
            "mapping_type",
            "true_label",
            "track_ratio",
            "vote_margin",
            "raw_total_votes",
            "track_votes",
            "cascade_votes",
            "skimming_votes",
            "mean_confidence_weight",
            "majority_vote_prediction",
            "confidence_weighted_prediction",
        ]
        vote_context = vote_context[[column for column in keep_columns if column in vote_context.columns]]
    else:
        vote_context = pd.DataFrame()

    return catalog, predictions, raw_tables, {"vote_context": vote_context}


def initialize_session_state(catalog: pd.DataFrame) -> None:
    ensure_state_dirs()
    saved_settings = load_json_file(SETTINGS_FILE, {})
    defaults = dict(THEME_DEFAULTS)
    defaults.update({key: saved_settings.get(key, value) for key, value in THEME_DEFAULTS.items()})
    defaults.update(
        {
            "selected_family": "All",
            "selected_mapping": "Any",
            "selected_subset": "Any",
            "selected_count_unit": "Any",
            "sort_metric": "balanced_accuracy",
            "global_search": "",
            "filter_clause_count": 0,
            "matrix_normalization": "Counts",
            "custom_formula": "0.5*balanced_accuracy + 0.3*f1 + 0.2*coverage",
            "selected_variant_handle": "",
            "active_main_view": HOME_VIEW,
            "saved_work_name_input": "",
            "preset_name_input": "",
            "main_view_picker": HOME_VIEW,
            "update_status": {},
        }
    )
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("view_history", [])
    st.session_state.setdefault("view_future", [])
    st.session_state.setdefault("pending_restore_state", None)
    st.session_state.setdefault("_update_check_signature", "")

    source_options = sorted(catalog["source_table"].dropna().unique().tolist())
    if "selected_sources" not in st.session_state:
        st.session_state["selected_sources"] = source_options
    else:
        cleaned = [source for source in st.session_state["selected_sources"] if source in source_options]
        st.session_state["selected_sources"] = cleaned or source_options


def persist_settings() -> None:
    payload = {key: st.session_state.get(key, THEME_DEFAULTS.get(key)) for key in PERSISTED_SETTING_KEYS}
    save_json_file(SETTINGS_FILE, payload)


def current_theme() -> dict[str, Any]:
    return {
        "mode": st.session_state.get("theme_mode", "Light"),
        "accent": st.session_state.get("accent_color", THEME_DEFAULTS["accent_color"]),
        "highlight": st.session_state.get("highlight_color", THEME_DEFAULTS["highlight_color"]),
        "surface": st.session_state.get("surface_tint", THEME_DEFAULTS["surface_tint"]),
        "compact": bool(st.session_state.get("compact_mode", False)),
    }


def inject_theme() -> None:
    theme = current_theme()
    light_mode = theme["mode"] == "Light"
    background = (
        f"radial-gradient(circle at top left, {hex_to_rgba(theme['highlight'], 0.08)}, transparent 34%), "
        f"linear-gradient(180deg, {theme['surface']} 0%, #f8fafc 100%)"
        if light_mode
        else f"radial-gradient(circle at top left, {hex_to_rgba(theme['highlight'], 0.18)}, transparent 36%), "
        "linear-gradient(180deg, #0f141a 0%, #14181d 100%)"
    )
    panel = "#fcfcfd" if light_mode else "#171d24"
    sidebar = "#e9edf2" if light_mode else "#11171e"
    border = hex_to_rgba(theme["accent"], 0.22) if light_mode else "#2b3746"
    text = "#17212b" if light_mode else "#edf2f7"
    muted = "#526070" if light_mode else "#9fb0c1"
    compact_padding = "0.5rem 0.7rem" if theme["compact"] else "0.75rem 0.9rem"
    compact_gap = "0.35rem" if theme["compact"] else "0.65rem"
    font_size = "0.88rem" if theme["compact"] else "0.96rem"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background: {background};
        }}

        header[data-testid="stHeader"] {{
            height: 0;
            background: transparent;
        }}

        div[data-testid="stToolbar"],
        div[data-testid="stDecoration"],
        #MainMenu,
        footer {{
            display: none !important;
        }}

        .block-container {{
            padding-top: 0.55rem;
            padding-bottom: 1.3rem;
            padding-left: clamp(1rem, 1.8vw, 1.75rem);
            padding-right: clamp(1rem, 1.8vw, 1.75rem);
            max-width: 1580px;
        }}

        [data-testid="stSidebar"] {{
            background: {sidebar};
            border-right: 1px solid {border};
            min-width: clamp(250px, 21vw, 320px) !important;
            max-width: clamp(250px, 21vw, 320px) !important;
        }}

        h1, h2, h3, h4 {{
            color: {text};
            font-family: "Avenir Next", "Segoe UI", "Trebuchet MS", sans-serif;
            font-weight: 650;
            letter-spacing: -0.02em;
        }}

        p, label, [data-testid="stMetricLabel"], [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {{
            color: {text};
            font-size: {font_size};
            font-family: "Avenir Next", "Segoe UI", "Trebuchet MS", sans-serif;
        }}

        [data-testid="stMetric"] {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 18px;
            padding: {compact_padding};
            box-shadow: 0 18px 40px {hex_to_rgba(theme["accent"], 0.08)};
        }}

        [data-testid="stMetricValue"] {{
            color: {text};
            font-family: "SF Mono", Menlo, Consolas, monospace;
        }}

        [data-testid="stDataFrame"],
        [data-testid="stImage"],
        [data-testid="stTable"] {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 20px;
            padding: 0.25rem;
            box-shadow: 0 14px 32px {hex_to_rgba(theme["accent"], 0.06)};
        }}

        [data-testid="stVerticalBlockBorderWrapper"],
        [data-testid="stExpander"] {{
            border-radius: 20px;
        }}

        [data-baseweb="tab-list"] {{
            gap: {compact_gap};
        }}

        [data-baseweb="tab"] {{
            background: {panel};
            border-radius: 999px;
            padding-top: 0.5rem;
            padding-bottom: 0.5rem;
            padding-left: 0.95rem;
            padding-right: 0.95rem;
            border: 1px solid {hex_to_rgba(theme["accent"], 0.14)};
        }}

        [data-baseweb="tab"][aria-selected="true"] {{
            background: linear-gradient(135deg, {hex_to_rgba(theme["accent"], 0.18)}, {hex_to_rgba(theme["highlight"], 0.16)});
            color: {text};
            border-bottom: 1px solid {hex_to_rgba(theme["accent"], 0.28)};
        }}

        button, .stDownloadButton button, [data-baseweb="select"] > div, [data-baseweb="input"] > div {{
            border-radius: 16px !important;
        }}

        button, .stDownloadButton button {{
            border: 1px solid {border} !important;
            min-height: 2.7rem;
            padding: 0.45rem 0.8rem !important;
            white-space: normal !important;
            line-height: 1.25 !important;
            text-align: center !important;
            box-shadow: 0 10px 24px {hex_to_rgba(theme["accent"], 0.06)};
        }}

        .stButton button[kind="primary"],
        .stDownloadButton button {{
            background: linear-gradient(135deg, {hex_to_rgba(theme["accent"], 0.18)}, {hex_to_rgba(theme["highlight"], 0.16)});
            color: {text};
        }}

        .stButton button p,
        .stDownloadButton button p {{
            margin: 0;
            white-space: normal !important;
        }}

        div[data-testid="stPopover"] button {{
            min-width: 2.6rem;
            font-weight: 700;
            letter-spacing: 0.08em;
        }}

        .neutrino-panel {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 20px;
            padding: 0.85rem 0.95rem;
            margin-bottom: 0.6rem;
            box-shadow: 0 16px 36px {hex_to_rgba(theme["accent"], 0.05)};
        }}

        .neutrino-hero {{
            background:
                linear-gradient(135deg, {hex_to_rgba(theme["accent"], 0.18)}, {hex_to_rgba(theme["highlight"], 0.12)}),
                {panel};
            border: 1px solid {hex_to_rgba(theme["accent"], 0.2)};
            border-radius: 24px;
            padding: 1rem 1.15rem;
            box-shadow: 0 22px 48px {hex_to_rgba(theme["accent"], 0.07)};
            margin-bottom: 0.8rem;
        }}

        .neutrino-eyebrow {{
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.74rem;
            font-weight: 700;
            color: {muted};
            margin-bottom: 0.35rem;
        }}

        .neutrino-title {{
            font-size: 1.55rem;
            font-weight: 700;
            color: {text};
            margin-bottom: 0.3rem;
            line-height: 1.15;
        }}

        .neutrino-subtitle {{
            color: {muted};
            line-height: 1.45;
            margin-bottom: 0.8rem;
        }}

        .neutrino-chip-row {{
            display: flex;
            flex-wrap: wrap;
            gap: 0.45rem;
            margin-top: 0.15rem;
        }}

        .neutrino-chip {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            background: {hex_to_rgba(theme["surface"], 0.58) if light_mode else hex_to_rgba("#11171e", 0.8)};
            border: 1px solid {hex_to_rgba(theme["accent"], 0.16)};
            border-radius: 999px;
            color: {text};
            font-size: 0.8rem;
            padding: 0.3rem 0.65rem;
        }}

        .neutrino-ribbon {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 22px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.8rem;
            box-shadow: 0 16px 34px {hex_to_rgba(theme["accent"], 0.05)};
        }}

        .neutrino-ribbon-group {{
            padding-right: 0.85rem;
            border-right: 1px solid {hex_to_rgba(theme["accent"], 0.12)};
            min-height: 100%;
        }}

        .neutrino-ribbon-group:last-child {{
            border-right: none;
            padding-right: 0;
        }}

        .neutrino-ribbon-label {{
            text-transform: uppercase;
            letter-spacing: 0.08em;
            font-size: 0.72rem;
            color: {muted};
            margin-bottom: 0.5rem;
            font-weight: 700;
        }}

        .neutrino-page-header {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 22px;
            padding: 0.95rem 1rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 16px 34px {hex_to_rgba(theme["accent"], 0.05)};
        }}

        .neutrino-page-title {{
            font-size: 1.28rem;
            font-weight: 700;
            color: {text};
            margin-bottom: 0.28rem;
        }}

        .neutrino-page-subtitle {{
            color: {muted};
            margin-bottom: 0.7rem;
            line-height: 1.42;
        }}

        .neutrino-status-bar {{
            background: {panel};
            border: 1px solid {border};
            border-radius: 18px;
            padding: 0.7rem 0.9rem;
            margin-top: 0.85rem;
            box-shadow: 0 14px 30px {hex_to_rgba(theme["accent"], 0.04)};
        }}

        .neutrino-status-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 0.6rem;
        }}

        .neutrino-status-item {{
            background: {hex_to_rgba(theme["surface"], 0.62) if light_mode else hex_to_rgba("#11171e", 0.9)};
            border: 1px solid {hex_to_rgba(theme["accent"], 0.1)};
            border-radius: 14px;
            padding: 0.55rem 0.7rem;
        }}

        .neutrino-status-label {{
            color: {muted};
            font-size: 0.73rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.18rem;
            font-weight: 700;
        }}

        .neutrino-status-value {{
            color: {text};
            font-size: 0.92rem;
            font-weight: 600;
        }}

        .neutrino-muted {{
            color: {muted};
            font-size: 0.86rem;
        }}

        @media (max-width: 1200px) {{
            .block-container {{
                max-width: 100%;
                padding-left: 1rem;
                padding-right: 1rem;
            }}

            .neutrino-title {{
                font-size: 1.95rem;
            }}

            .neutrino-page-title {{
                font-size: 1.18rem;
            }}

            button, .stDownloadButton button {{
                min-height: 2.5rem;
                padding: 0.42rem 0.72rem !important;
            }}

            [data-baseweb="tab-list"] {{
                overflow-x: auto;
                flex-wrap: nowrap;
                padding-bottom: 0.25rem;
            }}
        }}

        @media (max-width: 980px) {{
            [data-testid="stSidebar"] {{
                min-width: 240px !important;
                max-width: 240px !important;
            }}

            .block-container {{
                padding-left: 0.9rem;
                padding-right: 0.9rem;
                padding-bottom: 1rem;
            }}

            .neutrino-hero,
            .neutrino-page-header,
            .neutrino-status-bar,
            [data-testid="stMetric"],
            [data-testid="stDataFrame"],
            [data-testid="stImage"],
            [data-testid="stTable"] {{
                border-radius: 16px;
            }}

            .neutrino-title {{
                font-size: 1.72rem;
            }}

            .neutrino-subtitle,
            .neutrino-page-subtitle {{
                line-height: 1.35;
            }}

            div[data-testid="stMetricValue"] {{
                font-size: 1.45rem;
            }}
        }}

        @media (max-width: 768px) {{
            .block-container {{
                padding-top: 0.35rem;
                padding-left: 0.8rem;
                padding-right: 0.8rem;
                padding-bottom: 0.85rem;
            }}

            .neutrino-title {{
                font-size: 1.52rem;
            }}

            .neutrino-page-title {{
                font-size: 1.02rem;
            }}

            .neutrino-chip {{
                font-size: 0.74rem;
                padding: 0.24rem 0.5rem;
            }}

            button, .stDownloadButton button {{
                min-height: 2.25rem;
                font-size: 0.9rem;
                padding: 0.38rem 0.62rem !important;
            }}

            [data-baseweb="tab"] {{
                padding-left: 0.8rem;
                padding-right: 0.8rem;
            }}
        }}

        @media (max-width: 640px) {{
            p, label, [data-testid="stMetricLabel"], [data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"] {{
                font-size: 0.9rem;
            }}

            .neutrino-title {{
                font-size: 1.38rem;
            }}

            .neutrino-eyebrow,
            .neutrino-ribbon-label,
            .neutrino-status-label {{
                font-size: 0.68rem;
            }}

            div[data-testid="stMetricValue"] {{
                font-size: 1.25rem;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def inject_keyboard_shortcuts() -> None:
    html(
        """
        <script>
        const doc = window.parent.document;
        if (!doc.__neutrinoShortcutsBound) {
          doc.__neutrinoShortcutsBound = true;
          doc.addEventListener("keydown", (event) => {
            const activeTag = doc.activeElement?.tagName || "";
            if ((activeTag === "INPUT" || activeTag === "TEXTAREA") && event.key !== "Escape") {
              if (event.key === "Escape") {
                doc.activeElement.blur();
              }
              return;
            }
            if (event.key === "/") {
              event.preventDefault();
              const target = [...doc.querySelectorAll("input")].find((el) => el.getAttribute("aria-label") === "Method search");
              if (target) target.focus();
              return;
            }
            const keyMap = {
              g: "Test Explorer",
              c: "Compare",
              w: "Sweeps",
              i: "Inspectors",
              l: "Gold Medal Lab",
              v: "Graph Studio",
              n: "Consensus Lab",
              t: "Table Lab",
              e: "Settings & Exports"
            };
            const label = keyMap[event.key.toLowerCase()];
            if (!label) return;
            const tab = [...doc.querySelectorAll('button[role="tab"]')].find((button) => button.textContent.trim() === label);
            if (tab) {
              event.preventDefault();
              tab.click();
              return;
            }
            const radioLabel = [...doc.querySelectorAll('label')].find((node) => node.textContent.trim() === label);
            if (radioLabel) {
              event.preventDefault();
              radioLabel.click();
            }
          });
        }
        </script>
        """,
        height=0,
    )


def capture_control_state() -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key, value in st.session_state.items():
        if key in PERSISTED_SETTING_KEYS or key.startswith("filter_") or key.startswith("selected_"):
            payload[key] = value
        if key in {
            "sort_metric",
            "global_search",
            "matrix_normalization",
            "custom_formula",
            "selected_sources",
            "selected_variant_handle",
            "active_main_view",
        }:
            payload[key] = value
    return payload


def apply_saved_state(payload: dict[str, Any]) -> None:
    for key, value in payload.items():
        st.session_state[key] = value


def queue_state_restore(payload: dict[str, Any]) -> None:
    st.session_state["pending_restore_state"] = dict(payload)


def apply_pending_restore_state() -> None:
    pending_restore = st.session_state.pop("pending_restore_state", None)
    if not isinstance(pending_restore, dict):
        return
    apply_saved_state(pending_restore)


def load_presets() -> dict[str, Any]:
    raw = load_json_file(PRESETS_FILE, {})
    normalized: dict[str, Any] = {}
    if not isinstance(raw, dict):
        return normalized
    for name, value in raw.items():
        if not isinstance(name, str):
            continue
        if isinstance(value, dict) and isinstance(value.get("state"), dict):
            normalized[name] = {
                "state": value["state"],
                "saved_at": value.get("saved_at"),
            }
        elif isinstance(value, dict):
            normalized[name] = {
                "state": value,
                "saved_at": None,
            }
    return normalized


def save_presets(presets: dict[str, Any]) -> None:
    save_json_file(PRESETS_FILE, presets)


def save_named_work(name: str) -> str:
    clean_name = name.strip() or datetime.now().strftime("work_%Y%m%d_%H%M%S")
    presets = load_presets()
    presets[clean_name] = {
        "state": capture_control_state(),
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    save_presets(presets)
    return clean_name


def sorted_saved_work_items(limit: int | None = None) -> list[tuple[str, dict[str, Any]]]:
    items = list(load_presets().items())
    items.sort(
        key=lambda item: (
            str(item[1].get("saved_at") or ""),
            item[0].lower(),
        ),
        reverse=True,
    )
    if limit is not None:
        return items[:limit]
    return items


def run_workspace_analysis(workspace: DatasetWorkspace) -> None:
    with st.spinner(f"Running analysis for dataset {workspace.label}..."):
        run_analysis_for_workspace(workspace)
        load_catalog.clear()
    st.success(f"Finished analysis for dataset {workspace.label}.")
    st.rerun()


def render_page_header(title: str, subtitle: str, chips: list[str] | None = None) -> None:
    chip_markup = ""
    if chips:
        chip_markup = "<div class='neutrino-chip-row'>" + "".join(
            f"<span class='neutrino-chip'>{html_escape(chip)}</span>" for chip in chips if chip
        ) + "</div>"
    st.markdown(
        (
            "<div class='neutrino-page-header'>"
            f"<div class='neutrino-page-title'>{html_escape(title)}</div>"
            f"<div class='neutrino-page-subtitle'>{html_escape(subtitle)}</div>"
            f"{chip_markup}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def render_app_banner(catalog: pd.DataFrame, predictions: pd.DataFrame) -> None:
    workspace = resolve_current_workspace()
    selected_key = st.session_state.get("selected_dataset_key", "")
    active_view = st.session_state.get("active_main_view", HOME_VIEW)
    active_meta = VIEW_METADATA.get(active_view, VIEW_METADATA[HOME_VIEW])
    if workspace is None:
        dataset_label = "No dataset selected"
        dataset_origin = "Upload or open a saved dataset to begin."
        raw_count = 0
        summary_count = 0
    else:
        dataset_label = workspace.label
        dataset_origin = f"{workspace_origin_label(selected_key)} workspace"
        raw_count, summary_count = dataset_status(workspace)

    filtered_catalog = filter_dataframe(catalog) if not catalog.empty else pd.DataFrame()
    chips = [
        f"View: {active_view}",
        f"Dataset: {dataset_label}",
        f"Matching tests: {len(filtered_catalog):,}",
        f"Predictions: {len(predictions):,}",
        f"Raw files: {raw_count}",
        f"Summary tables: {summary_count}",
    ]
    recent_save = sorted_saved_work_items(limit=1)
    if recent_save and recent_save[0][1].get("saved_at"):
        chips.append(f"Latest saved work: {recent_save[0][0]}")

    left_col, right_col = st.columns([1.55, 0.9], gap="large")
    with left_col:
        st.markdown(
            (
                "<div class='neutrino-hero'>"
                "<div class='neutrino-eyebrow'>Neutrino Test Lab Workspace</div>"
                f"<div class='neutrino-title'>{html_escape(dataset_label)}</div>"
                f"<div class='neutrino-subtitle'>{html_escape(active_meta['subtitle'])} "
                f"Current source: {html_escape(dataset_origin)}</div>"
                "<div class='neutrino-chip-row'>"
                + "".join(f"<span class='neutrino-chip'>{html_escape(chip)}</span>" for chip in chips[:4])
                + "</div></div>"
            ),
            unsafe_allow_html=True,
        )
    with right_col:
        metric_cols_top = st.columns(2, gap="small")
        with metric_cols_top[0]:
            st.metric("Current View", VIEW_SHORT_LABELS.get(active_view, active_view))
        with metric_cols_top[1]:
            st.metric("Saved Work", len(load_presets()))
        metric_cols_bottom = st.columns(2, gap="small")
        with metric_cols_bottom[0]:
            st.metric("Slice Matches", f"{len(filtered_catalog):,}")
        with metric_cols_bottom[1]:
            st.metric("Exports", len(load_json_file(EXPORT_LOG_FILE, [])))

    update_status = st.session_state.get("update_status", {})
    if update_status.get("update_available"):
        latest_version = str(update_status.get("latest_version") or "")
        st.warning(
            f"Update available: `{APP_VERSION}` -> `{latest_version}` for {update_status.get('platform_label', current_platform_label())}. "
            "Open `Settings & Exports` to download or install it."
        )


def render_workspace_ribbon(catalog: pd.DataFrame) -> None:
    workspace = resolve_current_workspace()
    recent_items = sorted_saved_work_items(limit=8)
    recent_names = ["(select)"] + [name for name, _ in recent_items]

    st.markdown("<div class='neutrino-page-header'><div class='neutrino-page-title'>Quick Actions</div><div class='neutrino-page-subtitle'>Use these controls like an office ribbon: file tasks on the left, navigation in the middle, workspace operations on the right.</div></div>", unsafe_allow_html=True)
    group_cols = st.columns([1.05, 1.3, 1.0, 0.7], gap="large")

    with group_cols[0]:
        st.markdown("<div class='neutrino-ribbon-label'>File</div>", unsafe_allow_html=True)
        st.selectbox("Recent saved work", options=recent_names, key="ribbon_saved_choice")
        file_cols = st.columns(2, gap="small")
        with file_cols[0]:
            if st.button("Open", key="ribbon_open_saved", use_container_width=True):
                selected = st.session_state.get("ribbon_saved_choice", "(select)")
                presets = load_presets()
                if selected in presets:
                    queue_state_restore(presets[selected]["state"])
                    st.rerun()
        with file_cols[1]:
            if st.button("Settings", key="ribbon_open_settings", use_container_width=True):
                set_active_main_view("Settings & Exports")
                st.session_state["main_view_picker"] = "Settings & Exports"
                st.rerun()

    with group_cols[1]:
        st.markdown("<div class='neutrino-ribbon-label'>Navigate</div>", unsafe_allow_html=True)
        nav_rows = [
            ("Explorer", "Test Explorer"),
            ("Compare", "Compare"),
            ("Sweeps", "Sweeps"),
            ("Graphs", "Graph Studio"),
            ("Inspect", "Inspectors"),
            ("Tables", "Table Lab"),
        ]
        nav_cols = st.columns(2, gap="small")
        for index, (label, target_view) in enumerate(nav_rows):
            with nav_cols[index % 2]:
                if st.button(label, key=f"ribbon_nav_{slugify(target_view)}", use_container_width=True):
                    set_active_main_view(target_view)
                    st.session_state["main_view_picker"] = target_view
                    st.rerun()

    with group_cols[2]:
        st.markdown("<div class='neutrino-ribbon-label'>Workspace</div>", unsafe_allow_html=True)
        if workspace is None:
            st.info("Open or upload a dataset to enable workspace actions.")
        else:
            st.caption(f"Dataset: `{workspace.label}`")
            st.caption(f"Origin: `{workspace_origin_label(workspace.key)}`")
            if st.button("Run Analysis", key="ribbon_run_analysis", use_container_width=True):
                run_workspace_analysis(workspace)
            if st.button("Reset to Home View", key="ribbon_reset_home", use_container_width=True):
                history = st.session_state.get("view_history", [])
                history.append(capture_navigation_snapshot())
                st.session_state["view_history"] = history[-NAVIGATION_HISTORY_LIMIT:]
                st.session_state["view_future"] = []
                queue_state_restore(build_home_state(catalog))
                st.rerun()

    with group_cols[3]:
        st.markdown("<div class='neutrino-ribbon-label'>Help</div>", unsafe_allow_html=True)
        with st.popover("Quick Guide", use_container_width=True):
            st.markdown("**How to use the workspace**")
            st.markdown("1. Upload or select a dataset in `Settings & Exports`.")
            st.markdown("2. Save useful filter setups with `Save Work` so you can return later.")
            st.markdown("3. Use `Compare`, `Sweeps`, and `Graph Studio` when you want to move from inspection into exploration.")
            st.markdown("4. Use `Table Lab` and `Batch Export` when you need handoff-ready outputs.")
            st.caption("Shortcuts: `/` search, `g` explorer, `c` compare, `w` sweeps, `v` graphs, `e` exports.")
        st.caption("Common actions stay here instead of hiding in the sidebar.")


def render_status_bar(catalog: pd.DataFrame, predictions: pd.DataFrame, active_view: str) -> None:
    workspace = resolve_current_workspace()
    filtered_count = len(filter_dataframe(catalog)) if not catalog.empty else 0
    selected_key = st.session_state.get("selected_dataset_key", "")
    status_items = [
        ("View", VIEW_SHORT_LABELS.get(active_view, active_view)),
        ("Dataset", workspace.label if workspace is not None else "None selected"),
        ("Workspace Type", workspace_origin_label(selected_key) if workspace is not None else "None"),
        ("Matching Tests", f"{filtered_count:,}"),
        ("Predictions", f"{len(predictions):,}"),
        ("Layout", st.session_state.get("layout_mode", "Split")),
    ]
    html_items = "".join(
        (
            "<div class='neutrino-status-item'>"
            f"<div class='neutrino-status-label'>{html_escape(label)}</div>"
            f"<div class='neutrino-status-value'>{html_escape(value)}</div>"
            "</div>"
        )
        for label, value in status_items
    )
    st.markdown(
        f"<div class='neutrino-status-bar'><div class='neutrino-status-grid'>{html_items}</div></div>",
        unsafe_allow_html=True,
    )


def capture_navigation_snapshot() -> dict[str, Any]:
    snapshot = capture_control_state()
    snapshot["active_main_view"] = st.session_state.get("active_main_view", HOME_VIEW)
    return snapshot


def set_active_main_view(view_name: str, *, push_history: bool = True) -> None:
    current_view = st.session_state.get("active_main_view", HOME_VIEW)
    if view_name not in MAIN_VIEW_OPTIONS:
        view_name = HOME_VIEW
    if push_history and current_view != view_name:
        history = st.session_state.get("view_history", [])
        history.append(capture_navigation_snapshot())
        st.session_state["view_history"] = history[-NAVIGATION_HISTORY_LIMIT:]
        st.session_state["view_future"] = []
    st.session_state["active_main_view"] = view_name


def navigate_back() -> bool:
    history = st.session_state.get("view_history", [])
    if not history:
        return False
    current = capture_navigation_snapshot()
    target = history.pop()
    future = st.session_state.get("view_future", [])
    future.append(current)
    st.session_state["view_history"] = history
    st.session_state["view_future"] = future[-NAVIGATION_HISTORY_LIMIT:]
    queue_state_restore(target)
    return True


def navigate_forward() -> bool:
    future = st.session_state.get("view_future", [])
    if not future:
        return False
    current = capture_navigation_snapshot()
    target = future.pop()
    history = st.session_state.get("view_history", [])
    history.append(current)
    st.session_state["view_history"] = history[-NAVIGATION_HISTORY_LIMIT:]
    st.session_state["view_future"] = future
    queue_state_restore(target)
    return True


def build_home_state(catalog: pd.DataFrame) -> dict[str, Any]:
    source_options = sorted(catalog["source_table"].dropna().unique().tolist()) if "source_table" in catalog.columns else []
    payload = capture_navigation_snapshot()
    payload.update(
        {
            "selected_family": "All",
            "selected_mapping": "Any",
            "selected_subset": "Any",
            "selected_count_unit": "Any",
            "sort_metric": "balanced_accuracy",
            "global_search": "",
            "filter_clause_count": 0,
            "matrix_normalization": "Counts",
            "selected_variant_handle": "",
            "selected_sources": source_options,
            "active_main_view": HOME_VIEW,
        }
    )
    payload.pop("selected_threshold", None)
    payload.pop("selected_depth", None)
    payload.pop("selected_user_z", None)
    return payload


def load_annotations() -> dict[str, str]:
    return load_json_file(ANNOTATIONS_FILE, {})


def save_annotation(annotation_key: str, body: str) -> None:
    annotations = load_annotations()
    annotations[annotation_key] = body
    save_json_file(ANNOTATIONS_FILE, annotations)


def resolve_export_dir() -> Path:
    raw_value = st.session_state.get("export_folder", str(DEFAULT_EXPORT_DIR))
    export_dir = Path(raw_value).expanduser()
    export_dir.mkdir(parents=True, exist_ok=True)
    return export_dir


def append_export_log(export_path: Path, description: str) -> None:
    log_entries = load_json_file(EXPORT_LOG_FILE, [])
    log_entries = [entry for entry in log_entries if isinstance(entry, dict)]
    log_entries.insert(
        0,
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "path": str(export_path),
            "description": description,
        },
    )
    save_json_file(EXPORT_LOG_FILE, log_entries[:40])


def write_export_bytes(filename: str, data: bytes, description: str, subfolder: str = "") -> Path:
    export_dir = resolve_export_dir()
    target_dir = export_dir / subfolder if subfolder else export_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    target_path.write_bytes(data)
    append_export_log(target_path, description)
    return target_path


def write_export_text(filename: str, text: str, description: str, subfolder: str = "") -> Path:
    export_dir = resolve_export_dir()
    target_dir = export_dir / subfolder if subfolder else export_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / filename
    target_path.write_text(text, encoding="utf-8")
    append_export_log(target_path, description)
    return target_path


def filter_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    working = df.copy()
    selected_sources = st.session_state.get("selected_sources", [])
    if "source_table" in working.columns and selected_sources:
        working = working[working["source_table"].isin(selected_sources)]

    selected_family = st.session_state.get("selected_family", "All")
    if selected_family != "All" and "method_family" in working.columns:
        working = working[working["method_family"].astype(str).eq(selected_family)]

    search_value = st.session_state.get("global_search", "").strip()
    if search_value:
        mask = pd.Series(False, index=working.index)
        for column in ["method_name", "notes", "method_family", "source_table"]:
            if column in working.columns:
                mask = mask | working[column].astype(str).str.contains(search_value, case=False, na=False)
        working = working[mask]

    if "mapping_type" in working.columns:
        selected_mapping = st.session_state.get("selected_mapping", "Any")
        if selected_mapping != "Any":
            working = working[working["mapping_type"].astype(str).eq(selected_mapping)]

    if "subset_group" in working.columns:
        selected_subset = st.session_state.get("selected_subset", "Any")
        if selected_subset != "Any":
            working = working[working["subset_group"].astype(str).eq(selected_subset)]

    if "count_unit" in working.columns:
        selected_count_unit = st.session_state.get("selected_count_unit", "Any")
        if selected_count_unit != "Any":
            working = working[working["count_unit"].astype(str).eq(selected_count_unit)]

    if "threshold" in working.columns and "selected_threshold" in st.session_state and pd.notna(st.session_state["selected_threshold"]):
        target = float(st.session_state["selected_threshold"])
        working = working[working["threshold"].isna() | np.isclose(to_numeric_series(working["threshold"]), target, atol=1e-9)]

    if "classification_depth" in working.columns and "selected_depth" in st.session_state and pd.notna(st.session_state["selected_depth"]):
        target_depth = int(st.session_state["selected_depth"])
        depths = pd.to_numeric(working["classification_depth"], errors="coerce")
        working = working[depths.isna() | depths.astype("Int64").eq(target_depth)]

    if "user_z_threshold" in working.columns and "selected_user_z" in st.session_state and pd.notna(st.session_state["selected_user_z"]):
        target_z = float(st.session_state["selected_user_z"])
        z_values = pd.to_numeric(working["user_z_threshold"], errors="coerce")
        working = working[z_values.isna() | np.isclose(z_values, target_z, atol=1e-9)]

    clause_count = int(st.session_state.get("filter_clause_count", 0))
    for index in range(clause_count):
        column = st.session_state.get(f"filter_col_{index}", "(none)")
        operator = st.session_state.get(f"filter_op_{index}", "=")
        if column in {"", "(none)"} or column not in working.columns:
            continue
        series = working[column]
        if operator == "contains":
            value = st.session_state.get(f"filter_text_{index}", "").strip()
            if value:
                working = working[series.astype(str).str.contains(value, case=False, na=False)]
        elif operator == "=":
            value = st.session_state.get(f"filter_choice_{index}", "(all)")
            if value not in {"", "(all)"}:
                if pd.api.types.is_numeric_dtype(series) or column in NUMERIC_METRICS:
                    working = working[np.isclose(to_numeric_series(series), float(value), atol=1e-9)]
                else:
                    working = working[series.astype(str).eq(str(value))]
        elif operator in {">=", "<="}:
            raw_value = st.session_state.get(f"filter_number_{index}", None)
            if raw_value is not None:
                numeric = to_numeric_series(series)
                if operator == ">=":
                    working = working[numeric >= float(raw_value)]
                else:
                    working = working[numeric <= float(raw_value)]

    sort_metric = st.session_state.get("sort_metric", "balanced_accuracy")
    if sort_metric in working.columns:
        working = working.sort_values(sort_metric, ascending=False, na_position="last")
    return working


def filter_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    working = predictions.copy()
    selected_family = st.session_state.get("selected_family", "All")
    if selected_family != "All":
        working = working[working["method_family"].astype(str).eq(selected_family)]

    selected_mapping = st.session_state.get("selected_mapping", "Any")
    if selected_mapping != "Any":
        working = working[working["mapping_type"].astype(str).eq(selected_mapping)]

    selected_subset = st.session_state.get("selected_subset", "Any")
    if selected_subset != "Any":
        working = working[working["subset_group"].astype(str).eq(selected_subset)]

    selected_count_unit = st.session_state.get("selected_count_unit", "Any")
    if selected_count_unit != "Any":
        working = working[working["count_unit"].astype(str).eq(selected_count_unit)]

    search_value = st.session_state.get("global_search", "").strip()
    if search_value:
        mask = (
            working["method_name"].astype(str).str.contains(search_value, case=False, na=False)
            | working["method_family"].astype(str).str.contains(search_value, case=False, na=False)
            | working["notes"].astype(str).str.contains(search_value, case=False, na=False)
        )
        working = working[mask]

    if "selected_threshold" in st.session_state and pd.notna(st.session_state["selected_threshold"]):
        working = working[
            np.isclose(to_numeric_series(working["threshold"]), float(st.session_state["selected_threshold"]), atol=1e-9)
            | working["threshold"].isna()
        ]
    if "selected_depth" in st.session_state and pd.notna(st.session_state["selected_depth"]):
        depths = to_numeric_series(working["classification_depth"])
        working = working[depths.isna() | depths.astype("Int64").eq(int(st.session_state["selected_depth"]))]
    if "selected_user_z" in st.session_state and pd.notna(st.session_state["selected_user_z"]):
        z_values = pd.to_numeric(working["user_z_threshold"], errors="coerce")
        working = working[z_values.isna() | np.isclose(z_values, float(st.session_state["selected_user_z"]), atol=1e-9)]
    return working


def render_filter_builder(df: pd.DataFrame) -> None:
    st.slider("Filter clauses", min_value=0, max_value=4, key="filter_clause_count")
    columns = ["(none)"] + [column for column in FILTERABLE_COLUMNS if column in df.columns]
    for index in range(int(st.session_state.get("filter_clause_count", 0))):
        row_columns = st.columns([1.2, 0.8, 1.2])
        with row_columns[0]:
            st.selectbox("Column", options=columns, key=f"filter_col_{index}", label_visibility="collapsed")
        selected_column = st.session_state.get(f"filter_col_{index}", "(none)")
        numeric_column = selected_column in df.columns and (
            pd.api.types.is_numeric_dtype(df[selected_column]) or selected_column in NUMERIC_METRICS
        )
        with row_columns[1]:
            operators = ["=", "contains"] if not numeric_column else ["=", ">=", "<="]
            st.selectbox("Op", options=operators, key=f"filter_op_{index}", label_visibility="collapsed")
        with row_columns[2]:
            operator = st.session_state.get(f"filter_op_{index}", "=")
            if selected_column in {"", "(none)"} or selected_column not in df.columns:
                st.text_input("Value", key=f"filter_text_{index}", label_visibility="collapsed", disabled=True)
            elif operator == "contains":
                st.text_input("Value", key=f"filter_text_{index}", label_visibility="collapsed")
            elif numeric_column and operator in {"=", ">=", "<="}:
                numeric = to_numeric_series(df[selected_column]).dropna()
                default_value = float(numeric.median()) if not numeric.empty else 0.0
                st.number_input("Value", key=f"filter_number_{index}", value=default_value, label_visibility="collapsed")
            else:
                options = ["(all)"] + sorted(df[selected_column].dropna().astype(str).unique().tolist())
                st.selectbox("Value", options=options, key=f"filter_choice_{index}", label_visibility="collapsed")


def resolve_selected_row(working: pd.DataFrame) -> pd.Series:
    handles = working["variant_handle"].tolist()
    if not handles:
        raise ValueError("No rows available to select.")
    current_handle = st.session_state.get("selected_variant_handle", "")
    if current_handle not in handles:
        st.session_state["selected_variant_handle"] = handles[0]
    selected_handle = st.selectbox("Exact test variant", options=handles, key="selected_variant_handle")
    return working.loc[working["variant_handle"].eq(selected_handle)].iloc[0]


def render_metric_strip(selected_row: pd.Series) -> None:
    metric_columns = st.columns(6)
    metrics = [
        ("Accuracy", "accuracy", "{:.1%}"),
        ("Balanced", "balanced_accuracy", "{:.1%}"),
        ("F1", "f1", "{:.3f}"),
        ("Counted", "subjects_counted", "{:.0f}"),
        ("Skipped", "subjects_skipped", "{:.0f}"),
        ("Coverage", "coverage", "{:.1%}"),
    ]
    for container, (label, column, fmt) in zip(metric_columns, metrics, strict=False):
        value = selected_row.get(column)
        with container:
            if pd.notna(value):
                st.metric(label, fmt.format(float(value)))
            else:
                st.metric(label, "n/a")


def render_class_balance_warning(selected_row: pd.Series) -> None:
    tp = float(selected_row.get("TP", 0) or 0)
    fn = float(selected_row.get("FN", 0) or 0)
    fp = float(selected_row.get("FP", 0) or 0)
    tn = float(selected_row.get("TN", 0) or 0)
    total = tp + fn + fp + tn
    if total <= 0:
        return
    track_count = tp + fn
    cascade_count = fp + tn
    minority_share = min(track_count, cascade_count) / total if total else 0
    if minority_share < 0.3:
        st.warning(
            f"Class balance warning: track={track_count:.0f}, cascade={cascade_count:.0f}. "
            "Headline accuracy may overstate performance on the minority class."
        )
    else:
        st.caption(f"Class balance: track={track_count:.0f}, cascade={cascade_count:.0f}.")


def render_layout_blocks(left_fn, right_fn, key_prefix: str) -> None:
    layout_mode = st.session_state.get("layout_mode", "Split")
    if layout_mode == "Stacked":
        left_fn()
        right_fn()
    elif layout_mode == "Focus":
        pane = st.radio("Focus pane", options=["Details", "Visuals"], horizontal=True, key=f"{key_prefix}_focus")
        if pane == "Details":
            left_fn()
        else:
            right_fn()
    else:
        left_col, right_col = st.columns([1.0, 1.15], gap="large")
        with left_col:
            left_fn()
        with right_col:
            right_fn()


def render_annotation_editor(annotation_key: str, title: str) -> None:
    annotations = load_annotations()
    st.subheader(title)
    st.text_area(
        "Notes",
        value=annotations.get(annotation_key, ""),
        key=f"annotation_body_{annotation_key}",
        height=120,
        placeholder="Add interpretation notes, caveats, or follow-up ideas...",
    )
    if st.button("Save note", key=f"save_annotation_{annotation_key}"):
        save_annotation(annotation_key, st.session_state.get(f"annotation_body_{annotation_key}", ""))
        st.success("Note saved.")


def render_workspace_controls() -> None:
    workspaces = load_dataset_workspaces()
    built_in_keys = sorted(built_in_workspace_keys(), key=lambda key: workspaces[key].label.lower())
    uploaded_keys = [key for key in custom_dataset_keys() if key in workspaces]
    st.markdown("**Dataset Library**")
    st.caption("Saved uploads stay on this machine so people can close the app and come back to the same workspace later.")
    if uploaded_keys:
        current_key = st.session_state.get("selected_dataset_key", "")
        if current_key not in uploaded_keys and current_key not in built_in_keys:
            st.session_state["selected_dataset_key"] = uploaded_keys[0]
        st.selectbox(
            "Saved uploads",
            options=uploaded_keys,
            key="selected_dataset_key",
            format_func=lambda key: workspaces[key].label,
        )
    else:
        st.info("No saved uploads yet. Upload a dataset below and it will stay available the next time you open the app.")

    with st.expander("Upload dataset", expanded=not uploaded_keys):
        st.text_input("New dataset name", key="upload_dataset_name", placeholder="My 4.0 dataset")
        uploaded_files = st.file_uploader(
            "Upload raw files",
            type=["csv", "xlsx", "xls"],
            accept_multiple_files=True,
            key="dataset_upload_files",
        )
        if st.button("Save uploaded dataset", key="save_uploaded_dataset", use_container_width=True):
            upload_name = st.session_state.get("upload_dataset_name", "").strip()
            if not upload_name:
                st.warning("Enter a dataset name first.")
            elif not uploaded_files:
                st.warning("Upload at least one raw file first.")
            else:
                saved_workspace = save_uploaded_dataset(upload_name, uploaded_files)
                st.session_state["selected_dataset_key"] = saved_workspace.key
                load_catalog.clear()
                st.success(f"Saved dataset `{saved_workspace.label}`.")
                st.rerun()

    if built_in_keys:
        with st.expander("Sample datasets", expanded=False):
            sample_default = st.session_state["selected_dataset_key"] if st.session_state.get("selected_dataset_key") in built_in_keys else built_in_keys[0]
            sample_choice = st.selectbox(
                "Open a sample workspace",
                options=built_in_keys,
                index=built_in_keys.index(sample_default),
                format_func=lambda key: f"Sample {workspaces[key].label}",
                key="sample_dataset_choice",
            )
            if st.button("Use sample dataset", key="use_sample_dataset", use_container_width=True):
                st.session_state["selected_dataset_key"] = sample_choice
                st.rerun()

    selected_key = st.session_state.get("selected_dataset_key", "")
    workspace = workspaces.get(selected_key)
    if workspace is None:
        st.caption("Choose a saved upload or load a sample dataset to begin.")
    else:
        raw_count, summary_count = dataset_status(workspace)
        st.caption(f"Type: `{workspace_origin_label(selected_key)}`")
        st.caption(f"Raw folder: `{workspace.raw_dir}`")
        st.caption(f"Processed: `{workspace.processed_dir}`")
        st.caption(f"Outputs: `{workspace.outputs_root}`")
        st.caption(f"Files: raw={raw_count}, summary tables={summary_count}")
        action_cols = st.columns(2 if selected_key not in built_in_workspace_keys() else 1)
        with action_cols[0]:
            if st.button("Run analysis for selected dataset", key="run_selected_dataset", use_container_width=True):
                run_workspace_analysis(workspace)
        if selected_key not in built_in_workspace_keys():
            with action_cols[1]:
                if st.button("Delete saved upload", key="delete_saved_dataset", use_container_width=True):
                    delete_uploaded_dataset(selected_key)
                    st.session_state["selected_dataset_key"] = choose_default_dataset_key("")
                    load_catalog.clear()
                    st.success(f"Deleted saved upload `{workspace.label}`.")
                    st.rerun()

    st.divider()
    st.selectbox("Theme", options=["Light", "Dark"], key="theme_mode")
    color_cols = st.columns(2)
    with color_cols[0]:
        st.color_picker("Accent", key="accent_color")
    with color_cols[1]:
        st.color_picker("Highlight", key="highlight_color")
    st.color_picker("Surface tint", key="surface_tint")
    st.toggle("Compact mode", key="compact_mode")
    st.selectbox("Layout mode", options=["Split", "Stacked", "Focus"], key="layout_mode")
    st.text_input("Export folder", key="export_folder")
    if st.button("Create export folder", key="ensure_export_dir", use_container_width=True):
        path = resolve_export_dir()
        st.success(f"Ready: {path}")

    st.divider()
    render_beta_update_panel()


def render_workspace_popover() -> None:
    toolbar_left, toolbar_right = st.columns([1.0, 0.16])
    with toolbar_left:
        st.caption("Use the ribbon for common actions, the sidebar for filtering, and saved work to preserve exactly where you left off.")
    with toolbar_right:
        with st.popover("Guide", use_container_width=True):
            st.markdown("**Workspace Guide**")
            st.caption("Appearance, layout, uploads, and exports live in `Settings & Exports`.")
            st.caption("`Test Explorer` is the default home screen for inspecting the active result row.")
            st.caption("Use `Save Work` when a filter setup or comparison state is worth keeping.")
            selected_key = st.session_state.get("selected_dataset_key", THEME_DEFAULTS["selected_dataset_key"])
            workspace = load_dataset_workspaces().get(selected_key)
            if workspace is not None:
                st.markdown(f"Dataset: `{workspace.label}`")
                st.markdown(f"Source: `{workspace_origin_label(selected_key)}`")
            else:
                st.markdown("Dataset: `none selected`")
            st.markdown(f"App version: `{APP_VERSION}`")
            st.markdown(f"Theme: `{st.session_state.get('theme_mode', 'Light')}`")
            st.markdown(f"Layout: `{st.session_state.get('layout_mode', 'Split')}`")
            st.markdown(f"Compact mode: `{'On' if st.session_state.get('compact_mode', False) else 'Off'}`")
            st.markdown(f"Export folder: `{st.session_state.get('export_folder', str(DEFAULT_EXPORT_DIR))}`")


def render_main_navigation(catalog: pd.DataFrame) -> str:
    action_cols = st.columns([0.12, 0.12, 0.12, 0.34, 0.3], gap="small")
    with action_cols[0]:
        if st.button("Back", key="nav_back", use_container_width=True, disabled=not bool(st.session_state.get("view_history"))):
            if navigate_back():
                st.rerun()
    with action_cols[1]:
        if st.button("Forward", key="nav_forward", use_container_width=True, disabled=not bool(st.session_state.get("view_future"))):
            if navigate_forward():
                st.rerun()
    with action_cols[2]:
        if st.button("Home", key="nav_home", use_container_width=True):
            history = st.session_state.get("view_history", [])
            history.append(capture_navigation_snapshot())
            st.session_state["view_history"] = history[-NAVIGATION_HISTORY_LIMIT:]
            st.session_state["view_future"] = []
            queue_state_restore(build_home_state(catalog))
            st.rerun()
    with action_cols[3]:
        st.caption("Back/forward tracks where you were working. Home resets the current workspace view to the main explorer.")
    with action_cols[4]:
        st.text_input("Work name", key="saved_work_name_input", placeholder="my threshold pass")
    save_cols = st.columns([0.82, 0.18], gap="small")
    with save_cols[1]:
        if st.button("Save Work", key="quick_save_work", use_container_width=True):
            saved_name = save_named_work(st.session_state.get("saved_work_name_input", ""))
            st.success(f"Saved work locally as `{saved_name}`.")

    current_view = st.session_state.get("active_main_view", HOME_VIEW)
    if current_view not in MAIN_VIEW_OPTIONS:
        current_view = HOME_VIEW
        st.session_state["active_main_view"] = current_view
    if st.session_state.get("main_view_picker") != current_view:
        st.session_state["main_view_picker"] = current_view
    selected_view = st.radio(
        "Workspace views",
        options=MAIN_VIEW_OPTIONS,
        key="main_view_picker",
        horizontal=True,
        label_visibility="collapsed",
    )
    if selected_view != current_view:
        set_active_main_view(selected_view)
    return st.session_state.get("active_main_view", HOME_VIEW)


def resolve_matrix_asset(selected_row: pd.Series, matrix_mode: str) -> tuple[str, bytes, plt.Figure | None, bool]:
    image_path = str(selected_row.get("confusion_matrix_path", "") or "").strip()
    if image_path and Path(image_path).exists():
        png_bytes = Path(image_path).read_bytes()
        filename = Path(image_path).name
        return filename, png_bytes, None, True

    figure = plot_confusion_matrix(
        build_binary_confusion_table(selected_row, matrix_mode),
        title="Confusion matrix",
        accent_color=current_theme()["accent"],
        highlight_color=current_theme()["highlight"],
        normalization=matrix_mode,
    )
    filename = f"{slugify(selected_row['method_name'])}_{slugify(matrix_mode)}_matrix.png"
    return filename, figure_to_png_bytes(figure), figure, False


def merge_vote_context_snapshot(
    base_df: pd.DataFrame,
    vote_context: pd.DataFrame,
    mapping_type: str | None = None,
    include_true_label: bool = False,
) -> pd.DataFrame:
    if vote_context.empty or base_df.empty:
        return base_df

    context = vote_context.copy()
    if mapping_type is not None and "mapping_type" in context.columns:
        context = context[context["mapping_type"].astype(str).eq(str(mapping_type))].copy()

    keep_columns = [
        "subject_id",
        "track_ratio",
        "vote_margin",
        "raw_total_votes",
        "track_votes",
        "cascade_votes",
        "skimming_votes",
        "mean_confidence_weight",
        "majority_vote_prediction",
        "confidence_weighted_prediction",
    ]
    if include_true_label and "true_label" in context.columns:
        keep_columns.insert(1, "true_label")

    available_columns = [column for column in keep_columns if column in context.columns]
    context = context[available_columns].drop_duplicates(subset=["subject_id"], keep="first")
    return base_df.merge(context, on="subject_id", how="left")


def render_sidebar(catalog: pd.DataFrame) -> pd.DataFrame:
    presets = load_presets()
    with st.sidebar:
        st.header("Control Panel")
        st.caption("Keys: `/` search, `g` explorer, `c` compare, `w` sweeps, `i` inspectors, `v` graphs, `e` exports")

        with st.expander("Saved Work", expanded=False):
            preset_names = ["(select)"] + [name for name, _ in sorted_saved_work_items()]
            st.selectbox("Saved work", options=preset_names, key="preset_choice")
            st.text_input("Name", key="preset_name_input", placeholder="my threshold pass")
            st.caption("Saved work is stored locally on this machine and restores your current dataset, view, filters, and selected test state.")
            if st.button("Save current work", key="save_preset", use_container_width=True):
                saved_name = save_named_work(st.session_state.get("preset_name_input", ""))
                st.success(f"Saved work `{saved_name}` locally.")
            if st.button("Open saved work", key="load_preset", use_container_width=True):
                selected = st.session_state.get("preset_choice", "(select)")
                if selected in presets:
                    queue_state_restore(presets[selected]["state"])
                    st.rerun()
            if st.button("Delete saved work", key="delete_preset", use_container_width=True):
                selected = st.session_state.get("preset_choice", "(select)")
                if selected in presets:
                    presets.pop(selected, None)
                    save_presets(presets)
                    st.success(f"Deleted saved work `{selected}`.")
            selected = st.session_state.get("preset_choice", "(select)")
            if selected in presets and presets[selected].get("saved_at"):
                st.caption(f"Saved: {presets[selected]['saved_at']}")

        with st.expander("Test Slice", expanded=True):
            source_options = sorted(catalog["source_table"].dropna().unique().tolist())
            st.multiselect("Source tables", options=source_options, key="selected_sources")
            scoped = catalog[catalog["source_table"].isin(st.session_state["selected_sources"])].copy()

            family_options = ["All"] + sorted(scoped["method_family"].dropna().astype(str).unique().tolist())
            if st.session_state.get("selected_family") not in family_options:
                st.session_state["selected_family"] = "All"
            st.selectbox("Method family", options=family_options, key="selected_family")
            st.text_input("Method search", key="global_search", placeholder="gold, threshold, rescue...")

            scoped = filter_dataframe(catalog)
            mapping_options = ["Any"] + sorted(scoped["mapping_type"].dropna().astype(str).unique().tolist())
            if st.session_state.get("selected_mapping") not in mapping_options:
                st.session_state["selected_mapping"] = "Any"
            st.selectbox("Mapping type", options=mapping_options, key="selected_mapping")

            subset_options = ["Any"] + sorted(scoped["subset_group"].dropna().astype(str).unique().tolist())
            if st.session_state.get("selected_subset") not in subset_options:
                st.session_state["selected_subset"] = "Any"
            st.selectbox("Subset group", options=subset_options, key="selected_subset")

            count_options = ["Any"] + sorted(scoped["count_unit"].dropna().astype(str).unique().tolist())
            if st.session_state.get("selected_count_unit") not in count_options:
                st.session_state["selected_count_unit"] = "Any"
            st.selectbox("Count unit", options=count_options, key="selected_count_unit")

            threshold_values: list[float] = []
            if "threshold" in scoped.columns:
                threshold_values = sorted(to_numeric_series(scoped["threshold"]).dropna().round(2).unique().tolist())
            if threshold_values:
                if len(threshold_values) == 1:
                    st.session_state["selected_threshold"] = threshold_values[0]
                    st.caption(f"Threshold fixed at {threshold_values[0]:.2f}.")
                else:
                    current_value = st.session_state.get("selected_threshold", threshold_values[0])
                    if current_value not in threshold_values:
                        current_value = threshold_values[0]
                    st.select_slider(
                        "Threshold",
                        options=threshold_values,
                        key="selected_threshold",
                        value=current_value,
                        format_func=lambda value: f"{value:.2f}",
                    )

            depth_values: list[int] = []
            if "classification_depth" in scoped.columns:
                depth_values = sorted(to_numeric_series(scoped["classification_depth"]).dropna().astype(int).unique().tolist())
            if depth_values:
                if len(depth_values) == 1:
                    st.session_state["selected_depth"] = depth_values[0]
                    st.caption(f"Depth fixed at {depth_values[0]}.")
                else:
                    current_depth = st.session_state.get("selected_depth", depth_values[0])
                    if current_depth not in depth_values:
                        current_depth = depth_values[0]
                    st.select_slider("Classification depth", options=depth_values, key="selected_depth", value=current_depth)

            user_z_values: list[float] = []
            if "user_z_threshold" in scoped.columns:
                user_z_values = sorted(to_numeric_series(scoped["user_z_threshold"]).dropna().unique().tolist())
            if user_z_values:
                if len(user_z_values) == 1:
                    st.session_state["selected_user_z"] = user_z_values[0]
                    st.caption(f"Gold Medal user-z fixed at {user_z_values[0]:.1f}.")
                else:
                    current_z = st.session_state.get("selected_user_z", user_z_values[0])
                    if current_z not in user_z_values:
                        current_z = user_z_values[0]
                    st.select_slider(
                        "Gold Medal user-z",
                        options=user_z_values,
                        key="selected_user_z",
                        value=current_z,
                        format_func=lambda value: f"{value:.1f}",
                    )

            st.selectbox(
                "Sort matches by",
                options=["accuracy", "balanced_accuracy", "f1", "coverage", "subjects_counted"],
                key="sort_metric",
            )

        with st.expander("Advanced Filters", expanded=False):
            render_filter_builder(catalog)

    persist_settings()
    return filter_dataframe(catalog)


def render_explorer(catalog: pd.DataFrame, predictions: pd.DataFrame, vote_context: pd.DataFrame) -> None:
    working = filter_dataframe(catalog)
    render_page_header(
        "Test Explorer",
        VIEW_METADATA["Test Explorer"]["subtitle"],
        [
            f"Matches in current slice: {len(working):,}",
            f"Shortcut: {VIEW_METADATA['Test Explorer']['shortcut']}",
            f"Layout: {st.session_state.get('layout_mode', 'Split')}",
        ],
    )
    if working.empty:
        st.warning("No tests matched the current control set.")
        return

    selected_row = resolve_selected_row(working)
    render_metric_strip(selected_row)
    render_class_balance_warning(selected_row)
    theme = current_theme()

    has_saved_matrix = bool(str(selected_row.get("confusion_matrix_path", "") or "").strip())
    matrix_mode = "Counts"
    if not has_saved_matrix:
        matrix_mode = st.selectbox(
            "Confusion matrix normalization",
            options=["Counts", "Row %", "Column %", "Total %"],
            key="matrix_normalization",
        )
    matrix_filename, matrix_bytes, matrix_fig, using_saved_matrix = resolve_matrix_asset(selected_row, matrix_mode)

    def details_panel() -> None:
        st.subheader("Selected Test")
        st.markdown(f"**Method:** `{selected_row['method_name']}`")
        st.markdown(f"**Family:** `{selected_row['method_family']}`")
        st.markdown(f"**Source:** `{selected_row['source_table']}`")
        st.markdown(f"**Mapping:** `{selected_row['mapping_type']}`")
        st.markdown(f"**Subset:** `{selected_row['subset_group']}`")
        st.markdown(f"**Count unit:** `{selected_row['count_unit']}`")
        if pd.notna(selected_row.get("threshold")):
            st.markdown(f"**Threshold:** `{float(selected_row['threshold']):.2f}`")
        if pd.notna(selected_row.get("classification_depth")):
            st.markdown(f"**Classification depth:** `{int(float(selected_row['classification_depth']))}`")
        if pd.notna(selected_row.get("user_z_threshold")):
            st.markdown(f"**Gold Medal user-z cutoff:** `{float(selected_row['user_z_threshold']):.1f}`")
        st.markdown("**Notes:**")
        st.write(selected_row.get("notes", ""))

        st.subheader("Reproducibility")
        reproducibility = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "selected_variant": selected_row["variant_handle"],
            "controls": capture_control_state(),
            "comparison_key": selected_row["comparison_key"],
        }
        st.code(json.dumps(reproducibility, indent=2), language="json")
        st.download_button(
            "Download state JSON",
            data=json.dumps(reproducibility, indent=2).encode("utf-8"),
            file_name=f"{slugify(selected_row['method_name'])}_state.json",
            mime="application/json",
        )
        if st.button("Write state JSON to export folder", key="write_state_json"):
            target = write_export_text(
                f"{slugify(selected_row['method_name'])}_state.json",
                json.dumps(reproducibility, indent=2),
                "Reproducibility state",
                subfolder="reproducibility",
            )
            st.success(f"Wrote {target}")
        render_annotation_editor(f"test:{selected_row['comparison_key']}", "Annotation Note")

    def visuals_panel() -> None:
        st.subheader("Visuals")
        if using_saved_matrix:
            st.image(matrix_bytes, width="stretch")
        elif matrix_fig is not None:
            st.pyplot(matrix_fig, width="stretch")

        st.download_button("Export matrix as PNG", data=matrix_bytes, file_name=matrix_filename, mime="image/png")
        if st.button("Write matrix PNG to export folder", key="write_matrix_png"):
            target = write_export_bytes(matrix_filename, matrix_bytes, "Confusion matrix PNG", subfolder="matrices")
            st.success(f"Wrote {target}")
        peer_slice = catalog[
            catalog["method_family"].astype(str).eq(str(selected_row["method_family"]))
            & catalog["mapping_type"].astype(str).eq(str(selected_row["mapping_type"]))
            & catalog["subset_group"].astype(str).eq(str(selected_row["subset_group"]))
            & catalog["count_unit"].astype(str).eq(str(selected_row["count_unit"]))
        ].copy()
        if pd.notna(selected_row.get("classification_depth")):
            curve = plot_metric_curve(
                peer_slice,
                "classification_depth",
                int(float(selected_row["classification_depth"])),
                "Depth sweep for this family slice",
                theme["accent"],
                theme["highlight"],
            )
            if curve:
                st.pyplot(curve, width="stretch")
        elif pd.notna(selected_row.get("threshold")):
            curve = plot_metric_curve(
                peer_slice,
                "threshold",
                float(selected_row["threshold"]),
                "Threshold sweep for this family slice",
                theme["accent"],
                theme["highlight"],
            )
            if curve:
                st.pyplot(curve, width="stretch")

    render_layout_blocks(details_panel, visuals_panel, "explorer")
    if matrix_fig is not None:
        plt.close(matrix_fig)

    st.subheader("Matching Tests")
    st.dataframe(
        working[
            [
                "method_name",
                "method_family",
                "mapping_type",
                "threshold",
                "classification_depth",
                "user_z_threshold",
                "subset_group",
                "count_unit",
                "accuracy",
                "balanced_accuracy",
                "f1",
                "coverage",
                "subjects_counted",
                "source_table",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    prediction_slice = predictions[predictions["comparison_key"].eq(selected_row["comparison_key"])].copy()
    st.subheader("Subject-Level Predictions")
    if prediction_slice.empty:
        st.info("There are no subject-level predictions stored for this exact test row.")
    else:
        audit_tab, error_tab = st.tabs(["Predictions", "Error Audit"])
        if not vote_context.empty:
            prediction_slice = prediction_slice.merge(
                vote_context,
                on=["subject_id", "mapping_type"],
                how="left",
                suffixes=("", "_vote_context"),
            )
        for column in ["track_ratio", "vote_margin", "raw_total_votes", "track_votes", "cascade_votes", "skimming_votes"]:
            if column not in prediction_slice.columns:
                prediction_slice[column] = np.nan
        prediction_slice["is_error"] = (
            prediction_slice["true_label"].notna()
            & prediction_slice["prediction"].notna()
            & prediction_slice["true_label"].ne(prediction_slice["prediction"])
        )
        prediction_slice["error_type"] = np.where(
            prediction_slice["is_error"] & prediction_slice["prediction"].astype(str).str.contains("track", case=False, na=False),
            "False Positive",
            np.where(prediction_slice["is_error"], "False Negative", "Correct"),
        )
        with audit_tab:
            only_errors = st.toggle("Show only disagreements", value=False, key=f"errors-{selected_row['comparison_key']}")
            shown = prediction_slice[prediction_slice["is_error"]] if only_errors else prediction_slice
            st.dataframe(
                shown[
                    [
                        "subject_id",
                        "true_label",
                        "prediction",
                        "track_score",
                        "cascade_score",
                        "contributing_votes",
                        "track_ratio",
                        "vote_margin",
                        "raw_total_votes",
                        "track_votes",
                        "cascade_votes",
                        "skimming_votes",
                    ]
                ],
                width="stretch",
                hide_index=True,
            )
        with error_tab:
            errors = prediction_slice[prediction_slice["is_error"]].copy()
            if errors.empty:
                st.success("No subject-level disagreements for this test row.")
            else:
                st.dataframe(
                    errors[
                        [
                            "subject_id",
                            "error_type",
                            "true_label",
                            "prediction",
                            "track_score",
                            "cascade_score",
                            "track_ratio",
                            "vote_margin",
                            "raw_total_votes",
                        ]
                    ].sort_values(["error_type", "track_score"], ascending=[True, False]),
                    width="stretch",
                    hide_index=True,
                )


def render_compare_tab(catalog: pd.DataFrame, predictions: pd.DataFrame, vote_context: pd.DataFrame) -> None:
    working = filter_dataframe(catalog)
    render_page_header(
        "Compare",
        VIEW_METADATA["Compare"]["subtitle"],
        [
            f"Rows available: {len(working):,}",
            f"Shortcut: {VIEW_METADATA['Compare']['shortcut']}",
            "Select at least two tests to inspect prediction flips.",
        ],
    )
    if working.empty:
        st.info("No rows are available under the current slice.")
        return

    options = working["variant_handle"].tolist()
    if "compare_selection" not in st.session_state:
        st.session_state["compare_selection"] = options[:2]
    selected = st.multiselect("Tests to compare", options=options, key="compare_selection")
    if not selected:
        st.info("Pick at least one test variant to compare.")
        return

    compare_rows = working[working["variant_handle"].isin(selected)].copy()
    st.dataframe(
        compare_rows[
            [
                "variant_handle",
                "accuracy",
                "balanced_accuracy",
                "f1",
                "coverage",
                "subjects_counted",
                "threshold",
                "classification_depth",
                "user_z_threshold",
            ]
        ],
        width="stretch",
        hide_index=True,
    )

    theme = current_theme()
    compare_cols = st.columns(min(3, len(compare_rows)))
    for container, (_, row) in zip(compare_cols, compare_rows.iterrows(), strict=False):
        with container:
            st.markdown(f"**{row['method_name']}**")
            if str(row.get("confusion_matrix_path", "") or "").strip():
                st.image(row["confusion_matrix_path"], width="stretch")
            else:
                matrix = build_binary_confusion_table(row, st.session_state.get("matrix_normalization", "Counts"))
                fig = plot_confusion_matrix(
                    matrix,
                    row["mapping_type"],
                    theme["accent"],
                    theme["highlight"],
                    st.session_state.get("matrix_normalization", "Counts"),
                )
                st.pyplot(fig, width="stretch")
                plt.close(fig)

    st.subheader("Delta View")
    if len(compare_rows) < 2:
        st.caption("Select at least two tests to inspect subject-level flips.")
        return

    baseline = st.selectbox("Baseline", options=selected, key="delta_baseline")
    candidate_options = [option for option in selected if option != baseline]
    candidate = st.selectbox("Candidate", options=candidate_options, key="delta_candidate")
    base_row = compare_rows.loc[compare_rows["variant_handle"].eq(baseline)].iloc[0]
    cand_row = compare_rows.loc[compare_rows["variant_handle"].eq(candidate)].iloc[0]

    base_predictions = predictions[predictions["comparison_key"].eq(base_row["comparison_key"])].copy()
    cand_predictions = predictions[predictions["comparison_key"].eq(cand_row["comparison_key"])].copy()
    if base_predictions.empty or cand_predictions.empty:
        st.info("At least one selected test has no stored predictions.")
        return

    delta = base_predictions[["subject_id", "true_label", "prediction", "track_score", "cascade_score"]].rename(
        columns={"prediction": "baseline_prediction", "track_score": "baseline_track", "cascade_score": "baseline_cascade"}
    ).merge(
        cand_predictions[["subject_id", "prediction", "track_score", "cascade_score"]].rename(
            columns={"prediction": "candidate_prediction", "track_score": "candidate_track", "cascade_score": "candidate_cascade"}
        ),
        on="subject_id",
        how="inner",
    )
    delta["prediction_flip"] = delta["baseline_prediction"].ne(delta["candidate_prediction"])
    delta = delta[delta["prediction_flip"]]
    if not vote_context.empty and not delta.empty:
        delta = merge_vote_context_snapshot(
            delta,
            vote_context,
            mapping_type=str(base_row.get("mapping_type", "")),
            include_true_label=False,
        )

    summary_cols = st.columns(3)
    with summary_cols[0]:
        st.metric("Subjects with flips", int(delta["prediction_flip"].sum()))
    with summary_cols[1]:
        changed_on_truth = int(
            (
                delta["baseline_prediction"].ne(delta["true_label"])
                & delta["candidate_prediction"].eq(delta["true_label"])
            ).sum()
        )
        st.metric("Changed to correct", changed_on_truth)
    with summary_cols[2]:
        changed_from_truth = int(
            (
                delta["baseline_prediction"].eq(delta["true_label"])
                & delta["candidate_prediction"].ne(delta["true_label"])
            ).sum()
        )
        st.metric("Changed away from correct", changed_from_truth)

    st.dataframe(
        delta[
            [
                "subject_id",
                "true_label",
                "baseline_prediction",
                "candidate_prediction",
                "baseline_track",
                "candidate_track",
                "baseline_cascade",
                "candidate_cascade",
            ]
        ],
        width="stretch",
        hide_index=True,
    )


def render_sweeps_tab(catalog: pd.DataFrame) -> None:
    working = filter_dataframe(catalog)
    render_page_header(
        "Sweeps",
        VIEW_METADATA["Sweeps"]["subtitle"],
        [
            f"Rows available: {len(working):,}",
            f"Shortcut: {VIEW_METADATA['Sweeps']['shortcut']}",
            "Use sweeps to understand stability under nearby parameter changes.",
        ],
    )
    if working.empty:
        st.info("No matching tests for sweeps or ranking.")
        return

    theme = current_theme()
    sweep_tab, ranking_tab, sensitivity_tab = st.tabs(["Method Sweeps", "Recompute Rankings", "Sensitivity"])

    with sweep_tab:
        family_options = sorted(working["method_family"].dropna().astype(str).unique().tolist())
        selected_family = st.selectbox("Sweep family", options=family_options, key="sweep_family")
        family_slice = working[working["method_family"].astype(str).eq(selected_family)].copy()
        axis_options = []
        for candidate in ["threshold", "classification_depth", "user_z_threshold"]:
            if candidate in family_slice.columns and family_slice[candidate].notna().sum() > 1:
                axis_options.append(candidate)
        if not axis_options:
            st.info("This family does not have a varying threshold, depth, or user-z axis in the current slice.")
        else:
            axis = st.selectbox("Sweep axis", options=axis_options, key="sweep_axis")
            controls = st.columns(4)
            with controls[0]:
                separate_metrics = st.toggle("Separate metrics", value=False, key="sweep_separate_metrics")
            with controls[1]:
                log_x = st.toggle("Log x-axis", value=False, key="sweep_log_x")
            with controls[2]:
                log_y = st.toggle("Log y-axis", value=False, key="sweep_log_y")
            with controls[3]:
                smoothing_window = st.slider("Smoothing", min_value=1, max_value=5, value=1, key="sweep_smoothing")
            selected_metrics = st.multiselect(
                "Metrics",
                options=["accuracy", "balanced_accuracy", "f1", "precision", "recall", "coverage"],
                default=["accuracy", "balanced_accuracy", "f1"],
                key="sweep_metrics",
            )
            figure = plot_metric_curve(
                family_slice,
                axis,
                None,
                f"{selected_family} sweep",
                theme["accent"],
                theme["highlight"],
                metrics=selected_metrics,
                separate_panels=separate_metrics,
                log_x=log_x,
                log_y=log_y,
                smoothing_window=smoothing_window,
            )
            if figure:
                st.pyplot(figure, width="stretch")
                curve_bytes = figure_to_png_bytes(figure)
                st.download_button(
                    "Download sweep PNG",
                    data=curve_bytes,
                    file_name=f"{slugify(selected_family)}_{slugify(axis)}_sweep.png",
                    mime="image/png",
                )
                plt.close(figure)
            st.dataframe(
                family_slice[
                    [
                        "method_name",
                        axis,
                        "accuracy",
                        "balanced_accuracy",
                        "f1",
                        "coverage",
                        "subjects_counted",
                    ]
                ].sort_values(axis),
                width="stretch",
                hide_index=True,
            )

    with ranking_tab:
        score_mode = st.radio("Ranking mode", options=["Weighted sliders", "Custom formula"], horizontal=True)
        ranking_df = working.copy()
        ranking_df["coverage"] = to_numeric_series(ranking_df["coverage"]).fillna(0)
        if score_mode == "Weighted sliders":
            weight_cols = st.columns(4)
            with weight_cols[0]:
                weight_accuracy = st.slider("Accuracy", 0.0, 1.0, 0.2, 0.05)
            with weight_cols[1]:
                weight_balanced = st.slider("Balanced", 0.0, 1.0, 0.4, 0.05)
            with weight_cols[2]:
                weight_f1 = st.slider("F1", 0.0, 1.0, 0.2, 0.05)
            with weight_cols[3]:
                weight_coverage = st.slider("Coverage", 0.0, 1.0, 0.2, 0.05)
            ranking_df["custom_score"] = (
                to_numeric_series(ranking_df["accuracy"]).fillna(0) * weight_accuracy
                + to_numeric_series(ranking_df["balanced_accuracy"]).fillna(0) * weight_balanced
                + to_numeric_series(ranking_df["f1"]).fillna(0) * weight_f1
                + ranking_df["coverage"] * weight_coverage
            )
        else:
            st.text_input("Formula", key="custom_formula")
            try:
                ranking_df["custom_score"] = ranking_df.eval(st.session_state["custom_formula"], engine="python")
                st.caption("Variables available: accuracy, balanced_accuracy, f1, coverage, subjects_counted.")
            except Exception as exc:
                st.error(f"Formula error: {exc}")
                ranking_df["custom_score"] = np.nan

        ranked = ranking_df.sort_values("custom_score", ascending=False, na_position="last")
        st.dataframe(
            ranked[
                [
                    "variant_handle",
                    "custom_score",
                    "accuracy",
                    "balanced_accuracy",
                    "f1",
                    "coverage",
                    "subjects_counted",
                ]
            ].head(50),
            width="stretch",
            hide_index=True,
        )

    with sensitivity_tab:
        sensitivity_slice = working.copy()
        records: list[dict[str, Any]] = []
        group_cols = ["method_name", "mapping_type", "subset_group", "count_unit"]
        for group_key, group in sensitivity_slice.groupby(group_cols, dropna=False):
            threshold_span = to_numeric_series(group["threshold"]).dropna()
            depth_span = to_numeric_series(group["classification_depth"]).dropna()
            z_span = to_numeric_series(group["user_z_threshold"]).dropna()
            records.append(
                {
                    "method_name": group_key[0],
                    "mapping_type": group_key[1],
                    "subset_group": group_key[2],
                    "count_unit": group_key[3],
                    "rows": len(group),
                    "balanced_mean": to_numeric_series(group["balanced_accuracy"]).mean(),
                    "balanced_std": to_numeric_series(group["balanced_accuracy"]).std(ddof=0),
                    "threshold_span": threshold_span.max() - threshold_span.min() if len(threshold_span) > 1 else 0.0,
                    "depth_span": depth_span.max() - depth_span.min() if len(depth_span) > 1 else 0.0,
                    "user_z_span": z_span.max() - z_span.min() if len(z_span) > 1 else 0.0,
                }
            )
        sensitivity_df = pd.DataFrame(records).sort_values(["balanced_std", "balanced_mean"], ascending=[True, False])
        st.caption("Lower balanced-accuracy standard deviation suggests a more stable method under nearby parameter changes.")
        st.dataframe(sensitivity_df, width="stretch", hide_index=True)


def render_inspectors_tab(predictions: pd.DataFrame, raw_tables: dict[str, pd.DataFrame], vote_context: pd.DataFrame) -> None:
    render_page_header(
        "Inspectors",
        VIEW_METADATA["Inspectors"]["subtitle"],
        [
            f"Predictions loaded: {len(predictions):,}",
            f"Shortcut: {VIEW_METADATA['Inspectors']['shortcut']}",
            f"Raw tables available: {len(raw_tables):,}",
        ],
    )
    subject_tab, user_tab = st.tabs(["Subject Inspector", "User Inspector"])

    with subject_tab:
        prediction_slice = filter_predictions(predictions)
        subject_options = sorted(prediction_slice["subject_id"].dropna().astype(str).unique().tolist())
        if not subject_options:
            st.info("No subjects are available for the current slice.")
        else:
            subject_id = st.selectbox("Subject", options=subject_options, key="inspect_subject")
            subject_rows = prediction_slice[prediction_slice["subject_id"].astype(str).eq(subject_id)].copy()
            if not vote_context.empty:
                context_columns = [
                    "subject_id",
                    "mapping_type",
                    "track_ratio",
                    "vote_margin",
                    "raw_total_votes",
                    "track_votes",
                    "cascade_votes",
                    "skimming_votes",
                    "mean_confidence_weight",
                    "majority_vote_prediction",
                    "confidence_weighted_prediction",
                ]
                available_context_columns = [column for column in context_columns if column in vote_context.columns]
                subject_rows = subject_rows.merge(
                    vote_context[available_context_columns].drop_duplicates(subset=["subject_id", "mapping_type"], keep="first"),
                    on=["subject_id", "mapping_type"],
                    how="left",
                )
            summary_cols = st.columns(4)
            with summary_cols[0]:
                st.metric("Methods", int(subject_rows["comparison_key"].nunique()))
            with summary_cols[1]:
                st.metric("Predicted track", int(subject_rows["prediction"].astype(str).str.contains("track", case=False, na=False).sum()))
            with summary_cols[2]:
                truth = subject_rows["true_label"].dropna().astype(str).iloc[0] if subject_rows["true_label"].notna().any() else "n/a"
                st.metric("Truth label", truth)
            with summary_cols[3]:
                ratio = subject_rows["track_ratio"].dropna().iloc[0] if "track_ratio" in subject_rows.columns and subject_rows["track_ratio"].notna().any() else np.nan
                st.metric("Track ratio", f"{float(ratio):.2f}" if pd.notna(ratio) else "n/a")
            st.dataframe(
                subject_rows[
                    [
                        "method_name",
                        "method_family",
                        "prediction",
                        "true_label",
                        "track_score",
                        "cascade_score",
                        "contributing_votes",
                        "track_ratio",
                        "vote_margin",
                        "raw_total_votes",
                    ]
                ].sort_values(["method_family", "method_name"]),
                width="stretch",
                hide_index=True,
            )
            render_annotation_editor(f"subject:{subject_id}", "Subject Note")

    with user_tab:
        behavior_votes = raw_tables.get("behavior_flagged_votes", pd.DataFrame()).copy()
        gold_scores = raw_tables.get("gold_medal_genuine_user_scores", pd.DataFrame()).copy()
        if behavior_votes.empty:
            st.info("No behavior-flagged vote table is available.")
            return
        user_options = sorted(behavior_votes["user_identifier"].dropna().astype(str).unique().tolist())
        selected_user = st.selectbox("User", options=user_options, key="inspect_user")
        user_votes = behavior_votes[behavior_votes["user_identifier"].astype(str).eq(selected_user)].copy()
        gold_row = gold_scores[gold_scores["user_identifier"].astype(str).eq(selected_user)].copy()
        metrics = st.columns(5)
        with metrics[0]:
            st.metric("Votes", int(len(user_votes)))
        with metrics[1]:
            accuracy = gold_row["accuracy"].iloc[0] if not gold_row.empty else np.nan
            st.metric("Accuracy", f"{float(accuracy):.1%}" if pd.notna(accuracy) else "n/a")
        with metrics[2]:
            median_time = user_votes["classification_duration_seconds"].median()
            st.metric("Median time", f"{float(median_time):.1f}s" if pd.notna(median_time) else "n/a")
        with metrics[3]:
            pass_rate = user_votes["passes_behavior_filter"].mean() if "passes_behavior_filter" in user_votes.columns else np.nan
            st.metric("Behavior pass", f"{float(pass_rate):.1%}" if pd.notna(pass_rate) else "n/a")
        with metrics[4]:
            genuine = gold_row["is_genuine_user"].iloc[0] if not gold_row.empty else np.nan
            genuine_text = "Yes" if bool(genuine) else "No"
            st.metric("Gold genuine", genuine_text if pd.notna(genuine) else "n/a")

        theme = current_theme()
        duration_fig = plot_distribution(
            user_votes.rename(columns={"classification_duration_seconds": "duration"}),
            "duration",
            accent_color=theme["accent"],
            highlight_color=theme["highlight"],
        )
        if duration_fig:
            st.pyplot(duration_fig, width="stretch")
            plt.close(duration_fig)

        answer_counts = (
            user_votes["normalized_answer"]
            .fillna("missing")
            .astype(str)
            .value_counts()
            .rename_axis("answer")
            .reset_index(name="votes")
        )
        answer_col, table_col = st.columns([0.8, 1.2], gap="large")
        with answer_col:
            st.dataframe(answer_counts, width="stretch", hide_index=True)
        with table_col:
            st.dataframe(
                user_votes[
                    [
                        "subject_id",
                        "normalized_answer",
                        "true_label",
                        "classification_duration_seconds",
                        "confidence",
                        "duration_zscore",
                        "passes_behavior_filter",
                    ]
                ].sort_values("classification_duration_seconds"),
                width="stretch",
                hide_index=True,
            )
        render_annotation_editor(f"user:{selected_user}", "User Note")


def build_graph_sources(
    catalog: pd.DataFrame,
    predictions: pd.DataFrame,
    raw_tables: dict[str, pd.DataFrame],
    vote_context: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    sources: dict[str, pd.DataFrame] = {}
    if not catalog.empty:
        sources["catalog"] = catalog.copy()
    if not predictions.empty:
        sources["predictions"] = predictions.copy()
    if not vote_context.empty:
        sources["vote_context"] = vote_context.copy()
    for name, table in raw_tables.items():
        if not table.empty:
            sources[name] = table.copy()
    return sources


def render_band_controls(
    series: pd.Series,
    label: str,
    key_prefix: str,
    default_lower: float,
    default_upper: float,
) -> tuple[float, float, float, float]:
    numeric = to_numeric_series(series).dropna().sort_values()
    if numeric.empty:
        return default_lower, default_upper, 0.0, 100.0

    minimum = float(numeric.min())
    maximum = float(numeric.max())
    lower_seed = clamp_float(default_lower, minimum, maximum)
    upper_seed = clamp_float(default_upper, lower_seed, maximum)
    mode = st.radio(
        f"{label} control",
        options=["Value band", "Percentile band"],
        horizontal=True,
        key=f"{key_prefix}_mode",
    )
    if mode == "Percentile band":
        lower_pct_seed = round(percentile_for_value(numeric, lower_seed), 1)
        upper_pct_seed = round(percentile_for_value(numeric, upper_seed), 1)
        lower_pct, upper_pct = st.slider(
            f"{label} percentile band",
            min_value=0.0,
            max_value=100.0,
            value=(lower_pct_seed, upper_pct_seed),
            step=0.5,
            key=f"{key_prefix}_percentile_band",
        )
        lower_bound = float(np.percentile(numeric, lower_pct))
        upper_bound = float(np.percentile(numeric, upper_pct))
    else:
        lower_bound, upper_bound = st.slider(
            f"{label} value band",
            min_value=minimum,
            max_value=maximum,
            value=(lower_seed, upper_seed),
            step=slider_step(minimum, maximum),
            key=f"{key_prefix}_value_band",
        )
        lower_pct = percentile_for_value(numeric, lower_bound)
        upper_pct = percentile_for_value(numeric, upper_bound)

    share = float(((numeric >= lower_bound) & (numeric <= upper_bound)).mean())
    stat_cols = st.columns(3)
    with stat_cols[0]:
        st.metric("Lower cutoff", f"{lower_bound:.3g}")
    with stat_cols[1]:
        st.metric("Upper cutoff", f"{upper_bound:.3g}")
    with stat_cols[2]:
        st.metric("Rows kept", f"{share:.1%}")
    st.caption(f"{label} band spans percentiles {lower_pct:.1f} to {upper_pct:.1f}.")
    return float(lower_bound), float(upper_bound), float(lower_pct), float(upper_pct)


def render_gold_medal_lab(raw_tables: dict[str, pd.DataFrame]) -> None:
    gold_scores = raw_tables.get("gold_medal_genuine_user_scores", pd.DataFrame()).copy()
    diagnostics = raw_tables.get("gold_medal_literature_diagnostics", pd.DataFrame()).copy()
    render_page_header(
        "Gold Medal Lab",
        VIEW_METADATA["Gold Medal Lab"]["subtitle"],
        [
            f"Tables loaded: {len(raw_tables):,}",
            f"Shortcut: {VIEW_METADATA['Gold Medal Lab']['shortcut']}",
            "Tune lower and upper cutoffs as one coordinated gate.",
        ],
    )

    if gold_scores.empty:
        st.info("No Gold Medal score table was found.")
        return

    mapping_choice = st.selectbox(
        "Gold Medal mapping",
        options=sorted(gold_scores["mapping_type"].dropna().unique().tolist()),
    )
    gold_scores = gold_scores[gold_scores["mapping_type"].eq(mapping_choice)].copy()
    editable_scores = st.data_editor(
        gold_scores[GOLD_SCORE_COLUMNS].copy(),
        width="stretch",
        hide_index=True,
        key=f"gold_editor_{mapping_choice}",
    )

    accuracy_metric = st.selectbox("Accuracy metric", options=["smoothed_accuracy", "accuracy", "centered_accuracy"], index=0)
    duration_metric = st.selectbox("Time metric", options=["median_duration_seconds", "mean_duration_seconds"], index=0)

    theme = current_theme()
    accuracy_upper_seed = (
        float(to_numeric_series(editable_scores[accuracy_metric]).dropna().max())
        if editable_scores[accuracy_metric].notna().any()
        else 1.0
    )
    accuracy_lower_seed = median_or_default(editable_scores["derived_accuracy_floor"], 0.6)
    duration_lower_seed = median_or_default(editable_scores["population_duration_band_lower_seconds"], 30.0)
    duration_upper_seed = median_or_default(editable_scores["population_duration_band_upper_seconds"], 1800.0)

    design_tab, results_tab, literature_tab = st.tabs(["Gate Designer", "Gate Results", "Literature Diagnostics"])

    with design_tab:
        band_cols = st.columns(2, gap="large")
        with band_cols[0]:
            accuracy_lower, accuracy_upper, _, _ = render_band_controls(
                editable_scores[accuracy_metric],
                "Accuracy",
                "gold_accuracy",
                accuracy_lower_seed,
                accuracy_upper_seed,
            )
        with band_cols[1]:
            duration_lower, duration_upper, _, _ = render_band_controls(
                editable_scores[duration_metric],
                "Time",
                "gold_duration",
                duration_lower_seed,
                duration_upper_seed,
            )
        min_votes = st.number_input("Minimum user votes", min_value=0, value=5, step=1)
        editable_scores["custom_gate_pass"] = (
            (to_numeric_series(editable_scores[accuracy_metric]) >= accuracy_lower)
            & (to_numeric_series(editable_scores[accuracy_metric]) <= accuracy_upper)
            & (to_numeric_series(editable_scores[duration_metric]) >= duration_lower)
            & (to_numeric_series(editable_scores[duration_metric]) <= duration_upper)
            & (to_numeric_series(editable_scores["user_vote_count"]) >= min_votes)
        )
        passing = editable_scores[editable_scores["custom_gate_pass"]]
        metrics = st.columns(4)
        with metrics[0]:
            st.metric("Users passing gate", f"{int(len(passing))}/{int(len(editable_scores))}")
        with metrics[1]:
            st.metric("Pass rate", f"{(len(passing) / len(editable_scores)):.1%}" if len(editable_scores) else "0%")
        with metrics[2]:
            st.metric("Mean passing accuracy", f"{to_numeric_series(passing[accuracy_metric]).mean():.3f}" if not passing.empty else "n/a")
        with metrics[3]:
            st.metric("Mean passing time", f"{to_numeric_series(passing[duration_metric]).mean():.1f}s" if not passing.empty else "n/a")

        distribution_cols = st.columns(2, gap="large")
        with distribution_cols[0]:
            accuracy_fig = plot_distribution_suite(
                editable_scores,
                accuracy_metric,
                accent_color=theme["accent"],
                highlight_color=theme["highlight"],
                lower_bound=accuracy_lower,
                upper_bound=accuracy_upper,
                highlight_mask=editable_scores["custom_gate_pass"],
                title="Accuracy gate",
            )
            if accuracy_fig:
                st.pyplot(accuracy_fig, width="stretch")
                plt.close(accuracy_fig)
        with distribution_cols[1]:
            duration_fig = plot_distribution_suite(
                editable_scores,
                duration_metric,
                accent_color=theme["accent"],
                highlight_color=theme["highlight"],
                lower_bound=duration_lower,
                upper_bound=duration_upper,
                highlight_mask=editable_scores["custom_gate_pass"],
                title="Time gate",
            )
            if duration_fig:
                st.pyplot(duration_fig, width="stretch")
                plt.close(duration_fig)

    if "custom_gate_pass" not in editable_scores.columns:
        editable_scores["custom_gate_pass"] = False

    with results_tab:
        scatter_fig = plot_gate_scatter(
            editable_scores,
            duration_metric,
            accuracy_metric,
            editable_scores["custom_gate_pass"],
            accent_color=theme["accent"],
            highlight_color=theme["highlight"],
        )
        if scatter_fig:
            st.pyplot(scatter_fig, width="stretch")
            plt.close(scatter_fig)
        st.dataframe(
            editable_scores.sort_values(["custom_gate_pass", accuracy_metric], ascending=[False, False]),
            width="stretch",
            hide_index=True,
        )

    with literature_tab:
        if diagnostics.empty:
            st.info("No literature diagnostics table was found.")
        else:
            diagnostics = diagnostics[diagnostics["mapping_type"].eq(mapping_choice)].copy()
            method_options = sorted(diagnostics["literature_method"].dropna().unique().tolist())
            selected_methods = st.multiselect("Literature methods", options=method_options, default=method_options)
            diagnostics = diagnostics[diagnostics["literature_method"].isin(selected_methods)]
            z_values = sorted(to_numeric_series(diagnostics["personal_duration_zscore_threshold"]).dropna().unique().tolist())
            if z_values:
                selected_z = st.select_slider(
                    "Literature user-z threshold",
                    options=z_values,
                    value=z_values[0],
                    format_func=lambda value: f"{value:.1f}",
                )
                diagnostics = diagnostics[np.isclose(to_numeric_series(diagnostics["personal_duration_zscore_threshold"]), selected_z, atol=1e-9)]
            st.dataframe(diagnostics, width="stretch", hide_index=True)


def render_graph_studio(
    catalog: pd.DataFrame,
    predictions: pd.DataFrame,
    raw_tables: dict[str, pd.DataFrame],
    vote_context: pd.DataFrame,
) -> None:
    render_page_header(
        "Graph Studio",
        VIEW_METADATA["Graph Studio"]["subtitle"],
        [
            f"Catalog rows: {len(catalog):,}",
            f"Shortcut: {VIEW_METADATA['Graph Studio']['shortcut']}",
            "Use formulas or loaded tables to build exploratory charts.",
        ],
    )

    theme = current_theme()
    sources = build_graph_sources(catalog, predictions, raw_tables, vote_context)
    function_tab, dataset_tab, gate_tab = st.tabs(["Function Graphs", "Dataset Graphs", "Distribution Designer"])

    with function_tab:
        if "graph_formula_lines" not in st.session_state:
            st.session_state["graph_formula_lines"] = FORMULA_PRESETS["Bell Curve"]
        preset_cols = st.columns([1.2, 0.45, 1.35], gap="large")
        with preset_cols[0]:
            preset_name = st.selectbox("Preset", options=list(FORMULA_PRESETS.keys()), key="graph_formula_preset")
        with preset_cols[1]:
            st.write("")
            if st.button("Load preset", key="graph_formula_load", use_container_width=True):
                st.session_state["graph_formula_lines"] = FORMULA_PRESETS[preset_name]
        with preset_cols[2]:
            st.caption("Use one expression per line. Optional format: `label: expression`.")
        st.text_area("Expressions", key="graph_formula_lines", height=180)
        settings_cols = st.columns(6)
        with settings_cols[0]:
            x_min = st.number_input("x min", value=-6.0, step=0.5, key="graph_x_min")
        with settings_cols[1]:
            x_max = st.number_input("x max", value=6.0, step=0.5, key="graph_x_max")
        with settings_cols[2]:
            samples = st.slider("Samples", min_value=120, max_value=3000, value=900, step=60, key="graph_samples")
        with settings_cols[3]:
            separate = st.toggle("Separate graphs", value=False, key="graph_separate")
        with settings_cols[4]:
            fill_area = st.toggle("Fill area", value=False, key="graph_fill")
        with settings_cols[5]:
            step_mode = st.toggle("Step mode", value=False, key="graph_step_mode")
        log_y = st.toggle("Log y-axis", value=False, key="graph_log_y")
        formula_fig, errors = plot_formula_studio(
            st.session_state["graph_formula_lines"],
            float(x_min),
            float(x_max),
            int(samples),
            accent_color=theme["accent"],
            highlight_color=theme["highlight"],
            separate_panels=separate,
            fill_area=fill_area,
            log_y=log_y,
            step_mode=step_mode,
        )
        for message in errors:
            st.warning(message)
        if formula_fig:
            st.pyplot(formula_fig, width="stretch")
            st.download_button(
                "Download function graph PNG",
                data=figure_to_png_bytes(formula_fig),
                file_name="function_graphs.png",
                mime="image/png",
            )
            plt.close(formula_fig)

    with dataset_tab:
        if not sources:
            st.info("No loaded tables are available for graphing.")
        else:
            source_name = st.selectbox("Data source", options=sorted(sources.keys()), key="graph_data_source")
            source_df = sources[source_name].copy()
            numeric_columns = [column for column in source_df.columns if pd.api.types.is_numeric_dtype(source_df[column]) or to_numeric_series(source_df[column]).notna().sum() > 0]
            categorical_columns = [column for column in source_df.columns if column not in numeric_columns]
            if not numeric_columns:
                st.info("This table does not have numeric columns to graph.")
                st.dataframe(source_df.head(200), width="stretch", hide_index=True)
            else:
                chart_type = st.selectbox(
                    "Chart type",
                    options=["Line", "Scatter", "Error Bars", "Histogram", "Density", "CDF", "CCDF", "Box", "Violin"],
                    key="graph_chart_type",
                )
                row_cap = min(len(source_df), 5000) if len(source_df) else 0
                if row_cap:
                    row_limit = st.slider("Rows to include", min_value=min(50, row_cap), max_value=row_cap, value=min(1000, row_cap), key="graph_row_limit")
                    source_df = source_df.head(row_limit)
                relation_chart = chart_type in {"Line", "Scatter", "Error Bars"}
                if relation_chart:
                    x_column = st.selectbox("x-axis", options=numeric_columns, key="graph_x_column")
                    default_y = [column for column in numeric_columns if column != x_column][: min(2, max(1, len(numeric_columns) - 1))]
                    y_columns = st.multiselect("y-axis", options=[column for column in numeric_columns if column != x_column], default=default_y, key="graph_y_columns")
                    config_cols = st.columns(5)
                    with config_cols[0]:
                        group_column = st.selectbox("Group", options=["(none)"] + categorical_columns, key="graph_group_column")
                    with config_cols[1]:
                        error_column = st.selectbox("Error bars", options=["(none)"] + numeric_columns, key="graph_error_column")
                    with config_cols[2]:
                        separate_panels = st.toggle("Separate graphs", value=False, key="graph_dataset_separate")
                    with config_cols[3]:
                        log_x = st.toggle("Log x-axis", value=False, key="graph_dataset_log_x")
                    with config_cols[4]:
                        log_y = st.toggle("Log y-axis", value=False, key="graph_dataset_log_y")
                    smoothing_window = st.slider("Smoothing window", min_value=1, max_value=12, value=1, key="graph_dataset_smoothing")
                    dataset_fig, warnings = plot_dataset_graph(
                        source_df,
                        chart_type,
                        accent_color=theme["accent"],
                        highlight_color=theme["highlight"],
                        x_column=x_column,
                        y_columns=y_columns,
                        group_column=None if group_column == "(none)" else group_column,
                        error_column=None if error_column == "(none)" else error_column,
                        separate_panels=separate_panels,
                        log_x=log_x,
                        log_y=log_y,
                        smoothing_window=smoothing_window,
                    )
                else:
                    metric_defaults = numeric_columns[: min(2, len(numeric_columns))]
                    metric_columns = st.multiselect("Metrics", options=numeric_columns, default=metric_defaults, key="graph_metric_columns")
                    config_cols = st.columns(4)
                    with config_cols[0]:
                        group_column = st.selectbox("Group", options=["(none)"] + categorical_columns, key="graph_distribution_group")
                    with config_cols[1]:
                        separate_panels = st.toggle("Separate graphs", value=False, key="graph_distribution_separate")
                    with config_cols[2]:
                        log_x = st.toggle("Log x-axis", value=False, key="graph_distribution_log_x")
                    with config_cols[3]:
                        log_y = st.toggle("Log y-axis", value=False, key="graph_distribution_log_y")
                    dataset_fig, warnings = plot_dataset_graph(
                        source_df,
                        chart_type,
                        accent_color=theme["accent"],
                        highlight_color=theme["highlight"],
                        metric_columns=metric_columns,
                        group_column=None if group_column == "(none)" else group_column,
                        separate_panels=separate_panels,
                        log_x=log_x,
                        log_y=log_y,
                    )
                for message in warnings:
                    st.info(message)
                if dataset_fig:
                    st.pyplot(dataset_fig, width="stretch")
                    st.download_button(
                        "Download dataset graph PNG",
                        data=figure_to_png_bytes(dataset_fig),
                        file_name=f"{slugify(source_name)}_{slugify(chart_type)}.png",
                        mime="image/png",
                    )
                    plt.close(dataset_fig)
                st.dataframe(source_df.head(200), width="stretch", hide_index=True)

    with gate_tab:
        if not sources:
            st.info("No loaded tables are available for distribution design.")
        else:
            gate_source_name = st.selectbox("Distribution source", options=sorted(sources.keys()), key="distribution_source")
            gate_df = sources[gate_source_name].copy()
            numeric_columns = [column for column in gate_df.columns if pd.api.types.is_numeric_dtype(gate_df[column]) or to_numeric_series(gate_df[column]).notna().sum() > 0]
            if not numeric_columns:
                st.info("This table does not have numeric columns for distribution design.")
                st.dataframe(gate_df.head(200), width="stretch", hide_index=True)
            else:
                metric_name = st.selectbox("Primary metric", options=numeric_columns, key="distribution_metric")
                secondary_options = ["(none)"] + [column for column in numeric_columns if column != metric_name]
                secondary_metric = st.selectbox("Secondary metric", options=secondary_options, key="distribution_secondary_metric")
                metric_series = to_numeric_series(gate_df[metric_name]).dropna()
                if metric_series.empty:
                    st.info("The selected metric has no numeric values.")
                else:
                    lower_bound, upper_bound, _, _ = render_band_controls(
                        gate_df[metric_name],
                        metric_name.replace("_", " ").title(),
                        "distribution_band",
                        float(metric_series.quantile(0.1)),
                        float(metric_series.quantile(0.9)),
                    )
                    gate_mask = (to_numeric_series(gate_df[metric_name]) >= lower_bound) & (to_numeric_series(gate_df[metric_name]) <= upper_bound)
                    suite_fig = plot_distribution_suite(
                        gate_df,
                        metric_name,
                        accent_color=theme["accent"],
                        highlight_color=theme["highlight"],
                        lower_bound=lower_bound,
                        upper_bound=upper_bound,
                        highlight_mask=gate_mask,
                    )
                    if suite_fig:
                        st.pyplot(suite_fig, width="stretch")
                        plt.close(suite_fig)
                    if secondary_metric != "(none)":
                        scatter_fig = plot_gate_scatter(
                            gate_df,
                            metric_name,
                            secondary_metric,
                            gate_mask,
                            accent_color=theme["accent"],
                            highlight_color=theme["highlight"],
                        )
                        if scatter_fig:
                            st.pyplot(scatter_fig, width="stretch")
                            plt.close(scatter_fig)
                    gate_df = gate_df.assign(in_selected_band=gate_mask)
                    st.dataframe(gate_df.sort_values("in_selected_band", ascending=False).head(200), width="stretch", hide_index=True)


def render_consensus_lab(catalog: pd.DataFrame, predictions: pd.DataFrame, vote_context: pd.DataFrame) -> None:
    working = filter_dataframe(catalog)
    render_page_header(
        "Consensus Lab",
        VIEW_METADATA["Consensus Lab"]["subtitle"],
        [
            f"Rows available: {len(working):,}",
            f"Shortcut: {VIEW_METADATA['Consensus Lab']['shortcut']}",
            "Weight candidate tests and inspect the consensus output row by row.",
        ],
    )
    if working.empty:
        st.info("No test rows are available for consensus under the current slice.")
        return

    variant_options = working["variant_handle"].tolist()
    selected_variants = st.multiselect("Consensus members", options=variant_options, key="consensus_variants")
    if not selected_variants:
        st.info("Select at least two test variants to build a consensus.")
        return

    selected_rows = working[working["variant_handle"].isin(selected_variants)].copy()
    weight_metric = st.selectbox("Starting weight metric", options=["equal", "balanced_accuracy", "accuracy", "f1"], key="consensus_weight_metric")
    if weight_metric == "equal":
        selected_rows["consensus_weight"] = 1.0
    else:
        selected_rows["consensus_weight"] = to_numeric_series(selected_rows[weight_metric]).fillna(0.0)
    weight_editor = st.data_editor(
        selected_rows[["variant_handle", "consensus_weight"]].rename(columns={"consensus_weight": "weight"}),
        width="stretch",
        hide_index=True,
        key="consensus_weight_editor",
    )
    weight_map = dict(zip(weight_editor["variant_handle"], weight_editor["weight"], strict=False))

    frames = []
    for _, row in selected_rows.iterrows():
        member_predictions = predictions[predictions["comparison_key"].eq(row["comparison_key"])].copy()
        if member_predictions.empty:
            continue
        member_predictions["member"] = row["variant_handle"]
        member_predictions["weight"] = float(weight_map.get(row["variant_handle"], 1.0))
        frames.append(member_predictions)

    if not frames:
        st.info("The selected variants do not have stored prediction tables.")
        return

    combined = pd.concat(frames, ignore_index=True)
    combined["track_component"] = np.where(
        combined["track_score"].notna(),
        to_numeric_series(combined["track_score"]).fillna(0.0) * combined["weight"],
        np.where(combined["prediction"].astype(str).str.contains("track", case=False, na=False), combined["weight"], 0.0),
    )
    combined["cascade_component"] = np.where(
        combined["cascade_score"].notna(),
        to_numeric_series(combined["cascade_score"]).fillna(0.0) * combined["weight"],
        np.where(combined["prediction"].astype(str).str.contains("cascade", case=False, na=False), combined["weight"], 0.0),
    )

    consensus = (
        combined.groupby("subject_id", as_index=False)
        .agg(
            true_label=("true_label", "first"),
            weighted_track=("track_component", "sum"),
            weighted_cascade=("cascade_component", "sum"),
            member_count=("member", "nunique"),
        )
    )
    consensus["prediction"] = np.where(consensus["weighted_track"] >= consensus["weighted_cascade"], "track", "cascade")
    metrics = compute_binary_metrics(consensus)
    summary_cols = st.columns(5)
    with summary_cols[0]:
        st.metric("Subjects", metrics.get("subjects_counted", 0))
    with summary_cols[1]:
        st.metric("Accuracy", f"{metrics.get('accuracy', np.nan):.1%}" if metrics else "n/a")
    with summary_cols[2]:
        st.metric("Balanced", f"{metrics.get('balanced_accuracy', np.nan):.1%}" if metrics else "n/a")
    with summary_cols[3]:
        st.metric("F1", f"{metrics.get('f1', np.nan):.3f}" if metrics else "n/a")
    with summary_cols[4]:
        st.metric("Members", int(consensus["member_count"].max()))

    mapping_types = selected_rows["mapping_type"].dropna().astype(str).unique().tolist()
    if not vote_context.empty and len(mapping_types) == 1:
        consensus = merge_vote_context_snapshot(
            consensus,
            vote_context,
            mapping_type=mapping_types[0],
            include_true_label=False,
        )

    st.dataframe(
        consensus[
            [
                "subject_id",
                "true_label",
                "prediction",
                "weighted_track",
                "weighted_cascade",
                "member_count",
                "track_ratio",
                "vote_margin",
            ]
        ].sort_values(["weighted_track", "weighted_cascade"], ascending=[False, False]),
        width="stretch",
        hide_index=True,
    )


def render_raw_table_lab(raw_tables: dict[str, pd.DataFrame]) -> None:
    render_page_header(
        "Table Lab",
        VIEW_METADATA["Table Lab"]["subtitle"],
        [
            f"Tables loaded: {len(raw_tables):,}",
            f"Shortcut: {VIEW_METADATA['Table Lab']['shortcut']}",
            "Use this like a spreadsheet view when you need the underlying rows.",
        ],
    )

    table_name = st.selectbox("Dataset", options=sorted(raw_tables.keys()))
    table_df = raw_tables[table_name].copy()

    row_limit = st.slider("Rows to show", min_value=25, max_value=min(1000, max(25, len(table_df))), value=min(150, max(25, len(table_df))))
    search_value = st.text_input("Quick filter", placeholder="Search this table...", key="table_lab_search")
    filtered = table_df.copy()
    if search_value:
        mask = filtered.astype(str).apply(lambda column: column.str.contains(search_value, case=False, na=False))
        filtered = filtered[mask.any(axis=1)]

    filter_col, sort_col = st.columns(2)
    with filter_col:
        filter_column = st.selectbox("Filter builder column", options=["(none)"] + filtered.columns.tolist(), key="table_lab_filter_column")
    with sort_col:
        sort_column = st.selectbox("Sort column", options=["(none)"] + filtered.columns.tolist(), key="table_lab_sort_column")

    if filter_column != "(none)":
        series = filtered[filter_column]
        if pd.api.types.is_numeric_dtype(series):
            min_value = float(to_numeric_series(series).min())
            max_value = float(to_numeric_series(series).max())
            lo, hi = st.slider("Range", min_value=min_value, max_value=max_value, value=(min_value, max_value), key="table_lab_numeric_range")
            filtered = filtered[(to_numeric_series(series) >= lo) & (to_numeric_series(series) <= hi)]
        else:
            pick_values = sorted(series.dropna().astype(str).unique().tolist())
            selected_values = st.multiselect("Values", options=pick_values, default=pick_values[: min(6, len(pick_values))], key="table_lab_values")
            if selected_values:
                filtered = filtered[series.astype(str).isin(selected_values)]

    if sort_column != "(none)":
        filtered = filtered.sort_values(sort_column)
    filtered = filtered.head(row_limit)

    edited = st.data_editor(filtered, width="stretch", hide_index=True, key=f"table_lab_{table_name}")
    st.download_button(
        "Download current slice as CSV",
        data=edited.to_csv(index=False).encode("utf-8"),
        file_name=f"{table_name}_slice.csv",
        mime="text/csv",
    )
    if st.button("Write current slice to export folder", key=f"table_lab_export_{table_name}"):
        target = write_export_text(
            f"{table_name}_slice.csv",
            edited.to_csv(index=False),
            f"{table_name} slice CSV",
            subfolder="tables",
        )
        st.success(f"Wrote {target}")


def render_settings_exports_tab(catalog: pd.DataFrame, predictions: pd.DataFrame) -> None:
    render_page_header(
        "Settings & Exports",
        VIEW_METADATA["Settings & Exports"]["subtitle"],
        [
            f"Saved workspaces: {len(load_presets()):,}",
            f"Shortcut: {VIEW_METADATA['Settings & Exports']['shortcut']}",
            "Uploads, appearance, exports, and persistence live here.",
        ],
    )
    export_tab, batch_tab, notes_tab = st.tabs(["Settings", "Batch Export", "Recent Exports"])

    with export_tab:
        st.subheader("Current UI settings")
        render_workspace_controls()
        settings_payload = {key: st.session_state.get(key) for key in PERSISTED_SETTING_KEYS}
        st.code(json.dumps(settings_payload, indent=2), language="json")
        st.caption("Theme, compact mode, layout mode, and export folder are persisted automatically.")

    with batch_tab:
        working = filter_dataframe(catalog)
        prediction_slice = filter_predictions(predictions)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        batch_name = st.text_input("Batch name", value=f"batch_{timestamp}", key="batch_name")
        if st.button("Run batch export", key="run_batch_export"):
            folder_name = slugify(batch_name or f"batch_{timestamp}")
            export_dir = resolve_export_dir() / folder_name
            export_dir.mkdir(parents=True, exist_ok=True)
            (export_dir / "matching_tests.csv").write_text(working.to_csv(index=False), encoding="utf-8")
            (export_dir / "filtered_predictions.csv").write_text(prediction_slice.to_csv(index=False), encoding="utf-8")
            (export_dir / "state.json").write_text(json.dumps(capture_control_state(), indent=2), encoding="utf-8")
            append_export_log(export_dir, "Batch export folder")
            st.success(f"Wrote batch export to {export_dir}")

    with notes_tab:
        export_log = pd.DataFrame(load_json_file(EXPORT_LOG_FILE, []))
        if export_log.empty:
            st.info("No exports written yet.")
        else:
            st.dataframe(export_log, width="stretch", hide_index=True)


def main() -> None:
    st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="auto")
    ensure_state_dirs()
    saved_settings = load_json_file(SETTINGS_FILE, {})
    st.session_state.setdefault("selected_dataset_key", choose_default_dataset_key(saved_settings.get("selected_dataset_key", "")))
    workspace = resolve_current_workspace()
    if workspace is None:
        catalog = pd.DataFrame(
            columns=TEST_COLUMNS
            + [
                "source_table",
                "comparison_key",
                "variant_label",
                "confusion_matrix_path",
                "catalog_row_id",
                "variant_handle",
                "coverage",
                "user_z_threshold",
            ]
        )
        predictions = pd.DataFrame(
            columns=[
                "comparison_key",
                "method_name",
                "method_family",
                "mapping_type",
                "subset_group",
                "count_unit",
                "threshold",
                "classification_depth",
                "prediction",
                "notes",
                "user_z_threshold",
            ]
        )
        raw_tables = {}
        context_tables = {"vote_context": pd.DataFrame()}
    else:
        catalog, predictions, raw_tables, context_tables = load_catalog(
            str(workspace.summary_dir),
            str(workspace.processed_dir),
            str(workspace.confusion_dir),
        )
    initialize_session_state(catalog)
    apply_pending_restore_state()
    maybe_run_update_check()
    inject_theme()
    inject_keyboard_shortcuts()

    render_sidebar(catalog)
    render_workspace_popover()
    render_app_banner(catalog, predictions)
    render_workspace_ribbon(catalog)

    if workspace is None:
        render_page_header(
            "Welcome",
            "Upload a dataset once, save it locally inside the app, and return to the same workspace later.",
            [
                "Next step: open Settings & Exports",
                "Use the Dataset Library to save uploaded files locally",
            ],
        )
        st.info("No dataset is selected yet. Open `Settings & Exports` to upload a dataset or load one of the sample workspaces.")
        render_settings_exports_tab(catalog, predictions)
        render_status_bar(catalog, predictions, st.session_state.get("active_main_view", HOME_VIEW))
        return

    if catalog.empty:
        render_page_header(
            "Workspace Not Analyzed Yet",
            "Run analysis for the selected dataset before using the deeper comparison and plotting tools.",
            [
                f"Dataset: {workspace.label}",
                "Next step: run analysis from the ribbon or Settings & Exports",
            ],
        )
        st.info(
            f"Dataset {workspace.label} does not have loaded summary tables yet. Use `Settings & Exports` -> `Settings` to run analysis, "
            "or upload a new dataset there first."
        )
        render_settings_exports_tab(catalog, predictions)
        render_status_bar(catalog, predictions, st.session_state.get("active_main_view", HOME_VIEW))
        return

    active_view = render_main_navigation(catalog)

    if active_view == "Test Explorer":
        render_explorer(catalog, predictions, context_tables["vote_context"])
    elif active_view == "Compare":
        render_compare_tab(catalog, predictions, context_tables["vote_context"])
    elif active_view == "Sweeps":
        render_sweeps_tab(catalog)
    elif active_view == "Inspectors":
        render_inspectors_tab(predictions, raw_tables, context_tables["vote_context"])
    elif active_view == "Gold Medal Lab":
        render_gold_medal_lab(raw_tables)
    elif active_view == "Graph Studio":
        render_graph_studio(catalog, predictions, raw_tables, context_tables["vote_context"])
    elif active_view == "Consensus Lab":
        render_consensus_lab(catalog, predictions, context_tables["vote_context"])
    elif active_view == "Table Lab":
        render_raw_table_lab(raw_tables)
    else:
        render_settings_exports_tab(catalog, predictions)
    render_status_bar(catalog, predictions, active_view)


if __name__ == "__main__":
    main()

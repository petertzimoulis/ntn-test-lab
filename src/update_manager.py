from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from packaging.version import InvalidVersion, Version

from .app_state import UPDATE_DOWNLOADS_DIR, UPDATE_SCRIPT_DIR, UPDATE_STAGING_DIR, ensure_state_dirs
from .release_info import APP_NAME, APP_VERSION


def normalize_github_repo(value: str) -> str:
    return value.strip().strip("/")


def github_release_page_url(repo: str, tag: str) -> str:
    return f"https://github.com/{repo}/releases/tag/{tag}"


def github_releases_url(repo: str) -> str:
    return f"https://github.com/{repo}/releases"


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
    ensure_state_dirs()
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
    ensure_state_dirs()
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
    ensure_state_dirs()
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
    ensure_state_dirs()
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

# -*- mode: python ; coding: utf-8 -*-

import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

from src.release_info import APP_BUNDLE_ID, APP_NAME


ROOT = Path.cwd()
IS_MAC = sys.platform == "darwin"
IS_WINDOWS = sys.platform == "win32"
IS_LINUX = sys.platform.startswith("linux")

icon_path = ROOT / "assets" / "neutrino_icon.png"
if IS_MAC:
    icon_path = ROOT / "assets" / "neutrino.icns"
elif IS_WINDOWS:
    icon_path = ROOT / "assets" / "neutrino.ico"

datas = [
    (str(ROOT / "app.py"), "."),
    (str(ROOT / "data"), "data"),
    (str(ROOT / "outputs"), "outputs"),
    (str(ROOT / "src"), "src"),
    (str(ROOT / "README.md"), "."),
]

datas += collect_data_files("streamlit")
datas += collect_data_files("altair")
datas += collect_data_files("webview")
datas += copy_metadata("streamlit")
datas += copy_metadata("altair")
datas += copy_metadata("pywebview")

hiddenimports = [
    "altair.vegalite.v5",
    "altair.vegalite.v5.api",
    "streamlit.runtime.caching.storage.dummy_cache_storage",
    "streamlit.runtime.caching.storage.in_memory_cache_storage_wrapper",
    "streamlit.runtime.caching.storage.local_disk_cache_storage",
    "streamlit.web.bootstrap",
    "webview",
]

hiddenimports += collect_submodules("altair.vegalite.v5")
hiddenimports += collect_submodules("streamlit.runtime.scriptrunner")

if IS_MAC:
    hiddenimports += ["webview.platforms.cocoa"]
elif IS_WINDOWS:
    hiddenimports += ["clr", "webview.platforms.edgechromium", "webview.platforms.winforms"]
elif IS_LINUX:
    hiddenimports += ["webview.platforms.qt"]

excludes = [
    "IPython",
    "pytest",
    "qtpy",
    "sphinx",
    "tkinter",
]

if not IS_LINUX:
    excludes += [
        "PyQt5",
        "PyQt6",
        "PySide2",
        "PySide6",
    ]


a = Analysis(
    ["launcher.py"],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=IS_MAC,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(icon_path) if icon_path.exists() else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=APP_NAME,
)

if IS_MAC:
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=str(icon_path) if icon_path.exists() else None,
        bundle_identifier=APP_BUNDLE_ID,
    )

# -*- mode: python ; coding: utf-8 -*-

import sys
from pathlib import Path

from PyInstaller.utils.hooks import copy_metadata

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
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "README.md"), "."),
]
datas += copy_metadata("PySide6")

hiddenimports = []

excludes = [
    "dask",
    "h5py",
    "IPython",
    "ipykernel",
    "ipywidgets",
    "jupyter",
    "jupyter_client",
    "jupyter_console",
    "jupyter_core",
    "jupyterlab",
    "netCDF4",
    "notebook",
    "pyarrow",
    "pytest",
    "tensorboard",
    "torch",
    "torchaudio",
    "torchvision",
    "sphinx",
    "streamlit",
    "tkinter",
    "webview",
    "xarray",
]

a = Analysis(
    ["native_app.py"],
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

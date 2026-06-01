from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
APP_NAME = "Neutrino Test Lab"


def run(command: list[str]) -> None:
    subprocess.run(command, cwd=ROOT, check=True)


def pywebview_extra() -> str:
    if sys.platform == "darwin":
        return "pywebview[cocoa]"
    if sys.platform == "win32":
        return "pywebview[winforms]"
    return "pywebview[qt]"


def built_artifact_path() -> Path:
    if sys.platform == "darwin":
        return ROOT / "dist" / f"{APP_NAME}.app"
    return ROOT / "dist" / APP_NAME


def maybe_codesign_macos_app(app_path: Path) -> None:
    if sys.platform != "darwin" or not app_path.exists():
        return

    codesign = shutil.which("codesign")
    xattr = shutil.which("xattr")
    if xattr:
        subprocess.run([xattr, "-cr", str(app_path)], cwd=ROOT, check=False)
    if codesign:
        result = subprocess.run([codesign, "--force", "--deep", "--sign", "-", str(app_path)], cwd=ROOT, check=False)
        if result.returncode != 0:
            print("Warning: ad-hoc codesign did not complete cleanly.", file=sys.stderr)


def main() -> None:
    run([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    run([sys.executable, "-m", "pip", "install", "pyinstaller", pywebview_extra()])
    run([sys.executable, "scripts/generate_icon.py"])
    run([sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm", "Neutrino Test Lab.spec"])

    artifact_path = built_artifact_path()
    maybe_codesign_macos_app(artifact_path)

    print()
    print("Built desktop artifact:")
    print(f"  {artifact_path}")


if __name__ == "__main__":
    main()

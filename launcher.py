from __future__ import annotations

import multiprocessing
import queue
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import webview

from src.release_info import APP_NAME


def get_project_root() -> Path:
    if getattr(sys, "frozen", False):
        bundle_root = getattr(sys, "_MEIPASS", None)
        if bundle_root:
            return Path(bundle_root)
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def find_open_port(preferred_port: int = 8501) -> int:
    for port in (preferred_port, 8502, 8503, 8504):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def patch_streamlit_static_dir(root: Path) -> None:
    from streamlit import file_util

    static_dir = root / "streamlit" / "static"
    if static_dir.exists():
        file_util.get_static_dir = lambda: str(static_dir)


def run_streamlit_server(root_str: str, port: int) -> None:
    root = Path(root_str)
    app_path = root / "app.py"

    from streamlit import config
    from streamlit.web import bootstrap

    patch_streamlit_static_dir(root)
    bootstrap._set_up_signal_handler = lambda server: None
    config.set_option("global.developmentMode", False)
    config.set_option("server.headless", True)
    config.set_option("server.port", port)
    config.set_option("server.address", "127.0.0.1")
    config.set_option("server.fileWatcherType", "none")
    config.set_option("browser.gatherUsageStats", False)

    bootstrap.run(
        str(app_path),
        False,
        [],
        {
            "global.developmentMode": False,
            "server.port": port,
            "server.address": "127.0.0.1",
            "server.headless": True,
            "server.fileWatcherType": "none",
            "browser.gatherUsageStats": False,
        },
    )


def wait_for_streamlit(port: int, timeout_seconds: float = 45.0) -> bool:
    deadline = time.time() + timeout_seconds
    health_url = f"http://127.0.0.1:{port}/_stcore/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=1.5) as response:
                if response.status == 200:
                    return True
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(0.25)
    return False


def main() -> None:
    multiprocessing.freeze_support()

    root = get_project_root()
    port = find_open_port()
    startup_errors: queue.Queue[BaseException] = queue.Queue()

    def server_runner() -> None:
        try:
            run_streamlit_server(str(root), port)
        except BaseException as exc:  # noqa: BLE001
            startup_errors.put(exc)

    server_thread = threading.Thread(
        target=server_runner,
        name="streamlit-server",
        daemon=True,
    )
    server_thread.start()

    while server_thread.is_alive():
        try:
            raise startup_errors.get_nowait()
        except queue.Empty:
            if wait_for_streamlit(port, timeout_seconds=0.35):
                break
    else:
        try:
            raise startup_errors.get_nowait()
        except queue.Empty as exc:
            raise RuntimeError("The desktop app server exited before it became ready.") from exc

    if not wait_for_streamlit(port, timeout_seconds=3.0):
        try:
            raise startup_errors.get_nowait()
        except queue.Empty as exc:
            raise RuntimeError("Timed out while starting the desktop app server.") from exc

    url = f"http://127.0.0.1:{port}"
    icon_path = root / "assets" / "neutrino_icon.png"
    window = webview.create_window(
        APP_NAME,
        url,
        width=1500,
        height=980,
        min_size=(1100, 760),
        background_color="#F4F8F7",
        icon=str(icon_path) if icon_path.exists() else None,
        text_select=True,
    )

    try:
        webview.start(debug=False, private_mode=True)
    finally:
        # The Streamlit server is running on a daemon thread and will exit
        # automatically when the app process closes.
        pass


if __name__ == "__main__":
    main()

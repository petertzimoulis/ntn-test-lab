from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from .app_state import CUSTOM_DATASETS_DIR, ROOT, ensure_state_dirs, load_json_file, save_json_file
from .dataset_workspaces import DatasetWorkspace, built_in_dataset_workspaces, slugify_dataset_key
from .load_data import SUPPORTED_INPUT_SUFFIXES, discover_input_files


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
    ensure_state_dirs()
    workspaces = built_in_dataset_workspaces(ROOT) if include_built_ins else {}
    for manifest in sorted(CUSTOM_DATASETS_DIR.glob("*/workspace.json")):
        payload = load_json_file(manifest, {})
        if not isinstance(payload, dict):
            continue
        workspace = deserialize_workspace(payload)
        if workspace is not None:
            workspaces[workspace.key] = workspace
    return workspaces


def custom_dataset_keys() -> list[str]:
    keys: list[str] = []
    for manifest in sorted(CUSTOM_DATASETS_DIR.glob("*/workspace.json"), key=lambda path: path.stat().st_mtime, reverse=True):
        payload = load_json_file(manifest, {})
        if isinstance(payload, dict) and payload.get("key"):
            keys.append(str(payload["key"]))
    return keys


def choose_default_dataset_key(saved_key: str | None = None, include_built_ins: bool = True) -> str:
    workspaces = load_dataset_workspaces(include_built_ins=include_built_ins)
    if saved_key and saved_key in workspaces and (include_built_ins or saved_key not in built_in_workspace_keys()):
        return saved_key
    custom_keys = [key for key in custom_dataset_keys() if key in workspaces]
    if custom_keys:
        return custom_keys[0]
    if workspaces:
        return sorted(workspaces, key=lambda key: workspaces[key].label.lower())[0]
    return ""


def dataset_status(workspace: DatasetWorkspace) -> tuple[int, int]:
    raw_files = (
        len(
            [
                path
                for path in workspace.raw_dir.rglob("*")
                if path.is_file() and path.suffix.lower() in SUPPORTED_INPUT_SUFFIXES
            ]
        )
        if workspace.raw_dir.exists()
        else 0
    )
    summary_files = len(list(workspace.summary_dir.glob("*.csv"))) if workspace.summary_dir.exists() else 0
    return raw_files, summary_files


def validate_workspace_inputs(workspace: DatasetWorkspace) -> None:
    discover_input_files(workspace.raw_dir)


def dataset_has_results(workspace: DatasetWorkspace) -> bool:
    return (workspace.summary_dir / "method_comparison.csv").exists()


def workspace_origin_label(dataset_key: str) -> str:
    return "Sample dataset" if dataset_key in built_in_workspace_keys() else "Imported dataset"


def _relative_upload_target(source_path: Path, source_root: Path) -> Path:
    relative_path = source_path.relative_to(source_root)
    if len(relative_path.parts) <= 1:
        return relative_path
    return Path(*relative_path.parts[-2:])


def _unique_target_path(raw_dir: Path, preferred_relative_path: Path) -> Path:
    candidate = raw_dir / preferred_relative_path
    if not candidate.exists():
        return candidate

    stem = preferred_relative_path.stem
    suffix = preferred_relative_path.suffix
    parent = preferred_relative_path.parent
    for index in range(2, 1000):
        deduped = parent / f"{stem}_{index}{suffix}"
        candidate = raw_dir / deduped
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not create a unique import path for {preferred_relative_path.name}.")


def _copy_dataset_tree(source_root: Path, raw_dir: Path) -> list[str]:
    copied: list[str] = []
    for source_path in sorted(source_root.rglob("*")):
        if not source_path.is_file() or source_path.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES:
            continue
        relative_path = _relative_upload_target(source_path, source_root)
        target_path = _unique_target_path(raw_dir, relative_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)
        copied.append(str(target_path.relative_to(raw_dir)))
    return copied


def add_files_to_workspace_raw(workspace: DatasetWorkspace, file_paths: list[Path]) -> list[str]:
    source_files = [Path(path).expanduser().resolve() for path in file_paths if Path(path).expanduser().resolve().is_file()]
    copied_files: list[str] = []
    for source_path in source_files:
        if source_path.suffix.lower() not in SUPPORTED_INPUT_SUFFIXES:
            continue
        preferred_relative_path = Path(source_path.parent.name or "files") / source_path.name
        target_path = _unique_target_path(workspace.raw_dir, preferred_relative_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)
        copied_files.append(str(target_path.relative_to(workspace.raw_dir)))
    return copied_files


def _create_dataset_workspace(key: str, label: str) -> tuple[DatasetWorkspace, Path]:
    base_dir = CUSTOM_DATASETS_DIR / key
    raw_dir = base_dir / "raw"
    processed_dir = base_dir / "processed"
    outputs_root = base_dir / "outputs"
    if base_dir.exists():
        shutil.rmtree(base_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs_root.mkdir(parents=True, exist_ok=True)
    workspace = DatasetWorkspace(
        key=key,
        label=label.strip() or key,
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        outputs_root=outputs_root,
    )
    return workspace, base_dir


def _finalize_imported_workspace(workspace: DatasetWorkspace, base_dir: Path, manifest_extra: dict[str, Any]) -> DatasetWorkspace:
    input_ready = True
    input_error = ""
    try:
        discover_input_files(workspace.raw_dir)
    except Exception as exc:
        input_ready = False
        input_error = str(exc)

    save_json_file(
        custom_dataset_manifest_path(workspace.key),
        serialize_workspace(
            workspace,
            extra={
                **manifest_extra,
                "input_ready": input_ready,
                "input_error": input_error,
            },
        ),
    )
    return workspace


def import_dataset_folder(upload_name: str, folder_path: Path) -> DatasetWorkspace:
    ensure_state_dirs()
    source_root = folder_path.expanduser().resolve()
    if not source_root.exists() or not source_root.is_dir():
        raise ValueError("Choose a folder that contains the raw dataset files.")

    key = slugify_dataset_key(upload_name)
    workspace, base_dir = _create_dataset_workspace(key, upload_name)
    copied_files = _copy_dataset_tree(source_root, workspace.raw_dir)
    if not copied_files:
        shutil.rmtree(base_dir, ignore_errors=True)
        raise ValueError("The selected folder did not contain any CSV or Excel files to import.")
    return _finalize_imported_workspace(
        workspace,
        base_dir,
        {
            "dataset_type": "folder_import",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "source_folder": str(source_root),
            "uploaded_files": copied_files,
        },
    )


def import_dataset_files(upload_name: str, file_paths: list[Path]) -> DatasetWorkspace:
    ensure_state_dirs()
    source_files = [Path(path).expanduser().resolve() for path in file_paths if Path(path).expanduser().resolve().is_file()]
    if not source_files:
        raise ValueError("Choose at least one raw dataset file to import.")

    key = slugify_dataset_key(upload_name)
    workspace, base_dir = _create_dataset_workspace(key, upload_name)
    copied_files: list[str] = []
    for source_path in source_files:
        preferred_relative_path = Path(source_path.parent.name or "files") / source_path.name
        target_path = _unique_target_path(workspace.raw_dir, preferred_relative_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, target_path)
        copied_files.append(str(target_path.relative_to(workspace.raw_dir)))

    return _finalize_imported_workspace(
        workspace,
        base_dir,
        {
            "dataset_type": "file_import",
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "uploaded_files": copied_files,
        },
    )


def delete_uploaded_dataset(dataset_key: str) -> None:
    target_dir = CUSTOM_DATASETS_DIR / dataset_key
    if target_dir.exists():
        shutil.rmtree(target_dir)

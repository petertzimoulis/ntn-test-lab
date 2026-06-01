from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DatasetWorkspace:
    key: str
    label: str
    raw_dir: Path
    processed_dir: Path
    outputs_root: Path

    @property
    def summary_dir(self) -> Path:
        return self.outputs_root / "summary_tables"

    @property
    def confusion_dir(self) -> Path:
        return self.outputs_root / "confusion_matrices"

    @property
    def figures_dir(self) -> Path:
        return self.outputs_root / "figures"


def slugify_dataset_key(value: str) -> str:
    text = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return text or "custom_dataset"


def built_in_dataset_workspaces(project_root: Path) -> dict[str, DatasetWorkspace]:
    dataset_2 = DatasetWorkspace(
        key="dataset_2_0",
        label="2.0",
        raw_dir=project_root / "data" / "raw",
        processed_dir=project_root / "data" / "processed",
        outputs_root=project_root / "outputs",
    )
    dataset_3 = DatasetWorkspace(
        key="dataset_3_0",
        label="3.0",
        raw_dir=project_root / "data" / "datasets" / "3.0" / "raw",
        processed_dir=project_root / "data" / "processed" / "dataset_3_0",
        outputs_root=project_root / "outputs" / "datasets" / "dataset_3_0",
    )
    return {workspace.key: workspace for workspace in (dataset_2, dataset_3)}


def make_custom_workspace(project_root: Path, raw_dir: Path, dataset_name: str | None = None) -> DatasetWorkspace:
    raw_path = raw_dir.expanduser().resolve()
    label = (dataset_name or raw_path.name or "Custom").strip() or "Custom"
    key = slugify_dataset_key(label)
    return DatasetWorkspace(
        key=key,
        label=label,
        raw_dir=raw_path,
        processed_dir=project_root / "data" / "processed" / key,
        outputs_root=project_root / "outputs" / "datasets" / key,
    )


def ensure_workspace_dirs(workspace: DatasetWorkspace) -> None:
    workspace.raw_dir.mkdir(parents=True, exist_ok=True)
    workspace.processed_dir.mkdir(parents=True, exist_ok=True)
    workspace.summary_dir.mkdir(parents=True, exist_ok=True)
    workspace.confusion_dir.mkdir(parents=True, exist_ok=True)
    workspace.figures_dir.mkdir(parents=True, exist_ok=True)


from __future__ import annotations

import sys
import traceback
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, QObject, QThread, QTimer, Qt, QUrl, Signal
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFont, QIcon, QPainter, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from src.app_state import ROOT, SETTINGS_FILE, ensure_state_dirs, load_json_file, save_json_file
from src.catalog_loader import CatalogBundle, load_catalog
from src.load_data import (
    InputMappingConfig,
    infer_import_type,
    list_input_candidates,
    load_input_mapping_config,
    save_input_mapping_config,
)
from src.result_variants import build_live_threshold_rows, supports_live_threshold
from src.release_info import APP_NAME, APP_VERSION, DEFAULT_BETA_RELEASE_TAG, DEFAULT_GITHUB_REPO
from src.run_analysis import run_analysis_for_workspace
from src.update_manager import (
    build_update_status,
    download_update_asset,
    github_releases_url,
    launch_installer_for_staged_update,
    normalize_github_repo,
    stage_downloaded_update,
)
from src.visualization_studio import figure_to_png_bytes, to_numeric_series
from src.visualization_tab import VisualizationStudioWidget
from src.workspace_registry import (
    add_files_to_workspace_raw,
    choose_default_dataset_key,
    dataset_has_results,
    dataset_status,
    delete_uploaded_dataset,
    import_dataset_files,
    import_dataset_folder,
    load_dataset_workspaces,
    validate_workspace_inputs,
    workspace_origin_label,
)


SETTINGS_DEFAULTS = {
    "selected_dataset_key": "",
    "github_repo": DEFAULT_GITHUB_REPO,
    "beta_release_tag": DEFAULT_BETA_RELEASE_TAG,
    "check_updates_on_launch": True,
    "auto_download_updates": True,
}

SUMMARY_TRACK_COLUMN_HINTS = {"tracks", "track_votes", "track vote count", "track count"}
SUMMARY_CASCADE_COLUMN_HINTS = {"cascades", "cascade_votes", "cascade vote count", "cascade count"}

RESULT_METRIC_COLUMNS = [
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "track_recall",
    "cascade_recall",
    "coverage",
    "subjects_counted",
    "subjects_skipped",
    "eligible_subjects",
]

RESULT_FILTER_PRIORITY = [
    "method_name",
    "mapping_type",
    "subset_group",
    "count_unit",
    "threshold",
    "minimum_total_votes_required",
    "minimum_vote_margin_required",
    "bayesian_prior_strength",
    "vote_gate_type",
    "classification_depth",
    "raw_classification_cap_per_video",
    "user_z_threshold",
    "selection_size",
    "source_table",
]

RESULT_FILTER_EXCLUDED = {
    "catalog_row_id",
    "comparison_key",
    "variant_label",
    "variant_handle",
    "confusion_matrix_path",
    "notes",
    "TP",
    "FP",
    "FN",
    "TN",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "matrix_counts_json",
    "recommended_reason",
    "warning_flag",
}

RESULT_STARTER_FAMILY_PRIORITY = [
    ("Best Overall", "Meta Analysis"),
    ("Reducer Style", "Reducer-Style Weighted Vote"),
    ("Track Ratio Sweep", "Summary Export Track Ratio Threshold"),
    ("Bayesian Sweep", "Summary Export Bayesian-Smoothed Track Ratio"),
    ("Margin Gate Sweep", "Summary Export Margin-Gated Majority Vote"),
    ("Majority Vote", "Summary Export Majority Vote"),
]

RESULT_QUICK_FILTER_PRESETS = [
    ("Broad only", "mapping_type", "equals", "broad"),
    ("Strict only", "mapping_type", "equals", "strict"),
    ("Full dataset only", "vote_gate_type", "equals", "none"),
    ("Threshold >= 0.50", "threshold", ">=", "0.50"),
    ("Balanced acc >= 0.55", "balanced_accuracy", ">=", "0.55"),
    ("Min votes >= 8", "minimum_total_votes_required", ">=", "8"),
    ("Min votes >= 12", "minimum_total_votes_required", ">=", "12"),
    ("Margin-gated only", "vote_gate_type", "equals", "minimum_margin"),
    ("Margin >= 0.20", "minimum_vote_margin_required", ">=", "0.20"),
    ("Bayes prior >= 3", "bayesian_prior_strength", ">=", "3"),
]

CUSTOM_FILTER_OPERATORS = [
    "contains",
    "equals",
    "not equals",
    ">=",
    "<=",
    ">",
    "<",
    "is empty",
    "is not empty",
]

CUSTOM_FILTER_EXCLUDED = {
    "catalog_row_id",
    "comparison_key",
    "variant_label",
    "variant_handle",
    "confusion_matrix_path",
    "matrix_counts_json",
    "label_order_json",
}


class DataFrameTableModel(QAbstractTableModel):
    def __init__(self) -> None:
        super().__init__()
        self._frame = pd.DataFrame()

    def set_frame(self, frame: pd.DataFrame) -> None:
        self.beginResetModel()
        self._frame = frame.reset_index(drop=True).copy() if frame is not None else pd.DataFrame()
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._frame.index)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:
        if parent.isValid():
            return 0
        return len(self._frame.columns)

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole) -> str | None:
        if not index.isValid() or role not in (Qt.DisplayRole, Qt.ToolTipRole):
            return None
        value = self._frame.iat[index.row(), index.column()]
        if pd.isna(value):
            return ""
        if isinstance(value, float):
            return f"{value:.4f}".rstrip("0").rstrip(".")
        return str(value)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole) -> str | None:
        if role != Qt.DisplayRole:
            return None
        if orientation == Qt.Horizontal:
            return str(self._frame.columns[section]) if section < len(self._frame.columns) else None
        return str(section + 1)

    def row_series(self, row_index: int) -> pd.Series:
        if row_index < 0 or row_index >= len(self._frame.index):
            return pd.Series(dtype=object)
        return self._frame.iloc[row_index]


class NumericFilterControl(QWidget):
    changed = Signal()

    def __init__(self) -> None:
        super().__init__()
        self._values: list[float] = []
        self._minimum = 0.0
        self._maximum = 0.0
        self._step = 0.01
        self.mode = "discrete"

        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.any_box = QCheckBox("Any")
        self.any_box.setChecked(True)
        self.any_box.toggled.connect(self._any_toggled)
        layout.addWidget(self.any_box)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 0)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._slider_changed)
        layout.addWidget(self.slider, stretch=1)

        self.spin = QDoubleSpinBox()
        self.spin.setDecimals(4)
        self.spin.setRange(-1000000, 1000000)
        self.spin.setEnabled(False)
        self.spin.valueChanged.connect(self._spin_changed)
        layout.addWidget(self.spin)

    def set_values(self, values: list[float], current: float | None = None, allow_any: bool = True) -> None:
        self.mode = "discrete"
        self._values = values
        self.any_box.blockSignals(True)
        self.any_box.setChecked(allow_any)
        self.any_box.blockSignals(False)
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        self.slider.setRange(0, max(len(values) - 1, 0))
        if values:
            decimals = 0 if all(float(v).is_integer() for v in values) else 4
            self.spin.setDecimals(decimals)
            self.spin.setRange(min(values), max(values))
            self.spin.setSingleStep(1.0 if decimals == 0 else 0.01)
            selected = current if current is not None else values[0]
            index = min(range(len(values)), key=lambda idx: abs(values[idx] - selected))
            self.slider.setValue(index)
            self.spin.setValue(values[index])
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)
        self._any_toggled(self.any_box.isChecked())

    def set_range(
        self,
        minimum: float,
        maximum: float,
        current: float | None = None,
        *,
        step: float = 0.01,
        allow_any: bool = False,
    ) -> None:
        self.mode = "continuous"
        self._values = []
        self._minimum = float(minimum)
        self._maximum = float(max(maximum, minimum))
        self._step = max(float(step), 1e-6)
        span = self._maximum - self._minimum

        decimals = 0
        probe = self._step
        while decimals < 4 and not float(probe).is_integer():
            probe *= 10
            decimals += 1

        self.any_box.blockSignals(True)
        self.any_box.setChecked(allow_any)
        self.any_box.blockSignals(False)
        self.slider.blockSignals(True)
        self.spin.blockSignals(True)
        self.slider.setRange(0, 1000)
        self.spin.setDecimals(decimals)
        self.spin.setRange(self._minimum, self._maximum)
        self.spin.setSingleStep(self._step)
        selected = self._clamp_continuous_value(current if current is not None else self._minimum)
        slider_value = 0 if span <= 0 else int(round(((selected - self._minimum) / span) * 1000))
        self.slider.setValue(slider_value)
        self.spin.setValue(selected)
        self.slider.blockSignals(False)
        self.spin.blockSignals(False)
        self._any_toggled(self.any_box.isChecked())

    def _any_toggled(self, checked: bool) -> None:
        active = not checked and (bool(self._values) or self.mode == "continuous")
        self.slider.setEnabled(active)
        self.spin.setEnabled(active)
        self.changed.emit()

    def _slider_changed(self, index: int) -> None:
        self.spin.blockSignals(True)
        if self.mode == "discrete":
            if 0 <= index < len(self._values):
                self.spin.setValue(self._values[index])
        else:
            self.spin.setValue(self._continuous_value_for_slider(index))
        self.spin.blockSignals(False)
        self.changed.emit()

    def _spin_changed(self, value: float) -> None:
        self.slider.blockSignals(True)
        if self.mode == "discrete":
            if self._values:
                index = min(range(len(self._values)), key=lambda idx: abs(self._values[idx] - value))
                self.slider.setValue(index)
        else:
            span = self._maximum - self._minimum
            clamped = self._clamp_continuous_value(value)
            slider_value = 0 if span <= 0 else int(round(((clamped - self._minimum) / span) * 1000))
            self.slider.setValue(slider_value)
        self.slider.blockSignals(False)
        self.changed.emit()

    def current_value(self) -> float | None:
        if self.any_box.isChecked():
            return None
        if self.mode == "continuous":
            return float(self.spin.value())
        if not self._values:
            return None
        return float(self.spin.value())

    def _continuous_value_for_slider(self, index: int) -> float:
        span = self._maximum - self._minimum
        if span <= 0:
            return self._minimum
        raw_value = self._minimum + (index / 1000.0) * span
        return self._clamp_continuous_value(raw_value)

    def _clamp_continuous_value(self, value: float | None) -> float:
        candidate = self._minimum if value is None else float(value)
        if self._step > 0:
            steps = round((candidate - self._minimum) / self._step)
            candidate = self._minimum + (steps * self._step)
        return min(max(candidate, self._minimum), self._maximum)


class ResultCustomFilterRow(QWidget):
    changed = Signal()
    remove_requested = Signal(QWidget)

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)

        self.column_combo = QComboBox()
        self.column_combo.setMinimumWidth(180)
        self.column_combo.currentIndexChanged.connect(lambda *_args: self.changed.emit())
        layout.addWidget(self.column_combo, stretch=2)

        self.operator_combo = QComboBox()
        self.operator_combo.addItems(CUSTOM_FILTER_OPERATORS)
        self.operator_combo.currentIndexChanged.connect(self._sync_value_state)
        self.operator_combo.currentIndexChanged.connect(lambda *_args: self.changed.emit())
        layout.addWidget(self.operator_combo, stretch=1)

        self.value_input = QLineEdit()
        self.value_input.setPlaceholderText("type a value")
        self.value_input.textChanged.connect(lambda *_args: self.changed.emit())
        layout.addWidget(self.value_input, stretch=2)

        remove_button = QPushButton("Remove")
        remove_button.clicked.connect(lambda: self.remove_requested.emit(self))
        layout.addWidget(remove_button)

    def _sync_value_state(self) -> None:
        operator = self.operator_combo.currentText().strip()
        needs_value = operator not in {"is empty", "is not empty"}
        self.value_input.setEnabled(needs_value)
        if not needs_value:
            self.value_input.clear()

    def set_columns(self, columns: list[str], current: str | None = None) -> None:
        current_column = current or self.column_combo.currentText()
        self.column_combo.blockSignals(True)
        self.column_combo.clear()
        self.column_combo.addItems(columns)
        self.column_combo.blockSignals(False)
        if current_column and current_column in columns:
            self.column_combo.setCurrentText(current_column)

    def configure(self, column: str, operator: str, value: str = "") -> None:
        if column:
            self.set_columns([self.column_combo.itemText(index) for index in range(self.column_combo.count())], current=column)
        if operator in CUSTOM_FILTER_OPERATORS:
            self.operator_combo.setCurrentText(operator)
        self.value_input.setText(value)
        self._sync_value_state()

    def snapshot(self) -> dict[str, str]:
        return {
            "column": self.column_combo.currentText().strip(),
            "operator": self.operator_combo.currentText().strip(),
            "value": self.value_input.text().strip(),
        }

    def is_active(self) -> bool:
        operator = self.operator_combo.currentText().strip()
        if operator in {"is empty", "is not empty"}:
            return bool(self.column_combo.currentText().strip())
        return bool(self.column_combo.currentText().strip() and self.value_input.text().strip())


class DatasetSetupDialog(QDialog):
    def __init__(self, workspace: Any, error_text: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.workspace = workspace
        self.error_text = error_text.strip()
        self.candidates = list_input_candidates(workspace.raw_dir)
        self.saved_mapping = load_input_mapping_config(workspace.raw_dir)
        self.candidate_map = {candidate.relative_path: candidate for candidate in self.candidates}

        self.setWindowTitle("Dataset setup")
        self.setModal(True)
        self.setMinimumSize(720, 540)
        self.resize(920, 700)

        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        intro = QLabel(
            "The app tried to identify the dataset files automatically. "
            "If a file or column was missed, map it here and future runs will reuse these choices."
        )
        intro.setWordWrap(True)
        layout.addWidget(intro)

        if self.error_text:
            error_box = QTextEdit()
            error_box.setReadOnly(True)
            error_box.setPlainText(self.error_text)
            error_box.setMinimumHeight(72)
            error_box.setMaximumHeight(120)
            layout.addWidget(error_box)

        self.import_type_combo = QComboBox()
        self.import_type_combo.addItem("Per-user votes (raw classifications export)", "per_user_votes")
        self.import_type_combo.addItem("Per-video summary (Track/Cascade votes per video)", "per_video_summary")
        saved_import_type = self.saved_mapping.import_type or infer_import_type(workspace.raw_dir, self.saved_mapping)
        saved_index = self.import_type_combo.findData(saved_import_type)
        if saved_index >= 0:
            self.import_type_combo.setCurrentIndex(saved_index)
        import_type_form = QFormLayout()
        import_type_form.addRow("Setup type", self.import_type_combo)
        layout.addLayout(import_type_form)

        file_group = QGroupBox("File roles")
        file_group_layout = QVBoxLayout(file_group)
        self.classifications_file_combo = self._build_file_combo("classifications")
        self.truth_file_combo = self._build_file_combo("truth")
        self.subjects_file_combo = self._build_file_combo("subjects", optional=True)
        self.workflows_file_combo = self._build_file_combo("workflows", optional=True)
        self.summary_file_combo = self._build_file_combo("prepared_subject_table")

        self.per_user_file_panel = QWidget()
        per_user_file_form = QFormLayout(self.per_user_file_panel)
        per_user_file_form.addRow("Classifications file", self.classifications_file_combo)
        per_user_file_form.addRow("Truth/prepared table", self.truth_file_combo)
        per_user_file_form.addRow("Subjects file", self.subjects_file_combo)
        per_user_file_form.addRow("Workflows file", self.workflows_file_combo)
        file_group_layout.addWidget(self.per_user_file_panel)

        self.per_video_file_panel = QWidget()
        per_video_file_form = QFormLayout(self.per_video_file_panel)
        per_video_file_form.addRow("Video summary file", self.summary_file_combo)
        per_video_file_form.addRow("Truth/prepared table", self.truth_file_combo)
        file_group_layout.addWidget(self.per_video_file_panel)

        add_files_row = QHBoxLayout()
        add_files_button = QPushButton("Add missing files…")
        add_files_button.clicked.connect(self.add_missing_files)
        add_files_row.addWidget(add_files_button)
        add_files_row.addStretch(1)
        file_group_layout.addLayout(add_files_row)
        layout.addWidget(file_group)

        column_group = QGroupBox("Column mapping")
        column_group_layout = QVBoxLayout(column_group)
        self.annotations_column_combo = QComboBox()
        self.classification_subject_column_combo = QComboBox()
        self.truth_label_column_combo = QComboBox()
        self.truth_subject_column_combo = QComboBox()
        self.summary_track_votes_column_combo = QComboBox()
        self.summary_cascade_votes_column_combo = QComboBox()
        self.summary_track_ratio_column_combo = QComboBox()

        self.per_user_column_panel = QWidget()
        per_user_column_form = QFormLayout(self.per_user_column_panel)
        per_user_column_form.addRow("Annotations column", self.annotations_column_combo)
        per_user_column_form.addRow("Classification subject-id column", self.classification_subject_column_combo)
        per_user_column_form.addRow("Truth label column", self.truth_label_column_combo)
        per_user_column_form.addRow("Truth subject-id column", self.truth_subject_column_combo)
        column_group_layout.addWidget(self.per_user_column_panel)

        self.per_video_column_panel = QWidget()
        per_video_column_form = QFormLayout(self.per_video_column_panel)
        per_video_column_form.addRow("Track votes column", self.summary_track_votes_column_combo)
        per_video_column_form.addRow("Cascade votes column", self.summary_cascade_votes_column_combo)
        per_video_column_form.addRow("Track ratio column", self.summary_track_ratio_column_combo)
        per_video_column_form.addRow("Truth label column", self.truth_label_column_combo)
        per_video_column_form.addRow("Video/subject id column", self.truth_subject_column_combo)
        column_group_layout.addWidget(self.per_video_column_panel)
        layout.addWidget(column_group)

        preview_group = QGroupBox("File preview")
        preview_layout = QVBoxLayout(preview_group)
        preview_controls = QHBoxLayout()
        preview_controls.addWidget(QLabel("Preview"))
        self.preview_role_combo = QComboBox()
        self.preview_role_combo.addItem("Classifications file", "classifications")
        self.preview_role_combo.addItem("Truth/prepared table", "truth")
        self.preview_role_combo.addItem("Video summary file", "prepared_subject_table")
        self.preview_role_combo.addItem("Subjects file", "subjects")
        self.preview_role_combo.addItem("Workflows file", "workflows")
        self.preview_role_combo.currentIndexChanged.connect(self.refresh_preview_table)
        preview_controls.addWidget(self.preview_role_combo)
        preview_controls.addStretch(1)
        preview_layout.addLayout(preview_controls)

        self.preview_columns_label = QLabel("Columns: none")
        self.preview_columns_label.setWordWrap(True)
        preview_layout.addWidget(self.preview_columns_label)

        self.preview_table = QTableWidget(0, 0)
        self.preview_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.preview_table.setSelectionMode(QTableWidget.NoSelection)
        self.preview_table.verticalHeader().setVisible(False)
        self.preview_table.setMinimumHeight(140)
        preview_layout.addWidget(self.preview_table)
        layout.addWidget(preview_group, stretch=1)

        category_group = QGroupBox("Optional truth-category override")
        category_form = QFormLayout(category_group)
        self.track_value_input = QLineEdit(self.saved_mapping.truth_track_value or "")
        self.cascade_value_input = QLineEdit(self.saved_mapping.truth_cascade_value or "")
        self.track_value_input.setPlaceholderText("Example: Track or 1")
        self.cascade_value_input.setPlaceholderText("Example: Cascade or 2")
        category_form.addRow("Track value", self.track_value_input)
        category_form.addRow("Cascade value", self.cascade_value_input)
        layout.addWidget(category_group)

        self.note_label = QLabel()
        self.note_label.setWordWrap(True)
        layout.addWidget(self.note_label)

        button_box = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        button_box.button(QDialogButtonBox.Ok).setText("Save and retry")
        button_box.accepted.connect(self.accept)
        button_box.rejected.connect(self.reject)
        layout.addWidget(button_box)

        self.import_type_combo.currentIndexChanged.connect(self.refresh_mode_ui)
        self.classifications_file_combo.currentIndexChanged.connect(self.refresh_column_options)
        self.truth_file_combo.currentIndexChanged.connect(self.refresh_column_options)
        self.summary_file_combo.currentIndexChanged.connect(self.refresh_column_options)
        self.subjects_file_combo.currentIndexChanged.connect(self.refresh_preview_table)
        self.workflows_file_combo.currentIndexChanged.connect(self.refresh_preview_table)
        self.refresh_mode_ui()

    def _build_file_combo(self, role: str, optional: bool = False) -> QComboBox:
        combo = QComboBox()
        combo.addItem("(auto-detect)" if optional else "(choose or use auto-detect)", "")
        for candidate in self.candidates:
            combo.addItem(candidate.relative_path, candidate.relative_path)
        preferred = getattr(self.saved_mapping, role, None) or self._best_candidate_path(role)
        if preferred:
            index = combo.findData(preferred)
            if index >= 0:
                combo.setCurrentIndex(index)
        return combo

    def _best_candidate_path(self, role: str) -> str:
        if role == "prepared_subject_table":
            path = getattr(self.saved_mapping, "prepared_subject_table", None)
            if path:
                return str(path)
            discovered = next(
                (
                    candidate.relative_path
                    for candidate in self.candidates
                    if {"tracks", "cascades", "interaction type"}.issubset({column.strip().lower() for column in candidate.columns})
                ),
                "",
            )
            return discovered
        best_path = ""
        best_score = 0
        for candidate in self.candidates:
            score = candidate.role_scores.get(role, 0)
            if score > best_score:
                best_score = score
                best_path = candidate.relative_path
        return best_path

    def _columns_for_file(self, relative_path: str) -> list[str]:
        candidate = self.candidate_map.get(relative_path)
        return candidate.columns if candidate is not None else []

    def _normalized_columns_for_file(self, relative_path: str) -> set[str]:
        return {
            column.strip().lower().replace(" ", "_")
            for column in self._columns_for_file(relative_path)
        }

    def _set_column_combo(self, combo: QComboBox, columns: list[str], current: str | None) -> None:
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("(auto-detect)", "")
        for column in columns:
            combo.addItem(column, column)
        if current:
            index = combo.findData(current)
            if index >= 0:
                combo.setCurrentIndex(index)
        combo.blockSignals(False)

    def _combo_for_role(self, role: str) -> QComboBox:
        combo_map = {
            "classifications": self.classifications_file_combo,
            "truth": self.truth_file_combo,
            "prepared_subject_table": self.summary_file_combo,
            "subjects": self.subjects_file_combo,
            "workflows": self.workflows_file_combo,
        }
        return combo_map[role]

    def selected_import_type(self) -> str:
        value = self.import_type_combo.currentData()
        return str(value or "per_user_votes")

    def refresh_mode_ui(self) -> None:
        is_per_video = self.selected_import_type() == "per_video_summary"
        self.per_user_file_panel.setVisible(not is_per_video)
        self.per_video_file_panel.setVisible(is_per_video)
        self.per_user_column_panel.setVisible(not is_per_video)
        self.per_video_column_panel.setVisible(is_per_video)
        if is_per_video:
            self.note_label.setText(
                f"Dataset raw folder: {self.workspace.raw_dir}\n"
                "Use this mode for one file that already has Track and Cascade vote counts per video, plus truth if available."
            )
        else:
            self.note_label.setText(
                f"Dataset raw folder: {self.workspace.raw_dir}\n"
                "Use this mode for raw per-user classifications exports. If the classifications export is missing, add it here first."
            )

        self.preview_role_combo.blockSignals(True)
        video_index = self.preview_role_combo.findData("prepared_subject_table")
        class_index = self.preview_role_combo.findData("classifications")
        if video_index >= 0:
            self.preview_role_combo.model().item(video_index).setEnabled(is_per_video)
        if class_index >= 0:
            self.preview_role_combo.model().item(class_index).setEnabled(not is_per_video)
        current_role = str(self.preview_role_combo.currentData() or "classifications")
        if is_per_video and current_role == "classifications" and video_index >= 0:
            self.preview_role_combo.setCurrentIndex(video_index)
        elif not is_per_video and current_role == "prepared_subject_table" and class_index >= 0:
            self.preview_role_combo.setCurrentIndex(class_index)
        self.preview_role_combo.blockSignals(False)
        self.refresh_column_options()

    def _preview_dataframe(self, relative_path: str) -> pd.DataFrame:
        if not relative_path:
            return pd.DataFrame()
        path = self.workspace.raw_dir / relative_path
        try:
            if path.suffix.lower() in {".xlsx", ".xls"}:
                return pd.read_excel(path, nrows=8)
            return pd.read_csv(path, nrows=8, low_memory=False)
        except Exception:
            return pd.DataFrame()

    def refresh_preview_table(self) -> None:
        role = str(self.preview_role_combo.currentData() or "classifications")
        relative_path = self._selected_data(self._combo_for_role(role)) or ""
        candidate = self.candidate_map.get(relative_path)
        columns = candidate.columns if candidate is not None else []
        if columns:
            self.preview_columns_label.setText("Columns: " + ", ".join(columns))
        else:
            self.preview_columns_label.setText("Columns: none")

        frame = self._preview_dataframe(relative_path)
        if frame.empty:
            self.preview_table.clear()
            self.preview_table.setRowCount(0)
            self.preview_table.setColumnCount(0)
            return

        display_frame = frame.fillna("").astype(str)
        self.preview_table.clear()
        self.preview_table.setColumnCount(len(display_frame.columns))
        self.preview_table.setRowCount(len(display_frame.index))
        self.preview_table.setHorizontalHeaderLabels([str(column) for column in display_frame.columns])
        for row_index, row in enumerate(display_frame.itertuples(index=False)):
            for column_index, value in enumerate(row):
                self.preview_table.setItem(row_index, column_index, QTableWidgetItem(str(value)))
        self.preview_table.resizeColumnsToContents()
        header = self.preview_table.horizontalHeader()
        if header is not None:
            header.setStretchLastSection(True)

    def reload_candidates(self) -> None:
        self.candidates = list_input_candidates(self.workspace.raw_dir)
        self.candidate_map = {candidate.relative_path: candidate for candidate in self.candidates}

    def refresh_file_options(self) -> None:
        current_values = {
            "classifications": self._selected_data(self.classifications_file_combo),
            "truth": self._selected_data(self.truth_file_combo),
            "prepared_subject_table": self._selected_data(self.summary_file_combo),
            "subjects": self._selected_data(self.subjects_file_combo),
            "workflows": self._selected_data(self.workflows_file_combo),
        }
        for role, combo, optional in [
            ("classifications", self.classifications_file_combo, False),
            ("truth", self.truth_file_combo, False),
            ("prepared_subject_table", self.summary_file_combo, False),
            ("subjects", self.subjects_file_combo, True),
            ("workflows", self.workflows_file_combo, True),
        ]:
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("(auto-detect)" if optional else "(choose or use auto-detect)", "")
            for candidate in self.candidates:
                combo.addItem(candidate.relative_path, candidate.relative_path)
            preferred = current_values.get(role) or getattr(self.saved_mapping, role, None) or self._best_candidate_path(role)
            if preferred:
                index = combo.findData(preferred)
                if index >= 0:
                    combo.setCurrentIndex(index)
            combo.blockSignals(False)
        self.refresh_mode_ui()

    def add_missing_files(self) -> None:
        file_names, _ = QFileDialog.getOpenFileNames(
            self,
            "Add missing dataset files",
            "",
            "Dataset files (*.csv *.xlsx *.xls)",
        )
        if not file_names:
            return
        copied = add_files_to_workspace_raw(self.workspace, [Path(path) for path in file_names])
        if not copied:
            QMessageBox.information(self, "No files added", "Choose one or more CSV or Excel files to add.")
            return
        self.reload_candidates()
        self.refresh_file_options()
        QMessageBox.information(
            self,
            "Files added",
            "Added these files to the dataset:\n\n" + "\n".join(copied[:10]) + ("\n..." if len(copied) > 10 else ""),
        )

    def refresh_column_options(self) -> None:
        classification_path = self.classifications_file_combo.currentData() or ""
        summary_path = self.summary_file_combo.currentData() or ""
        truth_path = self.truth_file_combo.currentData() or ""
        active_vote_source = summary_path if self.selected_import_type() == "per_video_summary" else classification_path
        self._set_column_combo(
            self.annotations_column_combo,
            self._columns_for_file(classification_path),
            self.saved_mapping.classification_annotations_column,
        )
        self._set_column_combo(
            self.classification_subject_column_combo,
            self._columns_for_file(active_vote_source),
            self.saved_mapping.classification_subject_ids_column,
        )
        self._set_column_combo(
            self.summary_track_votes_column_combo,
            self._columns_for_file(summary_path),
            self.saved_mapping.summary_track_votes_column,
        )
        self._set_column_combo(
            self.summary_cascade_votes_column_combo,
            self._columns_for_file(summary_path),
            self.saved_mapping.summary_cascade_votes_column,
        )
        self._set_column_combo(
            self.summary_track_ratio_column_combo,
            self._columns_for_file(summary_path),
            self.saved_mapping.summary_track_ratio_column,
        )
        self._set_column_combo(
            self.truth_label_column_combo,
            self._columns_for_file(truth_path),
            self.saved_mapping.truth_label_column,
        )
        self._set_column_combo(
            self.truth_subject_column_combo,
            self._columns_for_file(truth_path),
            self.saved_mapping.truth_subject_id_column,
        )
        self.refresh_preview_table()

    def _selected_data(self, combo: QComboBox) -> str | None:
        value = combo.currentData()
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    def build_mapping(self) -> InputMappingConfig:
        import_type = self.selected_import_type()
        return InputMappingConfig(
            import_type=import_type,
            classifications=self._selected_data(self.summary_file_combo)
            if import_type == "per_video_summary"
            else self._selected_data(self.classifications_file_combo),
            truth=self._selected_data(self.truth_file_combo),
            subjects=self._selected_data(self.subjects_file_combo),
            workflows=self._selected_data(self.workflows_file_combo),
            prepared_subject_table=self._selected_data(self.summary_file_combo) if import_type == "per_video_summary" else None,
            classification_annotations_column=(
                None if import_type == "per_video_summary" else self._selected_data(self.annotations_column_combo)
            ),
            classification_subject_ids_column=self._selected_data(self.classification_subject_column_combo),
            truth_label_column=self._selected_data(self.truth_label_column_combo),
            truth_subject_id_column=self._selected_data(self.truth_subject_column_combo),
            truth_track_value=self.track_value_input.text().strip() or None,
            truth_cascade_value=self.cascade_value_input.text().strip() or None,
            summary_track_votes_column=self._selected_data(self.summary_track_votes_column_combo),
            summary_cascade_votes_column=self._selected_data(self.summary_cascade_votes_column_combo),
            summary_track_ratio_column=self._selected_data(self.summary_track_ratio_column_combo),
        )

    def accept(self) -> None:
        mapping = self.build_mapping()
        if mapping.import_type == "per_video_summary":
            if mapping.classifications is None and not self._best_candidate_path("truth"):
                QMessageBox.information(
                    self,
                    "Video summary file needed",
                    "Choose the per-video summary file with Track and Cascade vote columns before retrying.",
                )
                return
            summary_path = mapping.classifications or self._best_candidate_path("prepared_subject_table")
            normalized_columns = self._normalized_columns_for_file(summary_path)
            track_override = mapping.summary_track_votes_column or ""
            cascade_override = mapping.summary_cascade_votes_column or ""
            has_track = bool(track_override) or bool(normalized_columns & {hint.replace(" ", "_") for hint in SUMMARY_TRACK_COLUMN_HINTS})
            has_cascade = bool(cascade_override) or bool(normalized_columns & {hint.replace(" ", "_") for hint in SUMMARY_CASCADE_COLUMN_HINTS})
            if not has_track or not has_cascade:
                QMessageBox.information(
                    self,
                    "Track/Cascade vote columns needed",
                    "Choose a video summary file that includes Track and Cascade vote counts, or map those columns explicitly below.",
                )
                return
        else:
            if mapping.classifications is None and not self._best_candidate_path("classifications"):
                QMessageBox.information(
                    self,
                    "Classifications file needed",
                    "This dataset still needs the raw classifications export. Add or choose that file before retrying.",
                )
                return
        if mapping.truth is None and not self._best_candidate_path("truth"):
            QMessageBox.information(
                self,
                "Truth file needed",
                "Choose the truth/prepared subject table before retrying analysis.",
            )
            return
        save_input_mapping_config(self.workspace.raw_dir, mapping)
        super().accept()


class AnalysisWorker(QObject):
    finished = Signal(str)
    failed = Signal(str)

    def __init__(self, workspace_key: str, workspace: Any) -> None:
        super().__init__()
        self.workspace_key = workspace_key
        self.workspace = workspace

    def run(self) -> None:
        try:
            run_analysis_for_workspace(self.workspace)
        except Exception as exc:
            traceback.print_exc()
            self.failed.emit(str(exc))
            return
        self.finished.emit(self.workspace_key)


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        ensure_state_dirs()
        self.settings = self.load_settings()
        self.workspaces: dict[str, Any] = {}
        self.catalog_bundle = CatalogBundle(pd.DataFrame(), pd.DataFrame(), {}, {})
        self.result_frames: dict[str, pd.DataFrame] = {}
        self.filtered_frame = pd.DataFrame()
        self.custom_result_filters: list[ResultCustomFilterRow] = []
        self.result_filter_widgets: dict[str, QWidget] = {}
        self.result_filter_modes: dict[str, str] = {}
        self._refreshing_results_filters = False
        self.update_status: dict[str, object] = {}
        self.analysis_thread: QThread | None = None
        self.analysis_worker: AnalysisWorker | None = None
        self.selected_confusion_path: Path | None = None
        self.current_result_row = pd.Series(dtype=object)
        self.results_chart_base_pixmap = QPixmap()
        self.results_chart_export_pixmap = QPixmap()
        self.results_matrix_export_pixmap = QPixmap()
        self.results_refresh_timer = QTimer(self)
        self.results_refresh_timer.setSingleShot(True)
        self.results_refresh_timer.timeout.connect(self.refresh_results_table)

        self.setWindowTitle(f"{APP_NAME} {APP_VERSION}")
        self.setMinimumSize(980, 700)
        self.resize(1380, 900)

        icon_path = ROOT / "assets" / "neutrino_icon.png"
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))

        self.build_ui()
        self.refresh_workspaces()
        self.load_results_for_current_workspace()

        if self.check_updates_box.isChecked():
            QTimer.singleShot(250, self.check_for_updates_on_launch)

    def load_settings(self) -> dict[str, object]:
        saved = load_json_file(SETTINGS_FILE, {})
        settings = dict(SETTINGS_DEFAULTS)
        if isinstance(saved, dict):
            settings.update({key: saved.get(key, value) for key, value in SETTINGS_DEFAULTS.items()})
        return settings

    def save_settings(self) -> None:
        save_json_file(SETTINGS_FILE, self.settings)

    def build_ui(self) -> None:
        central = QWidget()
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(14, 14, 14, 14)
        root_layout.setSpacing(10)

        root_layout.addWidget(self.build_header())

        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.ElideRight)
        self.tabs.setDocumentMode(True)
        self.tabs.addTab(self.wrap_tab_content(self.build_library_tab()), "Dataset Library")
        self.tabs.addTab(self.wrap_tab_content(self.build_results_tab()), "Results")
        self.tabs.addTab(self.wrap_tab_content(self.build_visualization_tab()), "Visualization Studio")
        self.tabs.addTab(self.wrap_tab_content(self.build_updates_tab()), "Updates")
        root_layout.addWidget(self.tabs, stretch=1)

        self.setCentralWidget(central)
        self.setStatusBar(QStatusBar())
        self.statusBar().showMessage("Ready")

        refresh_action = QAction("Refresh datasets", self)
        refresh_action.triggered.connect(self.refresh_workspaces)
        self.addAction(refresh_action)

    def wrap_tab_content(self, widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        area.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        area.setWidget(widget)
        return area

    def build_header(self) -> QWidget:
        panel = QWidget()
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        title = QLabel(f"<h2 style='margin:0'>{APP_NAME}</h2><div>Native desktop lab for local analysis and beta builds.</div>")
        title.setTextFormat(Qt.RichText)
        title.setWordWrap(True)
        layout.addWidget(title, stretch=1)

        controls = QWidget()
        controls_layout = QGridLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setHorizontalSpacing(8)
        controls_layout.setVerticalSpacing(6)

        controls_layout.addWidget(QLabel("Dataset"), 0, 0)
        self.workspace_combo = QComboBox()
        self.workspace_combo.setMinimumWidth(220)
        self.workspace_combo.currentIndexChanged.connect(self.on_workspace_changed)
        controls_layout.addWidget(self.workspace_combo, 0, 1, 1, 3)
        controls_layout.setColumnStretch(1, 1)
        controls_layout.setColumnStretch(4, 1)

        self.run_button = QPushButton("Run analysis")
        self.run_button.setMinimumWidth(118)
        self.run_button.clicked.connect(self.run_analysis)
        controls_layout.addWidget(self.run_button, 1, 1)

        setup_button = QPushButton("Dataset setup")
        setup_button.setMinimumWidth(118)
        setup_button.clicked.connect(self.configure_current_dataset)
        controls_layout.addWidget(setup_button, 1, 2)

        refresh_button = QPushButton("Refresh")
        refresh_button.setMinimumWidth(96)
        refresh_button.clicked.connect(self.refresh_workspaces)
        controls_layout.addWidget(refresh_button, 1, 3)

        self.results_button = QPushButton("Open results")
        self.results_button.setMinimumWidth(118)
        self.results_button.clicked.connect(self.open_results_tab)
        controls_layout.addWidget(self.results_button, 1, 4)

        layout.addWidget(controls)
        return panel

    def build_library_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(10)

        self.dataset_summary_label = QLabel("No dataset selected.")
        layout.addWidget(self.dataset_summary_label)

        import_note = QLabel(
            "3.0 imports can work with just two files: the classifications export and a truth/prepared subject table."
        )
        import_note.setWordWrap(True)
        layout.addWidget(import_note)

        self.library_table = QTableWidget(0, 5)
        self.library_table.setHorizontalHeaderLabels(["Label", "Origin", "Raw files", "Summary CSVs", "Raw folder"])
        self.library_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.library_table.verticalHeader().setVisible(False)
        self.library_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.library_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.library_table.itemSelectionChanged.connect(self.sync_workspace_from_library)
        self.library_table.setMinimumHeight(320)
        layout.addWidget(self.library_table, stretch=1)

        button_row = QHBoxLayout()
        import_folder_button = QPushButton("Import folder")
        import_folder_button.clicked.connect(self.import_folder)
        button_row.addWidget(import_folder_button)

        import_files_button = QPushButton("Import files")
        import_files_button.clicked.connect(self.import_files)
        button_row.addWidget(import_files_button)

        delete_button = QPushButton("Delete custom dataset")
        delete_button.clicked.connect(self.delete_dataset)
        button_row.addWidget(delete_button)

        open_raw_button = QPushButton("Open raw folder")
        open_raw_button.clicked.connect(self.open_raw_folder)
        button_row.addWidget(open_raw_button)

        open_outputs_button = QPushButton("Open outputs folder")
        open_outputs_button.clicked.connect(self.open_outputs_folder)
        button_row.addWidget(open_outputs_button)

        button_row.addStretch(1)
        layout.addLayout(button_row)
        return widget

    def build_results_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(10)

        explorer_group = QGroupBox("Analysis Explorer")
        explorer_layout = QVBoxLayout(explorer_group)
        explorer_layout.setSpacing(10)

        control_grid = QGridLayout()
        control_grid.setHorizontalSpacing(10)
        control_grid.setVerticalSpacing(8)
        control_grid.setColumnStretch(0, 2)
        control_grid.setColumnStretch(1, 3)
        control_grid.setColumnStretch(2, 2)
        control_grid.setColumnStretch(3, 2)
        control_grid.setColumnStretch(4, 2)

        control_grid.addWidget(QLabel("Table"), 0, 0)
        self.results_source_combo = QComboBox()
        self.results_source_combo.currentIndexChanged.connect(self.refresh_results_filters)
        control_grid.addWidget(self.results_source_combo, 1, 0)

        control_grid.addWidget(QLabel("Family"), 0, 1)
        self.results_family_combo = QComboBox()
        self.results_family_combo.currentIndexChanged.connect(self.refresh_results_filters)
        control_grid.addWidget(self.results_family_combo, 1, 1)

        control_grid.addWidget(QLabel("Metric"), 0, 2)
        self.results_metric_combo = QComboBox()
        self.results_metric_combo.addItems(["accuracy", "balanced_accuracy", "f1", "precision", "recall", "coverage"])
        self.results_metric_combo.currentIndexChanged.connect(self.schedule_results_refresh)
        control_grid.addWidget(self.results_metric_combo, 1, 2)

        control_grid.addWidget(QLabel("Plot x"), 0, 3)
        self.results_plot_x_combo = QComboBox()
        self.results_plot_x_combo.currentIndexChanged.connect(self.schedule_results_refresh)
        control_grid.addWidget(self.results_plot_x_combo, 1, 3)

        control_grid.addWidget(QLabel("Group"), 0, 4)
        self.results_group_combo = QComboBox()
        self.results_group_combo.currentIndexChanged.connect(self.schedule_results_refresh)
        control_grid.addWidget(self.results_group_combo, 1, 4)

        control_grid.addWidget(QLabel("Search"), 2, 0)
        self.results_search = QLineEdit()
        self.results_search.setPlaceholderText("Filter rows by any text")
        self.results_search.textChanged.connect(self.schedule_results_refresh)
        control_grid.addWidget(self.results_search, 3, 0, 1, 4)

        export_rows_button = QPushButton("Export rows")
        export_rows_button.setMinimumWidth(110)
        export_rows_button.clicked.connect(self.export_filtered_results)
        control_grid.addWidget(export_rows_button, 3, 4)
        explorer_layout.addLayout(control_grid)

        filter_group = QGroupBox("Filter Builder")
        filter_layout = QVBoxLayout(filter_group)
        filter_layout.setContentsMargins(8, 8, 8, 8)
        filter_layout.setSpacing(8)
        filter_help = QLabel(
            "Start with a family or add one or more custom filters. "
            "Results stay empty until you define at least one filter."
        )
        filter_help.setWordWrap(True)
        filter_layout.addWidget(filter_help)

        starter_label = QLabel("Suggested starters")
        starter_font = starter_label.font()
        starter_font.setBold(True)
        starter_label.setFont(starter_font)
        filter_layout.addWidget(starter_label)

        self.results_starter_button_container = QWidget()
        self.results_starter_button_layout = QGridLayout(self.results_starter_button_container)
        self.results_starter_button_layout.setContentsMargins(0, 0, 0, 0)
        self.results_starter_button_layout.setHorizontalSpacing(8)
        self.results_starter_button_layout.setVerticalSpacing(8)
        filter_layout.addWidget(self.results_starter_button_container)

        quick_filter_label = QLabel("Quick filters")
        quick_filter_font = quick_filter_label.font()
        quick_filter_font.setBold(True)
        quick_filter_label.setFont(quick_filter_font)
        filter_layout.addWidget(quick_filter_label)

        self.results_quick_filter_container = QWidget()
        self.results_quick_filter_layout = QGridLayout(self.results_quick_filter_container)
        self.results_quick_filter_layout.setContentsMargins(0, 0, 0, 0)
        self.results_quick_filter_layout.setHorizontalSpacing(8)
        self.results_quick_filter_layout.setVerticalSpacing(8)
        filter_layout.addWidget(self.results_quick_filter_container)

        filter_button_row = QHBoxLayout()
        filter_button_row.setSpacing(8)
        add_filter_button = QPushButton("Add filter")
        add_filter_button.setMinimumWidth(100)
        add_filter_button.clicked.connect(self.add_custom_result_filter)
        filter_button_row.addWidget(add_filter_button)

        clear_filter_button = QPushButton("Clear filters")
        clear_filter_button.setMinimumWidth(100)
        clear_filter_button.clicked.connect(self.clear_custom_result_filters)
        filter_button_row.addWidget(clear_filter_button)
        filter_button_row.addStretch(1)
        filter_layout.addLayout(filter_button_row)

        self.results_custom_filter_scroll = QScrollArea()
        self.results_custom_filter_scroll.setWidgetResizable(True)
        self.results_custom_filter_scroll.setFrameShape(QFrame.NoFrame)
        self.results_custom_filter_scroll.setMinimumHeight(88)
        self.results_custom_filter_scroll.setMaximumHeight(230)
        self.results_custom_filter_container = QWidget()
        self.results_custom_filter_layout = QVBoxLayout(self.results_custom_filter_container)
        self.results_custom_filter_layout.setContentsMargins(0, 0, 0, 0)
        self.results_custom_filter_layout.setSpacing(8)
        self.results_custom_filter_scroll.setWidget(self.results_custom_filter_container)
        filter_layout.addWidget(self.results_custom_filter_scroll)

        variant_label = QLabel("Variant controls")
        variant_font = variant_label.font()
        variant_font.setBold(True)
        variant_label.setFont(variant_font)
        filter_layout.addWidget(variant_label)

        self.results_filter_scroll = QScrollArea()
        self.results_filter_scroll.setWidgetResizable(True)
        self.results_filter_scroll.setFrameShape(QFrame.NoFrame)
        self.results_filter_scroll.setMinimumHeight(112)
        self.results_filter_scroll.setMaximumHeight(260)
        self.results_filter_container = QWidget()
        self.results_filter_form = QFormLayout(self.results_filter_container)
        self.results_filter_form.setContentsMargins(0, 0, 0, 0)
        self.results_filter_form.setHorizontalSpacing(12)
        self.results_filter_form.setVerticalSpacing(8)
        self.results_filter_scroll.setWidget(self.results_filter_container)
        filter_layout.addWidget(self.results_filter_scroll)
        explorer_layout.addWidget(filter_group)

        self.results_info_label = QLabel("Run an analysis or select a dataset with existing outputs.")
        self.results_info_label.setWordWrap(True)
        explorer_layout.addWidget(self.results_info_label)

        layout.addWidget(explorer_group)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        splitter.setHandleWidth(10)

        self.results_model = DataFrameTableModel()
        self.results_view = QTableView()
        self.results_view.setModel(self.results_model)
        self.results_view.setSelectionBehavior(QTableView.SelectRows)
        self.results_view.setSelectionMode(QTableView.SingleSelection)
        self.results_view.setAlternatingRowColors(True)
        self.results_view.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.results_view.horizontalHeader().setStretchLastSection(True)
        self.results_view.verticalHeader().setVisible(False)
        self.results_view.selectionModel().selectionChanged.connect(self.update_result_details)
        splitter.addWidget(self.results_view)

        detail_panel = QWidget()
        detail_layout = QVBoxLayout(detail_panel)
        detail_layout.setSpacing(10)

        self.results_output_tabs = QTabWidget()
        self.results_output_tabs.setDocumentMode(True)

        details_tab = QWidget()
        details_layout = QVBoxLayout(details_tab)
        details_layout.setContentsMargins(8, 8, 8, 8)
        details_layout.setSpacing(10)
        self.result_detail_text = QTextEdit()
        self.result_detail_text.setReadOnly(True)
        details_layout.addWidget(self.result_detail_text, stretch=1)
        self.results_output_tabs.addTab(details_tab, "Details")

        chart_tab = QWidget()
        chart_layout = QVBoxLayout(chart_tab)
        chart_layout.setContentsMargins(8, 8, 8, 8)
        chart_layout.setSpacing(8)
        chart_form = QFormLayout()
        self.results_chart_title_input = QLineEdit()
        self.results_chart_title_input.setPlaceholderText("Chart title")
        self.results_chart_title_input.textChanged.connect(self.render_chart_preview_from_base)
        chart_form.addRow("Title", self.results_chart_title_input)
        self.results_chart_subtitle_input = QLineEdit()
        self.results_chart_subtitle_input.setPlaceholderText("Chart subtitle")
        self.results_chart_subtitle_input.textChanged.connect(self.render_chart_preview_from_base)
        chart_form.addRow("Subtitle", self.results_chart_subtitle_input)
        chart_layout.addLayout(chart_form)
        self.results_chart_scroll = QScrollArea()
        self.results_chart_scroll.setWidgetResizable(True)
        self.results_chart_scroll.setFrameShape(QFrame.NoFrame)
        self.results_chart_label = QLabel("Pick a family to explore its cutoffs, variables, and metrics here.")
        self.results_chart_label.setAlignment(Qt.AlignCenter)
        self.results_chart_label.setWordWrap(True)
        self.results_chart_label.setMinimumHeight(220)
        self.results_chart_label.setMinimumWidth(300)
        self.results_chart_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.results_chart_label.setStyleSheet("border: 1px solid #d1d5db; background: #f8fafc; padding: 10px;")
        self.results_chart_scroll.setWidget(self.results_chart_label)
        chart_layout.addWidget(self.results_chart_scroll, stretch=1)
        chart_button_row = QHBoxLayout()
        chart_button_row.addStretch(1)
        self.export_chart_button = QPushButton("Export chart")
        self.export_chart_button.clicked.connect(self.export_chart_preview)
        self.export_chart_button.setEnabled(False)
        chart_button_row.addWidget(self.export_chart_button)
        chart_layout.addLayout(chart_button_row)
        self.results_output_tabs.addTab(chart_tab, "Chart")

        matrix_tab = QWidget()
        matrix_layout = QVBoxLayout(matrix_tab)
        matrix_layout.setContentsMargins(8, 8, 8, 8)
        matrix_layout.setSpacing(8)
        matrix_form = QFormLayout()
        self.result_matrix_title_input = QLineEdit()
        self.result_matrix_title_input.setPlaceholderText("Matrix title")
        self.result_matrix_title_input.textChanged.connect(self.render_matrix_preview)
        matrix_form.addRow("Title", self.result_matrix_title_input)
        self.result_matrix_subtitle_input = QLineEdit()
        self.result_matrix_subtitle_input.setPlaceholderText("Matrix subtitle")
        self.result_matrix_subtitle_input.textChanged.connect(self.render_matrix_preview)
        matrix_form.addRow("Subtitle", self.result_matrix_subtitle_input)
        matrix_layout.addLayout(matrix_form)
        self.result_image_scroll = QScrollArea()
        self.result_image_scroll.setWidgetResizable(True)
        self.result_image_scroll.setFrameShape(QFrame.NoFrame)
        self.result_image = QLabel("No confusion matrix selected.")
        self.result_image.setAlignment(Qt.AlignCenter)
        self.result_image.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.result_image.setMinimumHeight(220)
        self.result_image.setMinimumWidth(300)
        self.result_image.setStyleSheet("border: 1px solid #d1d5db; background: #f8fafc; padding: 10px;")
        self.result_image_scroll.setWidget(self.result_image)
        matrix_layout.addWidget(self.result_image_scroll, stretch=1)
        matrix_button_row = QHBoxLayout()
        self.open_matrix_button = QPushButton("Open confusion matrix")
        self.open_matrix_button.clicked.connect(self.open_selected_confusion_matrix)
        self.open_matrix_button.setEnabled(False)
        matrix_button_row.addWidget(self.open_matrix_button)
        matrix_button_row.addStretch(1)
        self.export_matrix_button = QPushButton("Export matrix")
        self.export_matrix_button.clicked.connect(self.export_matrix_preview)
        self.export_matrix_button.setEnabled(False)
        matrix_button_row.addWidget(self.export_matrix_button)
        matrix_layout.addLayout(matrix_button_row)
        self.results_output_tabs.addTab(matrix_tab, "Matrix")
        self.results_output_tabs.setCurrentIndex(1)

        detail_layout.addWidget(self.results_output_tabs, stretch=1)

        splitter.addWidget(detail_panel)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setHandleWidth(10)

        layout.addWidget(splitter, stretch=1)
        return widget

    def build_updates_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(10)

        settings_group = QGroupBox("Update channel")
        settings_form = QFormLayout(settings_group)

        self.github_repo_input = QLineEdit(str(self.settings["github_repo"]))
        self.github_repo_input.editingFinished.connect(self.persist_update_settings)
        settings_form.addRow("GitHub repo", self.github_repo_input)

        self.beta_tag_input = QLineEdit(str(self.settings["beta_release_tag"]))
        self.beta_tag_input.editingFinished.connect(self.persist_update_settings)
        settings_form.addRow("Release tag", self.beta_tag_input)

        self.check_updates_box = QCheckBox("Check for updates on launch")
        self.check_updates_box.setChecked(bool(self.settings["check_updates_on_launch"]))
        self.check_updates_box.toggled.connect(self.persist_update_settings)
        settings_form.addRow("", self.check_updates_box)

        self.auto_download_box = QCheckBox("Auto-download when a newer build is available")
        self.auto_download_box.setChecked(bool(self.settings["auto_download_updates"]))
        self.auto_download_box.toggled.connect(self.persist_update_settings)
        settings_form.addRow("", self.auto_download_box)
        layout.addWidget(settings_group)

        status_group = QGroupBox("Current status")
        status_layout = QFormLayout(status_group)
        self.current_version_label = QLabel(APP_VERSION)
        self.latest_version_label = QLabel("Unknown")
        self.release_name_label = QLabel("Unknown")
        self.release_asset_label = QLabel("Unknown")
        self.published_at_label = QLabel("Unknown")
        self.update_message_label = QLabel("No update check has run yet.")
        self.update_message_label.setWordWrap(True)
        status_layout.addRow("Current version", self.current_version_label)
        status_layout.addRow("Latest version", self.latest_version_label)
        status_layout.addRow("Release", self.release_name_label)
        status_layout.addRow("Asset", self.release_asset_label)
        status_layout.addRow("Published", self.published_at_label)
        status_layout.addRow("Status", self.update_message_label)
        layout.addWidget(status_group)

        button_row = QHBoxLayout()
        check_button = QPushButton("Check now")
        check_button.clicked.connect(self.check_for_updates)
        button_row.addWidget(check_button)

        self.download_button = QPushButton("Download latest")
        self.download_button.clicked.connect(self.download_latest_update)
        self.download_button.setEnabled(False)
        button_row.addWidget(self.download_button)

        self.install_button = QPushButton("Install and relaunch")
        self.install_button.clicked.connect(self.install_downloaded_update)
        self.install_button.setEnabled(False)
        button_row.addWidget(self.install_button)

        releases_button = QPushButton("Open GitHub releases")
        releases_button.clicked.connect(self.open_releases_page)
        button_row.addWidget(releases_button)
        button_row.addStretch(1)

        layout.addLayout(button_row)
        layout.addStretch(1)
        return widget

    def build_visualization_tab(self) -> QWidget:
        self.visualization_widget = VisualizationStudioWidget()
        return self.visualization_widget

    def current_workspace_key(self) -> str:
        return str(self.workspace_combo.currentData() or "")

    def current_workspace(self) -> Any | None:
        return self.workspaces.get(self.current_workspace_key())

    def refresh_workspaces(self) -> None:
        self.workspaces = load_dataset_workspaces(include_built_ins=False)
        previous_key = self.current_workspace_key() or str(self.settings.get("selected_dataset_key") or "")
        selected_key = (
            previous_key
            if previous_key in self.workspaces
            else choose_default_dataset_key(previous_key, include_built_ins=False)
        )

        self.workspace_combo.blockSignals(True)
        self.workspace_combo.clear()
        sorted_items = sorted(self.workspaces.items(), key=lambda item: item[1].label.lower())
        for key, workspace in sorted_items:
            self.workspace_combo.addItem(workspace.label, key)
        self.workspace_combo.blockSignals(False)

        if selected_key:
            index = self.workspace_combo.findData(selected_key)
            if index >= 0:
                self.workspace_combo.setCurrentIndex(index)
        elif self.workspace_combo.count() > 0:
            self.workspace_combo.setCurrentIndex(0)

        self.populate_library_table()
        self.sync_library_selection()
        self.update_workspace_summary()
        self.load_results_for_current_workspace()

    def populate_library_table(self) -> None:
        self.library_table.setRowCount(0)
        sorted_items = sorted(self.workspaces.items(), key=lambda item: item[1].label.lower())
        for row_index, (dataset_key, workspace) in enumerate(sorted_items):
            raw_files, summary_files = dataset_status(workspace)
            self.library_table.insertRow(row_index)
            values = [
                workspace.label,
                workspace_origin_label(dataset_key),
                str(raw_files),
                str(summary_files),
                str(workspace.raw_dir),
            ]
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, dataset_key)
                self.library_table.setItem(row_index, column_index, item)

    def sync_library_selection(self) -> None:
        current_key = self.current_workspace_key()
        if not current_key:
            return
        for row_index in range(self.library_table.rowCount()):
            item = self.library_table.item(row_index, 0)
            if item and item.data(Qt.UserRole) == current_key:
                self.library_table.selectRow(row_index)
                return

    def sync_workspace_from_library(self) -> None:
        items = self.library_table.selectedItems()
        if not items:
            return
        dataset_key = str(items[0].data(Qt.UserRole) or "")
        if not dataset_key:
            return
        index = self.workspace_combo.findData(dataset_key)
        if index >= 0 and index != self.workspace_combo.currentIndex():
            self.workspace_combo.setCurrentIndex(index)

    def on_workspace_changed(self, *_args) -> None:
        dataset_key = self.current_workspace_key()
        self.settings["selected_dataset_key"] = dataset_key
        self.save_settings()
        self.sync_library_selection()
        self.update_workspace_summary()
        self.load_results_for_current_workspace()

    def update_workspace_summary(self) -> None:
        workspace = self.current_workspace()
        if workspace is None:
            self.dataset_summary_label.setText("No dataset yet. Import a folder or files to get started.")
            self.run_button.setEnabled(False)
            return

        raw_files, summary_files = dataset_status(workspace)
        origin = workspace_origin_label(workspace.key)
        has_results = "ready" if dataset_has_results(workspace) else "not run yet"
        self.dataset_summary_label.setText(
            f"{workspace.label} • {origin} • {raw_files} raw files • {summary_files} summary tables • Results {has_results}"
        )
        self.run_button.setEnabled(raw_files > 0)

    def load_results_for_current_workspace(self) -> None:
        workspace = self.current_workspace()
        if workspace is None or not dataset_has_results(workspace):
            self.catalog_bundle = CatalogBundle(pd.DataFrame(), pd.DataFrame(), {}, {})
            self.result_frames = {}
            self.results_source_combo.clear()
            self.results_family_combo.clear()
            self.results_plot_x_combo.clear()
            self.results_group_combo.clear()
            self.clear_widget_layout(self.results_starter_button_layout)
            self.clear_widget_layout(self.results_quick_filter_layout)
            self.results_starter_button_layout.addWidget(QLabel("Run analysis first, then starter test families will appear here."), 0, 0)
            self.results_quick_filter_layout.addWidget(QLabel("Common one-click filters will appear here when the current table supports them."), 0, 0)
            self.clear_custom_result_filters()
            self.clear_results_filter_widgets()
            self.results_model.set_frame(pd.DataFrame())
            self.results_info_label.setText(
                "Run an analysis first. After that, Results starts empty until you add a family or custom filter."
            )
            self.result_detail_text.setPlainText("")
            self.current_result_row = pd.Series(dtype=object)
            self.results_chart_base_pixmap = QPixmap()
            self.results_chart_export_pixmap = QPixmap()
            self.results_matrix_export_pixmap = QPixmap()
            self.set_line_edit_text(self.results_chart_title_input, "")
            self.set_line_edit_text(self.results_chart_subtitle_input, "")
            self.set_line_edit_text(self.result_matrix_title_input, "")
            self.set_line_edit_text(self.result_matrix_subtitle_input, "")
            self.result_image.setText("No confusion matrix selected.")
            self.result_image.setPixmap(QPixmap())
            self.results_chart_label.setText("Pick a family to explore its cutoffs, variables, and metrics here.")
            self.results_chart_label.setPixmap(QPixmap())
            self.open_matrix_button.setEnabled(False)
            self.export_chart_button.setEnabled(False)
            self.export_matrix_button.setEnabled(False)
            self.visualization_widget.set_workspace(workspace, self.catalog_bundle)
            return

        self.catalog_bundle = load_catalog(workspace.summary_dir, workspace.processed_dir, workspace.confusion_dir)
        self.result_frames = {"catalog": self.catalog_bundle.catalog, "predictions": self.catalog_bundle.predictions}
        for name, frame in self.catalog_bundle.raw_tables.items():
            self.result_frames[f"raw:{name}"] = frame

        self.results_source_combo.blockSignals(True)
        self.results_source_combo.clear()
        for key, label in [("catalog", "Catalog"), ("predictions", "Predictions")]:
            self.results_source_combo.addItem(label, key)
        for name in sorted(self.catalog_bundle.raw_tables):
            self.results_source_combo.addItem(f"Raw: {name}", f"raw:{name}")
        self.results_source_combo.blockSignals(False)
        self.results_source_combo.setCurrentIndex(0)
        self.clear_custom_result_filters()
        self.refresh_results_filters()
        self.refresh_results_table()
        self.visualization_widget.set_workspace(workspace, self.catalog_bundle)

    def active_result_source_key(self) -> str:
        return str(self.results_source_combo.currentData() or "catalog")

    def active_result_source_frame(self) -> pd.DataFrame:
        return self.result_frames.get(self.active_result_source_key(), pd.DataFrame()).copy()

    def schedule_results_refresh(self) -> None:
        self.results_refresh_timer.start(150)

    def refresh_results_filters(self) -> None:
        if self._refreshing_results_filters:
            return
        self._refreshing_results_filters = True
        frame = self.active_result_source_frame()
        try:
            self.populate_results_family_options(frame)
            self.sync_custom_filter_columns(frame)
            base_subset = self.base_filtered_results_frame()
            self.populate_results_filter_widgets(base_subset)
            self.populate_results_plot_options(base_subset if not base_subset.empty else frame)
            self.populate_result_starter_buttons(frame)
            self.populate_result_quick_filter_buttons(frame)
        finally:
            self._refreshing_results_filters = False
        self.schedule_results_refresh()

    def populate_results_family_options(self, frame: pd.DataFrame) -> None:
        current = self.results_family_combo.currentText()
        options = ["(all families)"]
        if "method_family" in frame.columns:
            families = sorted(frame["method_family"].dropna().astype(str).unique().tolist())
            options.extend(families)
        self.results_family_combo.blockSignals(True)
        self.results_family_combo.clear()
        self.results_family_combo.addItems(options)
        self.results_family_combo.blockSignals(False)
        if current and current in options:
            self.results_family_combo.setCurrentText(current)
        else:
            self.results_family_combo.setCurrentIndex(0)

    def result_filterable_columns(self, frame: pd.DataFrame) -> list[str]:
        columns = [
            column
            for column in frame.columns
            if column not in CUSTOM_FILTER_EXCLUDED and not column.endswith("_json")
        ]
        priority = [
            "method_family",
            "method_name",
            "mapping_type",
            "subset_group",
            "count_unit",
            "threshold",
            "minimum_total_votes_required",
            "minimum_vote_margin_required",
            "bayesian_prior_strength",
            "vote_gate_type",
            "classification_depth",
            "raw_classification_cap_per_video",
            "user_z_threshold",
            "selection_size",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "coverage",
            "source_table",
        ]
        ordered = [column for column in priority if column in columns]
        remainder = sorted(column for column in columns if column not in ordered)
        return ordered + remainder

    def clear_widget_layout(self, layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

    def suggested_result_family_presets(self, frame: pd.DataFrame) -> list[tuple[str, str]]:
        if "method_family" not in frame.columns:
            return []
        available = {
            family
            for family in frame["method_family"].dropna().astype(str).unique().tolist()
            if family.strip()
        }
        presets: list[tuple[str, str]] = []
        for label, family in RESULT_STARTER_FAMILY_PRIORITY:
            if family in available:
                presets.append((label, family))
                available.discard(family)
        for family in sorted(available):
            presets.append((family, family))
            if len(presets) >= 6:
                break
        return presets

    def available_quick_filter_presets(self, frame: pd.DataFrame) -> list[tuple[str, str, str, str]]:
        available: list[tuple[str, str, str, str]] = []
        for label, column, operator, value in RESULT_QUICK_FILTER_PRESETS:
            if column in frame.columns:
                available.append((label, column, operator, value))
        return available

    def populate_result_starter_buttons(self, frame: pd.DataFrame) -> None:
        self.clear_widget_layout(self.results_starter_button_layout)
        presets = self.suggested_result_family_presets(frame)
        if not presets:
            empty_label = QLabel("Run analysis first, then starter test families will appear here.")
            empty_label.setWordWrap(True)
            self.results_starter_button_layout.addWidget(empty_label, 0, 0)
            return
        for index, (label, family) in enumerate(presets):
            button = QPushButton(label)
            button.clicked.connect(lambda _checked=False, family_name=family: self.apply_result_family_preset(family_name))
            row = index // 3
            column = index % 3
            self.results_starter_button_layout.addWidget(button, row, column)

    def populate_result_quick_filter_buttons(self, frame: pd.DataFrame) -> None:
        self.clear_widget_layout(self.results_quick_filter_layout)
        presets = self.available_quick_filter_presets(frame)
        if not presets:
            empty_label = QLabel("Common one-click filters will appear here when the current table supports them.")
            empty_label.setWordWrap(True)
            self.results_quick_filter_layout.addWidget(empty_label, 0, 0)
            return
        for index, (label, column, operator, value) in enumerate(presets):
            button = QPushButton(label)
            button.clicked.connect(
                lambda _checked=False, column_name=column, op=operator, raw_value=value: self.append_custom_result_filter(
                    column_name,
                    op,
                    raw_value,
                )
            )
            row = index // 3
            layout_column = index % 3
            self.results_quick_filter_layout.addWidget(button, row, layout_column)

    def apply_result_family_preset(self, family_name: str) -> None:
        if not family_name:
            return
        source_index = self.results_source_combo.findData("catalog")
        if source_index >= 0 and self.results_source_combo.currentIndex() != source_index:
            self.results_source_combo.setCurrentIndex(source_index)
        if self.results_family_combo.findText(family_name) >= 0:
            self.results_family_combo.setCurrentText(family_name)
            self.refresh_results_table()
        self.statusBar().showMessage(f"Loaded starter family: {family_name}", 3000)

    def append_custom_result_filter(self, column: str, operator: str, value: str = "") -> None:
        available_columns = self.result_filterable_columns(self.active_result_source_frame())
        if column not in available_columns:
            self.statusBar().showMessage(f"'{column}' is not available in the current results table.", 4000)
            return
        row = ResultCustomFilterRow()
        row.remove_requested.connect(self.remove_custom_result_filter)
        row.changed.connect(self.refresh_results_filters)
        row.set_columns(available_columns, current=column)
        row.configure(column, operator, value)
        self.custom_result_filters.append(row)
        self.results_custom_filter_layout.addWidget(row)
        self.refresh_results_filters()
        self.refresh_results_table()

    def add_custom_result_filter(self) -> None:
        row = ResultCustomFilterRow()
        row.remove_requested.connect(self.remove_custom_result_filter)
        row.changed.connect(self.refresh_results_filters)
        row.set_columns(self.result_filterable_columns(self.active_result_source_frame()))
        self.custom_result_filters.append(row)
        self.results_custom_filter_layout.addWidget(row)
        self.refresh_results_filters()

    def remove_custom_result_filter(self, row: QWidget) -> None:
        if row in self.custom_result_filters:
            self.custom_result_filters.remove(row)  # type: ignore[arg-type]
        row.setParent(None)
        row.deleteLater()
        self.refresh_results_filters()

    def clear_custom_result_filters(self) -> None:
        for row in list(self.custom_result_filters):
            row.setParent(None)
            row.deleteLater()
        self.custom_result_filters = []
        self.refresh_results_filters()

    def sync_custom_filter_columns(self, frame: pd.DataFrame) -> None:
        columns = self.result_filterable_columns(frame)
        for row in self.custom_result_filters:
            row.set_columns(columns)

    def active_custom_filters(self) -> list[dict[str, str]]:
        return [row.snapshot() for row in self.custom_result_filters if row.is_active()]

    def has_seed_filter(self) -> bool:
        family_name = self.results_family_combo.currentText().strip()
        return bool((family_name and family_name != "(all families)") or self.active_custom_filters())

    def apply_custom_filters(self, frame: pd.DataFrame) -> pd.DataFrame:
        working = frame.copy()
        for rule in self.active_custom_filters():
            column = rule["column"]
            operator = rule["operator"]
            value = rule["value"]
            if column not in working.columns:
                continue
            series = working[column]
            text_series = series.fillna("").astype(str)
            normalized_value = value.strip().lower()

            if operator == "contains":
                working = working[text_series.str.lower().str.contains(normalized_value, na=False)].copy()
            elif operator == "equals":
                working = working[text_series.str.lower() == normalized_value].copy()
            elif operator == "not equals":
                working = working[text_series.str.lower() != normalized_value].copy()
            elif operator == "is empty":
                working = working[text_series.str.strip() == ""].copy()
            elif operator == "is not empty":
                working = working[text_series.str.strip() != ""].copy()
            else:
                numeric_series = to_numeric_series(series)
                try:
                    numeric_value = float(value)
                except ValueError:
                    continue
                if operator == ">=":
                    working = working[numeric_series >= numeric_value].copy()
                elif operator == "<=":
                    working = working[numeric_series <= numeric_value].copy()
                elif operator == ">":
                    working = working[numeric_series > numeric_value].copy()
                elif operator == "<":
                    working = working[numeric_series < numeric_value].copy()
        return working

    def base_filtered_results_frame(self) -> pd.DataFrame:
        frame = self.active_result_source_frame()
        if frame.empty:
            return frame

        family_name = self.results_family_combo.currentText().strip()
        if family_name and family_name != "(all families)" and "method_family" in frame.columns:
            frame = frame[frame["method_family"].astype(str) == family_name].copy()

        frame = self.apply_custom_filters(frame)
        if not self.has_seed_filter():
            return frame.iloc[0:0].copy()
        return frame

    def family_filter_columns(self, frame: pd.DataFrame) -> list[str]:
        if frame.empty:
            return []
        family_name = ""
        if "method_family" in frame.columns:
            families = frame["method_family"].dropna().astype(str).unique().tolist()
            if len(families) == 1:
                family_name = families[0]
        dynamic_columns = []
        for column in frame.columns:
            if column in RESULT_FILTER_EXCLUDED or column in RESULT_METRIC_COLUMNS:
                continue
            if family_name == "Summary Export Margin-Gated Majority Vote" and column == "minimum_vote_margin_required":
                continue
            unique_values = frame[column].dropna().unique()
            if len(unique_values) <= 1:
                continue
            dynamic_columns.append(column)
        ordered = [column for column in RESULT_FILTER_PRIORITY if column in dynamic_columns]
        remainder = sorted(column for column in dynamic_columns if column not in ordered)
        return ordered + remainder

    def clear_results_filter_widgets(self) -> None:
        while self.results_filter_form.rowCount():
            self.results_filter_form.removeRow(0)
        self.result_filter_widgets = {}
        self.result_filter_modes = {}

    def supports_live_threshold_control(self, frame: pd.DataFrame) -> bool:
        family_name = self.results_family_combo.currentText().strip()
        return (
            self.active_result_source_key() == "catalog"
            and family_name not in {"", "(all families)"}
            and supports_live_threshold(frame, self.catalog_bundle.predictions)
        )

    def populate_results_filter_widgets(self, frame: pd.DataFrame) -> None:
        current_values: dict[str, object] = {}
        for column, widget in self.result_filter_widgets.items():
            if isinstance(widget, QComboBox):
                current_values[column] = widget.currentText()
            elif isinstance(widget, NumericFilterControl):
                current_values[column] = widget.current_value()
        self.clear_results_filter_widgets()

        columns = self.family_filter_columns(frame)
        if not columns:
            self.results_filter_form.addRow(QLabel("Add a family or custom filter first, then tune the remaining variables here."))
            return

        use_live_threshold = self.supports_live_threshold_control(frame)
        for column in columns:
            series = frame[column]
            if column == "threshold" and use_live_threshold:
                numeric_series = to_numeric_series(series).dropna()
                widget = NumericFilterControl()
                if not numeric_series.empty:
                    min_value = float(numeric_series.min())
                    max_value = float(numeric_series.max())
                    default_value = current_values.get(column)
                    selected = float(default_value) if isinstance(default_value, float) else float(numeric_series.median())
                    step = 1.0 if all(float(value).is_integer() for value in numeric_series.tolist()) else 0.01
                    widget.set_range(min_value, max_value, selected, step=step, allow_any=False)
                widget.changed.connect(self.schedule_results_refresh)
                self.result_filter_modes[column] = "live_threshold"
            elif pd.api.types.is_numeric_dtype(series) or to_numeric_series(series).notna().sum() == len(series.dropna()):
                numeric_values = sorted({float(value) for value in to_numeric_series(series).dropna().tolist()})
                widget = NumericFilterControl()
                widget.set_values(numeric_values, current=current_values.get(column) if isinstance(current_values.get(column), float) else None)
                widget.changed.connect(self.schedule_results_refresh)
                self.result_filter_modes[column] = "exact"
            else:
                widget = QComboBox()
                values = ["(all)"] + sorted(series.dropna().astype(str).unique().tolist())
                widget.addItems(values)
                previous = str(current_values.get(column) or "(all)")
                if previous in values:
                    widget.setCurrentText(previous)
                widget.currentIndexChanged.connect(self.schedule_results_refresh)
                self.result_filter_modes[column] = "exact"
            self.result_filter_widgets[column] = widget
            label_text = column.replace("_", " ").title()
            if self.result_filter_modes.get(column) == "live_threshold":
                label_text += " (Live)"
            self.results_filter_form.addRow(label_text, widget)

    def filtered_results_frame(self) -> pd.DataFrame:
        frame = self.base_filtered_results_frame()
        if frame.empty:
            return frame

        live_threshold: float | None = None
        for column, widget in self.result_filter_widgets.items():
            if column not in frame.columns:
                continue
            mode = self.result_filter_modes.get(column, "exact")
            if isinstance(widget, QComboBox):
                selected = widget.currentText().strip()
                if selected and selected != "(all)":
                    frame = frame[frame[column].astype(str) == selected].copy()
            elif isinstance(widget, NumericFilterControl):
                selected_value = widget.current_value()
                if mode == "live_threshold":
                    live_threshold = selected_value
                elif selected_value is not None:
                    numeric = to_numeric_series(frame[column])
                    frame = frame[np.isclose(numeric, selected_value, atol=1e-9, equal_nan=False)].copy()

        if live_threshold is not None and not frame.empty:
            derived = build_live_threshold_rows(frame, self.catalog_bundle.predictions, live_threshold)
            if not derived.empty:
                frame = derived

        search_text = self.results_search.text().strip().lower()
        if search_text and not frame.empty:
            searchable = frame.fillna("").astype(str)
            mask = searchable.apply(lambda column: column.str.contains(search_text, case=False, na=False))
            frame = frame.loc[mask.any(axis=1)].copy()
        return frame

    def populate_results_plot_options(self, frame: pd.DataFrame) -> None:
        family_name = self.results_family_combo.currentText()
        if family_name and family_name != "(all families)" and "method_family" in frame.columns:
            subset = frame[frame["method_family"].astype(str) == family_name].copy()
        else:
            subset = frame.copy()

        plot_columns = self.result_plot_candidates(subset)
        group_columns = ["(auto)", "(none)"]
        for column in self.result_group_candidates(subset):
            if column not in group_columns:
                group_columns.append(column)

        current_x = self.results_plot_x_combo.currentText()
        self.results_plot_x_combo.blockSignals(True)
        self.results_plot_x_combo.clear()
        self.results_plot_x_combo.addItems(["(auto)"] + plot_columns)
        self.results_plot_x_combo.blockSignals(False)
        if current_x and current_x in ["(auto)"] + plot_columns:
            self.results_plot_x_combo.setCurrentText(current_x)

        current_group = self.results_group_combo.currentText()
        self.results_group_combo.blockSignals(True)
        self.results_group_combo.clear()
        self.results_group_combo.addItems(group_columns)
        self.results_group_combo.blockSignals(False)
        if current_group and current_group in group_columns:
            self.results_group_combo.setCurrentText(current_group)
        else:
            self.results_group_combo.setCurrentText("(auto)")

    def result_plot_candidates(self, subset: pd.DataFrame) -> list[str]:
        if subset.empty:
            return []
        candidates: list[str] = []
        numeric_priority = [
            "threshold",
            "minimum_total_votes_required",
            "minimum_vote_margin_required",
            "bayesian_prior_strength",
            "classification_depth",
            "raw_classification_cap_per_video",
            "user_z_threshold",
            "selection_size",
        ]
        categorical_priority = [
            "method_name",
            "mapping_type",
            "subset_group",
            "count_unit",
            "source_table",
        ]
        for column in numeric_priority:
            if column in subset.columns and to_numeric_series(subset[column]).notna().sum() > 1:
                candidates.append(column)
        for column in categorical_priority:
            if column in subset.columns and subset[column].dropna().astype(str).nunique() > 1 and column not in candidates:
                candidates.append(column)
        for column in self.family_filter_columns(subset):
            if column in candidates or column not in subset.columns:
                continue
            unique_count = subset[column].dropna().astype(str).nunique()
            if unique_count > 1:
                candidates.append(column)
        return candidates

    def result_group_candidates(self, subset: pd.DataFrame) -> list[str]:
        if subset.empty:
            return []
        candidates: list[str] = []
        for column in ["mapping_type", "subset_group", "count_unit", "source_table", "method_name"]:
            if column in subset.columns and subset[column].dropna().astype(str).nunique() > 1:
                candidates.append(column)
        return candidates

    def preferred_result_x_column(self, frame: pd.DataFrame) -> str:
        selected = self.results_plot_x_combo.currentText().strip()
        if selected and selected != "(auto)" and selected in frame.columns:
            return selected
        for column in self.result_plot_candidates(frame):
            return column
        return ""

    def preferred_group_column(self, frame: pd.DataFrame, plot_x: str) -> str:
        selected = self.results_group_combo.currentText().strip()
        if selected and selected not in {"(auto)", "(none)"} and selected in frame.columns:
            return selected
        if selected == "(none)":
            return ""
        for column in self.result_group_candidates(frame):
            if column != plot_x:
                return column
        return ""

    def display_result_label(self, value: object) -> str:
        text = str(value).replace("_", " ").strip()
        return text if len(text) <= 38 else text[:35].rstrip() + "..."

    def chart_title_for_current_state(self, plot_x: str) -> str:
        title = self.results_chart_title_input.text().strip()
        if title:
            return title
        family = self.results_family_combo.currentText().strip()
        metric = self.results_metric_combo.currentText().strip().replace("_", " ").title()
        if family and family != "(all families)":
            return f"{family} • {metric}"
        if plot_x:
            return f"{metric} by {plot_x.replace('_', ' ').title()}"
        return metric

    def chart_subtitle_for_current_state(self, frame: pd.DataFrame, plot_x: str, group_column: str) -> str:
        subtitle = self.results_chart_subtitle_input.text().strip()
        if subtitle:
            return subtitle
        pieces = [f"{len(frame)} rows"]
        if plot_x:
            pieces.append(f"x = {plot_x.replace('_', ' ')}")
        if group_column:
            pieces.append(f"grouped by {group_column.replace('_', ' ')}")
        return " • ".join(pieces)

    def default_matrix_title(self, row: pd.Series) -> str:
        method_name = str(row.get("method_name") or "Confusion Matrix")
        return method_name.replace("_", " ")

    def default_matrix_subtitle(self, row: pd.Series) -> str:
        pieces: list[str] = []
        mapping_type = str(row.get("mapping_type") or "").strip()
        subset_group = str(row.get("subset_group") or "").strip()
        accuracy = row.get("accuracy")
        if mapping_type and mapping_type.lower() != "nan":
            pieces.append(mapping_type.replace("_", " "))
        if subset_group and subset_group.lower() != "nan":
            pieces.append(subset_group.replace("_", " "))
        if pd.notna(accuracy):
            pieces.append(f"accuracy {float(accuracy):.1%}")
        return " • ".join(pieces)

    def set_line_edit_text(self, widget: QLineEdit, value: str) -> None:
        widget.blockSignals(True)
        widget.setText(value)
        widget.blockSignals(False)

    def compose_preview_pixmap(
        self,
        base_pixmap: QPixmap,
        title: str,
        subtitle: str,
        target_size,
    ) -> QPixmap:
        width = max(int(target_size.width()), 420)
        height = max(int(target_size.height()), 260)
        canvas = QPixmap(width, height)
        canvas.fill(QColor("#ffffff"))
        if base_pixmap.isNull():
            return canvas

        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)

        top_padding = 18
        title_height = 0
        subtitle_height = 0
        if title:
            title_font = QFont(self.font())
            title_font.setPointSize(max(title_font.pointSize() + 1, 12))
            title_font.setBold(True)
            painter.setFont(title_font)
            painter.setPen(QColor("#111827"))
            painter.drawText(18, top_padding, width - 36, 28, Qt.AlignHCenter | Qt.TextWordWrap, title)
            title_height = 34
        if subtitle:
            subtitle_font = QFont(self.font())
            subtitle_font.setPointSize(max(subtitle_font.pointSize() - 1, 9))
            painter.setFont(subtitle_font)
            painter.setPen(QColor("#4b5563"))
            painter.drawText(18, top_padding + title_height, width - 36, 24, Qt.AlignHCenter | Qt.TextWordWrap, subtitle)
            subtitle_height = 24

        image_top = top_padding + title_height + subtitle_height + 8
        image_height = max(height - image_top - 14, 80)
        scaled = base_pixmap.scaled(width - 30, image_height, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x = (width - scaled.width()) // 2
        y = image_top + max((image_height - scaled.height()) // 2, 0)
        painter.drawPixmap(x, y, scaled)
        painter.end()
        return canvas

    def render_chart_preview_from_base(self) -> None:
        if self.results_chart_base_pixmap.isNull():
            self.results_chart_label.setPixmap(QPixmap())
            if not self.results_chart_label.text():
                self.results_chart_label.setText("Pick a family to explore its cutoffs, variables, and metrics here.")
            self.results_chart_export_pixmap = QPixmap()
            self.export_chart_button.setEnabled(False)
            return
        plot_x = self.preferred_result_x_column(self.filtered_frame)
        group_column = self.preferred_group_column(self.filtered_frame, plot_x)
        default_title = self.chart_title_for_current_state(plot_x)
        default_subtitle = self.chart_subtitle_for_current_state(self.filtered_frame, plot_x, group_column)
        self.results_chart_title_input.setPlaceholderText(default_title)
        self.results_chart_subtitle_input.setPlaceholderText(default_subtitle)
        composed = self.compose_preview_pixmap(
            self.results_chart_base_pixmap,
            default_title,
            default_subtitle,
            self.results_chart_label.size(),
        )
        self.results_chart_export_pixmap = composed
        self.results_chart_label.setText("")
        self.results_chart_label.setPixmap(composed)
        self.export_chart_button.setEnabled(True)

    def render_matrix_preview(self) -> None:
        if self.selected_confusion_path is None or not self.selected_confusion_path.exists():
            self.result_image.setPixmap(QPixmap())
            self.result_image.setText("No confusion matrix available for this row.")
            self.results_matrix_export_pixmap = QPixmap()
            self.export_matrix_button.setEnabled(False)
            return
        base = QPixmap(str(self.selected_confusion_path))
        if base.isNull():
            self.result_image.setPixmap(QPixmap())
            self.result_image.setText("The confusion matrix image could not be loaded.")
            self.results_matrix_export_pixmap = QPixmap()
            self.export_matrix_button.setEnabled(False)
            return
        composed = self.compose_preview_pixmap(
            base,
            self.result_matrix_title_input.text().strip(),
            self.result_matrix_subtitle_input.text().strip(),
            self.result_image.size(),
        )
        self.results_matrix_export_pixmap = composed
        self.result_image.setText("")
        self.result_image.setPixmap(composed)
        self.export_matrix_button.setEnabled(True)

    def export_chart_preview(self) -> None:
        if self.results_chart_export_pixmap.isNull():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export chart preview", "analysis-chart.png", "PNG files (*.png)")
        if not path:
            return
        self.results_chart_export_pixmap.save(path, "PNG")
        self.statusBar().showMessage(f"Exported chart preview to {path}", 5000)

    def export_matrix_preview(self) -> None:
        if self.results_matrix_export_pixmap.isNull():
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export matrix preview", "confusion-matrix.png", "PNG files (*.png)")
        if not path:
            return
        self.results_matrix_export_pixmap.save(path, "PNG")
        self.statusBar().showMessage(f"Exported matrix preview to {path}", 5000)

    def export_filtered_results(self) -> None:
        if self.filtered_frame.empty:
            QMessageBox.information(self, "Nothing to export", "Add a family or custom filter first, then export the filtered rows.")
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export filtered rows", "filtered-results.csv", "CSV files (*.csv)")
        if not path:
            return
        self.filtered_frame.to_csv(path, index=False)
        self.statusBar().showMessage(f"Exported filtered rows to {path}", 5000)

    def update_results_chart(self, frame: pd.DataFrame) -> None:
        metric = self.results_metric_combo.currentText().strip() or "accuracy"
        if frame.empty or metric not in frame.columns:
            self.results_chart_base_pixmap = QPixmap()
            self.results_chart_export_pixmap = QPixmap()
            self.results_chart_label.setPixmap(QPixmap())
            self.results_chart_label.setText("No analysis rows match the selected family filters.")
            self.export_chart_button.setEnabled(False)
            return

        plot_x = self.preferred_result_x_column(frame)
        group_column = self.preferred_group_column(frame, plot_x)
        width_px = max(self.results_chart_label.width(), 520)
        height_px = max(self.results_chart_label.height(), 260)
        fig, ax = plt.subplots(figsize=(width_px / 120, height_px / 120), dpi=120)
        try:
            if plot_x and plot_x in frame.columns and to_numeric_series(frame[plot_x]).notna().sum() > 1:
                working = frame.copy()
                working[plot_x] = to_numeric_series(working[plot_x])
                working[metric] = to_numeric_series(working[metric])
                working = working.dropna(subset=[plot_x, metric])
                if working.empty:
                    raise ValueError("No numeric rows remain for the selected metric.")
                if group_column and group_column in working.columns:
                    for group_name, group_frame in working.groupby(group_column, dropna=False):
                        label = "missing" if pd.isna(group_name) else str(group_name)
                        group_frame = group_frame.sort_values(plot_x)
                        ax.plot(group_frame[plot_x], group_frame[metric], marker="o", linewidth=2.0, label=label)
                    ax.legend(frameon=False, loc="best")
                else:
                    working = working.sort_values(plot_x)
                    ax.plot(working[plot_x], working[metric], marker="o", linewidth=2.2, color="#1d4ed8")
                ax.set_xlabel(plot_x.replace("_", " ").title())
            else:
                label_column = plot_x if plot_x else ("method_name" if "method_name" in frame.columns else frame.columns[0])
                working = frame.copy()
                working[metric] = to_numeric_series(working[metric])
                working = working.dropna(subset=[metric]).copy()
                if working.empty:
                    raise ValueError("No numeric rows remain for the selected metric.")
                labels = working[label_column].astype(str).tolist()
                unique_labels = list(dict.fromkeys(labels))
                position_map = {label: index for index, label in enumerate(unique_labels)}
                if group_column and group_column in working.columns:
                    for group_name, group_frame in working.groupby(group_column, dropna=False):
                        label = "missing" if pd.isna(group_name) else str(group_name)
                        group_positions = [position_map[str(value)] for value in group_frame[label_column].astype(str)]
                        ax.plot(group_positions, group_frame[metric], marker="o", linewidth=2.0, label=label)
                    ax.legend(frameon=False, loc="best")
                else:
                    positions = [position_map[str(value)] for value in working[label_column].astype(str)]
                    ax.plot(positions, working[metric], marker="o", linewidth=2.2, color="#0f766e")
                display_labels = [self.display_result_label(label) for label in unique_labels]
                ax.set_xticks(range(len(unique_labels)), display_labels, rotation=20, ha="right")
                ax.set_xlabel(label_column.replace("_", " ").title())
            ax.set_ylabel(metric.replace("_", " ").title())
            ax.grid(alpha=0.18)
            fig.tight_layout()
            png_bytes = figure_to_png_bytes(fig)
        except Exception as exc:  # noqa: BLE001
            self.results_chart_base_pixmap = QPixmap()
            self.results_chart_export_pixmap = QPixmap()
            self.results_chart_label.setPixmap(QPixmap())
            self.results_chart_label.setText(str(exc))
            plt.close(fig)
            self.export_chart_button.setEnabled(False)
            return
        plt.close(fig)

        pixmap = QPixmap()
        pixmap.loadFromData(png_bytes)
        if pixmap.isNull():
            self.results_chart_base_pixmap = QPixmap()
            self.results_chart_export_pixmap = QPixmap()
            self.results_chart_label.setPixmap(QPixmap())
            self.results_chart_label.setText("The analysis preview could not be drawn.")
            self.export_chart_button.setEnabled(False)
            return
        self.results_chart_base_pixmap = pixmap
        self.render_chart_preview_from_base()

    def refresh_results_table(self) -> None:
        source_key = self.active_result_source_key()
        filtered = self.filtered_results_frame()
        self.filtered_frame = filtered.reset_index(drop=True)
        self.results_model.set_frame(self.filtered_frame)
        self.results_view.resizeColumnsToContents()
        family_text = self.results_family_combo.currentText().strip()
        family_suffix = "" if not family_text or family_text == "(all families)" else f" • {family_text}"
        if not self.has_seed_filter():
            self.results_info_label.setText(
                "Pick one of the starter buttons above or add your own filter. "
                "Then use Variant controls to tune cutoffs and other variables."
            )
        else:
            live_note = ""
            if "threshold" in self.result_filter_modes and self.result_filter_modes["threshold"] == "live_threshold":
                live_note = " Threshold changes update the current family live."
            self.results_info_label.setText(
                f"{len(self.filtered_frame)} rows shown from {source_key}{family_suffix}. "
                f"Use the right-side tabs to preview, retitle, and export the chart or matrix.{live_note}"
            )
        self.current_result_row = pd.Series(dtype=object)
        self.result_detail_text.setPlainText("")
        self.set_line_edit_text(self.results_chart_title_input, "")
        self.set_line_edit_text(self.results_chart_subtitle_input, "")
        self.set_line_edit_text(self.result_matrix_title_input, "")
        self.set_line_edit_text(self.result_matrix_subtitle_input, "")
        self.result_image.setText("No confusion matrix selected.")
        self.result_image.setPixmap(QPixmap())
        self.results_matrix_export_pixmap = QPixmap()
        self.open_matrix_button.setEnabled(False)
        self.export_matrix_button.setEnabled(False)
        self.update_results_chart(self.filtered_frame)
        if not self.filtered_frame.empty:
            self.results_view.selectRow(0)
            self.populate_result_details_from_row(self.results_model.row_series(0))

    def update_result_details(self, *_args) -> None:
        selection_model = self.results_view.selectionModel()
        if selection_model is None or not selection_model.hasSelection():
            return
        row_index = selection_model.selectedRows()[0].row()
        row = self.results_model.row_series(row_index)
        if row.empty:
            return
        self.populate_result_details_from_row(row)

    def populate_result_details_from_row(self, row: pd.Series) -> None:
        self.current_result_row = row

        detail_lines = []
        for column in row.index:
            value = row[column]
            if pd.isna(value) or value == "":
                continue
            detail_lines.append(f"{column}: {value}")
        self.result_detail_text.setPlainText("\n".join(detail_lines))

        confusion_path = str(row.get("confusion_matrix_path") or "")
        image_path = Path(confusion_path) if confusion_path else None
        if image_path and image_path.exists():
            self.selected_confusion_path = image_path
            self.set_line_edit_text(self.result_matrix_title_input, self.default_matrix_title(row))
            self.set_line_edit_text(self.result_matrix_subtitle_input, self.default_matrix_subtitle(row))
            self.render_matrix_preview()
            self.open_matrix_button.setEnabled(True)
            return

        self.result_image.setPixmap(QPixmap())
        self.result_image.setText("No confusion matrix available for this row.")
        self.selected_confusion_path = None
        self.open_matrix_button.setEnabled(False)
        self.results_matrix_export_pixmap = QPixmap()
        self.export_matrix_button.setEnabled(False)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        if self.selected_confusion_path and self.selected_confusion_path.exists():
            self.render_matrix_preview()
        if not self.results_chart_base_pixmap.isNull():
            self.render_chart_preview_from_base()

    def open_selected_confusion_matrix(self) -> None:
        if self.selected_confusion_path and self.selected_confusion_path.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.selected_confusion_path)))

    def import_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(self, "Choose a folder with CSV/XLSX dataset files")
        if not folder:
            return
        folder_path = Path(folder)
        dataset_name, accepted = QInputDialog.getText(self, "Dataset name", "Label this dataset:", text=folder_path.name)
        if not accepted:
            return
        try:
            workspace = import_dataset_folder(dataset_name or folder_path.name, folder_path)
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", str(exc))
            return
        self.statusBar().showMessage(f"Imported dataset {workspace.label}", 5000)
        self.settings["selected_dataset_key"] = workspace.key
        self.save_settings()
        self.refresh_workspaces()

    def import_files(self) -> None:
        file_names, _ = QFileDialog.getOpenFileNames(
            self,
            "Choose raw dataset files",
            "",
            "Dataset files (*.csv *.xlsx *.xls)",
        )
        if not file_names:
            return
        default_name = Path(file_names[0]).parent.name or "Imported Dataset"
        dataset_name, accepted = QInputDialog.getText(self, "Dataset name", "Label this dataset:", text=default_name)
        if not accepted:
            return
        try:
            workspace = import_dataset_files(dataset_name or default_name, [Path(path) for path in file_names])
        except Exception as exc:
            QMessageBox.critical(self, "Import failed", str(exc))
            return
        self.statusBar().showMessage(f"Imported dataset {workspace.label}", 5000)
        self.settings["selected_dataset_key"] = workspace.key
        self.save_settings()
        self.refresh_workspaces()

    def delete_dataset(self) -> None:
        workspace = self.current_workspace()
        if workspace is None:
            return
        response = QMessageBox.question(
            self,
            "Delete dataset",
            f"Delete the local dataset '{workspace.label}' and all of its cached outputs?",
        )
        if response != QMessageBox.Yes:
            return
        delete_uploaded_dataset(workspace.key)
        self.statusBar().showMessage(f"Deleted dataset {workspace.label}", 5000)
        self.refresh_workspaces()

    def open_raw_folder(self) -> None:
        workspace = self.current_workspace()
        if workspace is None:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(workspace.raw_dir)))

    def open_outputs_folder(self) -> None:
        workspace = self.current_workspace()
        if workspace is None:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(workspace.outputs_root)))

    def configure_current_dataset(self) -> None:
        workspace = self.current_workspace()
        if workspace is None:
            QMessageBox.information(self, "No dataset", "Import or select a dataset before opening setup.")
            return
        dialog = DatasetSetupDialog(workspace, "", self)
        if dialog.exec():
            self.statusBar().showMessage(f"Saved dataset setup for {workspace.label}.", 5000)

    def run_analysis(self) -> None:
        workspace = self.current_workspace()
        if workspace is None:
            QMessageBox.information(self, "No dataset", "Import a dataset before running analysis.")
            return
        if self.analysis_thread is not None:
            QMessageBox.information(self, "Analysis running", "An analysis is already in progress.")
            return
        try:
            validate_workspace_inputs(workspace)
        except Exception as exc:
            dialog = DatasetSetupDialog(workspace, str(exc), self)
            if not dialog.exec():
                return
            try:
                validate_workspace_inputs(workspace)
            except Exception as second_exc:
                QMessageBox.information(self, "Dataset not ready", str(second_exc))
                return

        self.analysis_thread = QThread(self)
        self.analysis_worker = AnalysisWorker(workspace.key, workspace)
        self.analysis_worker.moveToThread(self.analysis_thread)
        self.analysis_thread.started.connect(self.analysis_worker.run)
        self.analysis_worker.finished.connect(self.analysis_finished)
        self.analysis_worker.failed.connect(self.analysis_failed)
        self.analysis_worker.finished.connect(self.analysis_thread.quit)
        self.analysis_worker.failed.connect(self.analysis_thread.quit)
        self.analysis_thread.finished.connect(self.cleanup_analysis_thread)
        self.analysis_thread.start()

        self.run_button.setEnabled(False)
        self.statusBar().showMessage(f"Running analysis for {workspace.label}...")

    def cleanup_analysis_thread(self) -> None:
        self.analysis_thread = None
        self.analysis_worker = None
        self.update_workspace_summary()

    def analysis_finished(self, workspace_key: str) -> None:
        self.run_button.setEnabled(True)
        self.statusBar().showMessage("Analysis finished.", 5000)
        self.settings["selected_dataset_key"] = workspace_key
        self.save_settings()
        self.refresh_workspaces()
        self.tabs.setCurrentIndex(1)

    def analysis_failed(self, error_text: str) -> None:
        self.run_button.setEnabled(True)
        self.statusBar().showMessage("Analysis failed.", 5000)
        QMessageBox.critical(self, "Analysis failed", error_text or "The analysis could not be completed.")

    def open_results_tab(self) -> None:
        self.tabs.setCurrentIndex(1)

    def persist_update_settings(self) -> None:
        self.settings["github_repo"] = normalize_github_repo(self.github_repo_input.text())
        self.settings["beta_release_tag"] = self.beta_tag_input.text().strip() or DEFAULT_BETA_RELEASE_TAG
        self.settings["check_updates_on_launch"] = self.check_updates_box.isChecked()
        self.settings["auto_download_updates"] = self.auto_download_box.isChecked()
        self.save_settings()

    def check_for_updates_on_launch(self) -> None:
        self.check_for_updates(prompt_on_available=True, silent_errors=True)

    def check_for_updates(
        self,
        _checked: bool = False,
        *,
        prompt_on_available: bool = False,
        silent_errors: bool = False,
    ) -> None:
        self.persist_update_settings()
        repo = str(self.settings["github_repo"])
        tag = str(self.settings["beta_release_tag"])
        if not repo:
            if not silent_errors:
                QMessageBox.information(self, "No repo", "Enter an owner/repo value before checking for updates.")
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            status = build_update_status(repo, tag)
        except Exception as exc:
            status = {"error": str(exc)}
        finally:
            QApplication.restoreOverrideCursor()

        self.update_status = status
        self.render_update_status()
        if status.get("error"):
            if not silent_errors:
                QMessageBox.critical(self, "Update check failed", str(status["error"]))
            return
        if prompt_on_available and status.get("update_available"):
            self.prompt_for_available_update()

    def prompt_for_available_update(self) -> None:
        status = self.update_status or {}
        if not status or not status.get("update_available"):
            return

        latest_version = str(status.get("latest_version") or APP_VERSION)
        release_name = str(status.get("release_name") or "Latest release")
        downloaded_path = Path(str(status.get("downloaded_path") or ""))
        install_supported = bool(status.get("install_supported"))

        if downloaded_path.exists() and install_supported:
            response = QMessageBox.question(
                self,
                "Update ready",
                f"{release_name} ({latest_version}) is already downloaded.\n\nInstall and relaunch now?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if response == QMessageBox.Yes:
                self.install_downloaded_update()
            return

        message = (
            f"A newer version is available: {APP_VERSION} -> {latest_version}\n\n"
            f"Release: {release_name}\n\n"
        )
        if install_supported:
            message += "Do you want to download it now?"
        else:
            message += "Do you want to download the latest package now?"

        response = QMessageBox.question(
            self,
            "Update available",
            message,
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        if response != QMessageBox.Yes:
            return
        self.download_latest_update()
        downloaded_path = Path(str(self.update_status.get("downloaded_path") or ""))
        if downloaded_path.exists() and install_supported:
            install_response = QMessageBox.question(
                self,
                "Install update",
                "The update finished downloading. Install and relaunch now?",
                QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes,
            )
            if install_response == QMessageBox.Yes:
                self.install_downloaded_update()

    def render_update_status(self) -> None:
        status = self.update_status or {}
        self.current_version_label.setText(APP_VERSION)
        self.latest_version_label.setText(str(status.get("latest_version") or "Unknown"))
        self.release_name_label.setText(str(status.get("release_name") or "Unknown"))
        asset = status.get("asset") or {}
        self.release_asset_label.setText(str(asset.get("name") or "Not found"))
        self.published_at_label.setText(str(status.get("published_at") or "Unknown"))

        if status.get("error"):
            self.update_message_label.setText(str(status["error"]))
        elif status.get("update_available"):
            message = f"Update available: {APP_VERSION} -> {status.get('latest_version')}"
            if status.get("downloaded_path"):
                message += f"\nDownloaded to {status['downloaded_path']}"
            self.update_message_label.setText(message)
        elif status:
            self.update_message_label.setText("This build is up to date.")
        else:
            self.update_message_label.setText("No update check has run yet.")

        self.download_button.setEnabled(bool(status.get("update_available")) and bool(asset))
        self.install_button.setEnabled(
            bool(status.get("downloaded_path")) and bool(status.get("install_supported"))
        )

    def download_latest_update(self) -> None:
        asset = self.update_status.get("asset") if self.update_status else None
        latest_version = str(self.update_status.get("latest_version") or APP_VERSION) if self.update_status else APP_VERSION
        if not asset:
            QMessageBox.information(self, "No asset", "Run an update check first.")
            return
        try:
            download_path = download_update_asset(asset, latest_version)
        except Exception as exc:
            QMessageBox.critical(self, "Download failed", str(exc))
            return
        self.update_status["downloaded_path"] = str(download_path)
        self.render_update_status()
        self.statusBar().showMessage(f"Downloaded update to {download_path}", 5000)

    def install_downloaded_update(self) -> None:
        downloaded_path = Path(str(self.update_status.get("downloaded_path") or ""))
        latest_version = str(self.update_status.get("latest_version") or APP_VERSION)
        if not downloaded_path.exists():
            QMessageBox.information(self, "No download", "Download an update before installing it.")
            return
        try:
            staged_source = stage_downloaded_update(downloaded_path, latest_version)
            launch_installer_for_staged_update(staged_source)
        except Exception as exc:
            QMessageBox.critical(self, "Install failed", str(exc))

    def open_releases_page(self) -> None:
        repo = normalize_github_repo(self.github_repo_input.text())
        if not repo:
            return
        QDesktopServices.openUrl(QUrl(github_releases_url(repo)))


def main() -> None:
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()

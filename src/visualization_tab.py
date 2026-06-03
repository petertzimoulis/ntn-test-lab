from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, QTimer, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QTableView,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .catalog_loader import CatalogBundle
from .visualization_studio import (
    DISTRIBUTION_CHART_TYPES,
    FILTER_OPERATORS,
    FORMULA_PRESETS,
    RELATION_CHART_TYPES,
    VARIABLE_REFERENCE_MODES,
    apply_dataframe_filter,
    clamp_float,
    default_reference_mode,
    extract_formula_variables,
    figure_to_png_bytes,
    load_workspace_graph_sources,
    plot_dataset_graph,
    plot_formula_studio,
    plot_distribution_suite,
    plot_gate_scatter,
    percentile_for_value,
    slider_step,
    suggest_variable_column,
    summarize_reference_series,
    to_numeric_series,
)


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


class VariableControl(QWidget):
    changed = Signal()
    mappingChanged = Signal()

    def __init__(self, name: str, minimum: float = -5.0, maximum: float = 5.0, value: float = 1.0) -> None:
        super().__init__()
        self.name = name
        self._minimum = minimum
        self._maximum = maximum

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setHorizontalSpacing(8)
        layout.setVerticalSpacing(4)
        layout.setColumnStretch(2, 1)
        layout.setColumnStretch(4, 1)

        self.label = QLabel(name)
        layout.addWidget(self.label, 0, 0)

        self.column_combo = QComboBox()
        self.column_combo.currentIndexChanged.connect(self.mappingChanged.emit)
        self.column_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        layout.addWidget(self.column_combo, 0, 1, 1, 2)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(VARIABLE_REFERENCE_MODES)
        self.mode_combo.currentIndexChanged.connect(self.mappingChanged.emit)
        self.mode_combo.setMinimumWidth(120)
        layout.addWidget(self.mode_combo, 0, 3, 1, 2)

        self.min_spin = QDoubleSpinBox()
        self.min_spin.setDecimals(4)
        self.min_spin.setRange(-1000000, 1000000)
        self.min_spin.setValue(minimum)
        self.min_spin.valueChanged.connect(self._bounds_changed)
        self.min_spin.setMinimumWidth(92)
        layout.addWidget(self.min_spin, 1, 1)

        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.valueChanged.connect(self._slider_changed)
        layout.addWidget(self.slider, 1, 2, 1, 3)

        self.max_spin = QDoubleSpinBox()
        self.max_spin.setDecimals(4)
        self.max_spin.setRange(-1000000, 1000000)
        self.max_spin.setValue(maximum)
        self.max_spin.valueChanged.connect(self._bounds_changed)
        self.max_spin.setMinimumWidth(92)
        layout.addWidget(self.max_spin, 1, 5)

        self.value_label = QLabel()
        self.value_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.value_label.setMinimumWidth(70)
        layout.addWidget(self.value_label, 1, 6)

        self.set_value(value)

    def _bounds_changed(self) -> None:
        if self.max_spin.value() <= self.min_spin.value():
            self.max_spin.blockSignals(True)
            self.max_spin.setValue(self.min_spin.value() + max(abs(self.min_spin.value()) * 0.1, 1.0))
            self.max_spin.blockSignals(False)
        current = self.value()
        self.set_value(current)
        self.changed.emit()

    def _slider_changed(self) -> None:
        self.value_label.setText(f"{self.value():.4f}".rstrip("0").rstrip("."))
        self.changed.emit()

    def value(self) -> float:
        minimum = self.min_spin.value()
        maximum = self.max_spin.value()
        span = maximum - minimum
        if span <= 0:
            return minimum
        return minimum + (self.slider.value() / 1000.0) * span

    def set_value(self, value: float) -> None:
        minimum = self.min_spin.value()
        maximum = self.max_spin.value()
        if maximum <= minimum:
            maximum = minimum + 1.0
        clamped = min(max(value, minimum), maximum)
        slider_value = int(round(((clamped - minimum) / (maximum - minimum)) * 1000))
        self.slider.blockSignals(True)
        self.slider.setValue(slider_value)
        self.slider.blockSignals(False)
        self.value_label.setText(f"{clamped:.4f}".rstrip("0").rstrip("."))

    def set_mapping_options(self, columns: list[str], selected_column: str = "", selected_mode: str = "Mean") -> None:
        current_column = selected_column or self.column_combo.currentText()
        self.column_combo.blockSignals(True)
        self.column_combo.clear()
        self.column_combo.addItems([""] + columns)
        if current_column:
            index = self.column_combo.findText(current_column)
            if index >= 0:
                self.column_combo.setCurrentIndex(index)
        self.column_combo.blockSignals(False)
        self.set_mapping_mode(selected_mode)

    def set_mapping_mode(self, mode: str) -> None:
        index = self.mode_combo.findText(mode)
        if index < 0:
            index = self.mode_combo.findText("Mean")
        if index >= 0:
            self.mode_combo.blockSignals(True)
            self.mode_combo.setCurrentIndex(index)
            self.mode_combo.blockSignals(False)

    def mapped_column(self) -> str:
        return self.column_combo.currentText().strip()

    def mapped_mode(self) -> str:
        return self.mode_combo.currentText().strip() or "Mean"


class VisualizationStudioWidget(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.workspace: Any | None = None
        self.catalog_bundle = CatalogBundle(pd.DataFrame(), pd.DataFrame(), {}, {})
        self.graph_sources: dict[str, pd.DataFrame] = {}
        self.graph_source_warnings: list[str] = []
        self.variable_controls: dict[str, VariableControl] = {}

        self.preview_model = DataFrameTableModel()
        self.distribution_model = DataFrameTableModel()
        self.function_render_timer = QTimer(self)
        self.function_render_timer.setSingleShot(True)
        self.function_render_timer.timeout.connect(self.render_function_graph)
        self.dataset_render_timer = QTimer(self)
        self.dataset_render_timer.setSingleShot(True)
        self.dataset_render_timer.timeout.connect(self.render_dataset_graph)
        self.distribution_render_timer = QTimer(self)
        self.distribution_render_timer.setSingleShot(True)
        self.distribution_render_timer.timeout.connect(self.render_distribution_graph)
        self.build_ui()

    def build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        header = QLabel("Use imported tables, filters, and live variable controls to explore formulas and dataset graphs without rerunning analysis.")
        header.setWordWrap(True)
        layout.addWidget(header)

        self.warning_label = QLabel("")
        self.warning_label.setWordWrap(True)
        self.warning_label.setStyleSheet("color: #92400e;")
        layout.addWidget(self.warning_label)

        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(Qt.ElideRight)
        self.tabs.addTab(self.build_function_tab(), "Function Graphs")
        self.tabs.addTab(self.build_dataset_tab(), "Dataset Graphs")
        self.tabs.addTab(self.build_distribution_tab(), "Distribution Designer")
        layout.addWidget(self.tabs, stretch=1)

    def create_scroll_area(self, widget: QWidget) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.NoFrame)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        area.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        area.setWidget(widget)
        return area

    def configure_preview_label(self, label: QLabel, empty_message: str, minimum_height: int = 240) -> None:
        label.setText(empty_message)
        label.setWordWrap(True)
        label.setAlignment(Qt.AlignCenter)
        label.setMinimumHeight(minimum_height)
        label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        label.setStyleSheet("border: 1px solid #d1d5db; background: #f8fafc; padding: 10px;")

    def schedule_function_render(self, delay_ms: int = 180) -> None:
        self.function_render_timer.start(delay_ms)

    def schedule_dataset_render(self, delay_ms: int = 180) -> None:
        self.dataset_render_timer.start(delay_ms)

    def schedule_distribution_render(self, delay_ms: int = 180) -> None:
        self.distribution_render_timer.start(delay_ms)

    def build_function_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(10)
        layout.setContentsMargins(0, 0, 0, 0)

        source_group = QGroupBox("Variable source")
        source_layout = QGridLayout(source_group)
        source_layout.setColumnStretch(0, 1)
        source_layout.setColumnStretch(1, 1)
        source_layout.setColumnStretch(2, 1)
        self.formula_source_combo = QComboBox()
        self.formula_source_combo.currentIndexChanged.connect(self.refresh_formula_source_controls)
        source_layout.addWidget(QLabel("Source table"), 0, 0)
        source_layout.addWidget(self.formula_source_combo, 1, 0, 1, 2)

        self.formula_row_limit_spin = QSpinBox()
        self.formula_row_limit_spin.setRange(25, 5000)
        self.formula_row_limit_spin.setValue(1000)
        self.formula_row_limit_spin.valueChanged.connect(self.refresh_formula_preview)
        source_layout.addWidget(QLabel("Rows to include"), 0, 2)
        source_layout.addWidget(self.formula_row_limit_spin, 1, 2)

        self.formula_filter_column_combo = QComboBox()
        self.formula_filter_column_combo.currentIndexChanged.connect(self.refresh_formula_source_controls)
        source_layout.addWidget(QLabel("Filter column"), 2, 0)
        source_layout.addWidget(self.formula_filter_column_combo, 3, 0)

        self.formula_filter_operator_combo = QComboBox()
        self.formula_filter_operator_combo.addItems(FILTER_OPERATORS)
        self.formula_filter_operator_combo.currentIndexChanged.connect(self.refresh_formula_preview)
        source_layout.addWidget(QLabel("Operator"), 2, 1)
        source_layout.addWidget(self.formula_filter_operator_combo, 3, 1)

        self.formula_filter_value_edit = QPlainTextEdit()
        self.formula_filter_value_edit.setPlaceholderText("Optional filter value")
        self.formula_filter_value_edit.setMaximumHeight(42)
        self.formula_filter_value_edit.textChanged.connect(self.refresh_formula_preview)
        source_layout.addWidget(QLabel("Value"), 2, 2)
        source_layout.addWidget(self.formula_filter_value_edit, 3, 2)
        layout.addWidget(source_group)

        self.formula_source_info_label = QLabel("Variables will auto-map from the filtered source table, then you can adjust them manually.")
        self.formula_source_info_label.setWordWrap(True)
        layout.addWidget(self.formula_source_info_label)

        preset_row = QHBoxLayout()
        self.formula_preset_combo = QComboBox()
        self.formula_preset_combo.addItems(FORMULA_PRESETS.keys())
        preset_row.addWidget(self.formula_preset_combo)
        load_button = QPushButton("Load preset")
        load_button.clicked.connect(self.load_formula_preset)
        preset_row.addWidget(load_button)
        preset_row.addStretch(1)
        layout.addLayout(preset_row)

        self.formula_editor = QPlainTextEdit()
        self.formula_editor.setPlainText(FORMULA_PRESETS["Bell Curve"])
        self.formula_editor.textChanged.connect(self.refresh_variable_controls)
        self.formula_editor.setMinimumHeight(110)
        layout.addWidget(self.formula_editor, stretch=1)

        formula_settings = QGridLayout()
        formula_settings.setHorizontalSpacing(10)
        formula_settings.setVerticalSpacing(8)
        self.x_min_spin = QDoubleSpinBox()
        self.x_min_spin.setRange(-100000, 100000)
        self.x_min_spin.setValue(-6.0)
        self.x_min_spin.setSingleStep(0.5)
        self.x_min_spin.valueChanged.connect(self.schedule_function_render)
        formula_settings.addWidget(QLabel("x min"), 0, 0)
        formula_settings.addWidget(self.x_min_spin, 1, 0)

        self.x_max_spin = QDoubleSpinBox()
        self.x_max_spin.setRange(-100000, 100000)
        self.x_max_spin.setValue(6.0)
        self.x_max_spin.setSingleStep(0.5)
        self.x_max_spin.valueChanged.connect(self.schedule_function_render)
        formula_settings.addWidget(QLabel("x max"), 0, 1)
        formula_settings.addWidget(self.x_max_spin, 1, 1)

        self.samples_spin = QSpinBox()
        self.samples_spin.setRange(120, 3000)
        self.samples_spin.setSingleStep(60)
        self.samples_spin.setValue(900)
        self.samples_spin.valueChanged.connect(self.schedule_function_render)
        formula_settings.addWidget(QLabel("Samples"), 0, 2)
        formula_settings.addWidget(self.samples_spin, 1, 2)

        self.formula_separate_check = QCheckBox("Separate graphs")
        self.formula_separate_check.toggled.connect(self.schedule_function_render)
        formula_settings.addWidget(self.formula_separate_check, 0, 3)
        self.formula_fill_check = QCheckBox("Fill area")
        self.formula_fill_check.toggled.connect(self.schedule_function_render)
        formula_settings.addWidget(self.formula_fill_check, 0, 4)
        self.formula_step_check = QCheckBox("Step mode")
        self.formula_step_check.toggled.connect(self.schedule_function_render)
        formula_settings.addWidget(self.formula_step_check, 1, 3)
        self.formula_log_y_check = QCheckBox("Log y-axis")
        self.formula_log_y_check.toggled.connect(self.schedule_function_render)
        formula_settings.addWidget(self.formula_log_y_check, 1, 4)
        formula_settings.setColumnStretch(5, 1)
        layout.addLayout(formula_settings)

        self.function_error_box = QTextEdit()
        self.function_error_box.setReadOnly(True)
        self.function_error_box.setMaximumHeight(80)
        self.function_error_box.setPlaceholderText("Formula warnings will appear here automatically.")
        layout.addWidget(self.function_error_box)

        self.function_image = QLabel()
        self.configure_preview_label(self.function_image, "Function graph previews update automatically here.", minimum_height=250)
        layout.addWidget(self.function_image, stretch=2)

        variable_group = QGroupBox("Variable assignments")
        variable_layout = QVBoxLayout(variable_group)
        self.variable_scroll = QScrollArea()
        self.variable_scroll.setFrameShape(QFrame.NoFrame)
        self.variable_scroll.setWidgetResizable(True)
        self.variable_scroll.setMinimumHeight(140)
        self.variable_container = QWidget()
        self.variable_container_layout = QVBoxLayout(self.variable_container)
        self.variable_container_layout.setContentsMargins(6, 6, 6, 6)
        self.variable_container_layout.setSpacing(6)
        self.variable_scroll.setWidget(self.variable_container)
        variable_layout.addWidget(self.variable_scroll)
        layout.addWidget(variable_group, stretch=1)

        self.refresh_variable_controls()
        return self.create_scroll_area(widget)

    def build_dataset_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(10)
        layout.setContentsMargins(0, 0, 0, 0)

        source_group = QGroupBox("Source and filters")
        source_layout = QGridLayout(source_group)
        source_layout.setHorizontalSpacing(10)
        source_layout.setVerticalSpacing(8)
        self.dataset_source_combo = QComboBox()
        self.dataset_source_combo.currentIndexChanged.connect(self.refresh_dataset_controls)
        source_layout.addWidget(QLabel("Source table"), 0, 0)
        source_layout.addWidget(self.dataset_source_combo, 1, 0, 1, 2)

        self.chart_type_combo = QComboBox()
        self.chart_type_combo.addItems(list(RELATION_CHART_TYPES) + list(DISTRIBUTION_CHART_TYPES))
        self.chart_type_combo.currentIndexChanged.connect(self.refresh_dataset_controls)
        source_layout.addWidget(QLabel("Chart type"), 0, 2)
        source_layout.addWidget(self.chart_type_combo, 1, 2)

        self.row_limit_spin = QSpinBox()
        self.row_limit_spin.setRange(25, 5000)
        self.row_limit_spin.setValue(1000)
        self.row_limit_spin.valueChanged.connect(self.refresh_dataset_preview)
        source_layout.addWidget(QLabel("Rows to include"), 0, 3)
        source_layout.addWidget(self.row_limit_spin, 1, 3)

        self.filter_column_combo = QComboBox()
        self.filter_column_combo.currentIndexChanged.connect(self.refresh_dataset_controls)
        source_layout.addWidget(QLabel("Filter column"), 2, 0)
        source_layout.addWidget(self.filter_column_combo, 3, 0)

        self.filter_operator_combo = QComboBox()
        self.filter_operator_combo.addItems(FILTER_OPERATORS)
        self.filter_operator_combo.currentIndexChanged.connect(self.refresh_dataset_preview)
        source_layout.addWidget(QLabel("Operator"), 2, 1)
        source_layout.addWidget(self.filter_operator_combo, 3, 1)

        self.filter_value_edit = QPlainTextEdit()
        self.filter_value_edit.setPlaceholderText("Optional filter value")
        self.filter_value_edit.setMaximumHeight(42)
        self.filter_value_edit.textChanged.connect(self.refresh_dataset_preview)
        source_layout.addWidget(QLabel("Value"), 2, 2)
        source_layout.addWidget(self.filter_value_edit, 3, 2, 1, 2)
        layout.addWidget(source_group)

        controls_group = QGroupBox("Plot controls")
        controls_layout = QGridLayout(controls_group)
        controls_layout.setHorizontalSpacing(10)
        controls_layout.setVerticalSpacing(8)

        self.x_column_combo = QComboBox()
        self.x_column_combo.currentIndexChanged.connect(self.refresh_dataset_controls)
        controls_layout.addWidget(QLabel("x-axis"), 0, 0)
        controls_layout.addWidget(self.x_column_combo, 1, 0)

        self.group_column_combo = QComboBox()
        self.group_column_combo.currentIndexChanged.connect(self.schedule_dataset_render)
        controls_layout.addWidget(QLabel("Group"), 0, 1)
        controls_layout.addWidget(self.group_column_combo, 1, 1)

        self.error_column_combo = QComboBox()
        self.error_column_combo.currentIndexChanged.connect(self.schedule_dataset_render)
        controls_layout.addWidget(QLabel("Error bars"), 0, 2)
        controls_layout.addWidget(self.error_column_combo, 1, 2)

        self.smoothing_spin = QSpinBox()
        self.smoothing_spin.setRange(1, 12)
        self.smoothing_spin.setValue(1)
        self.smoothing_spin.valueChanged.connect(self.schedule_dataset_render)
        controls_layout.addWidget(QLabel("Smoothing"), 0, 3)
        controls_layout.addWidget(self.smoothing_spin, 1, 3)

        self.separate_panels_check = QCheckBox("Separate graphs")
        self.separate_panels_check.toggled.connect(self.schedule_dataset_render)
        controls_layout.addWidget(self.separate_panels_check, 2, 0)
        self.log_x_check = QCheckBox("Log x-axis")
        self.log_x_check.toggled.connect(self.schedule_dataset_render)
        controls_layout.addWidget(self.log_x_check, 2, 1)
        self.log_y_check = QCheckBox("Log y-axis")
        self.log_y_check.toggled.connect(self.schedule_dataset_render)
        controls_layout.addWidget(self.log_y_check, 2, 2)

        self.y_columns_list = QListWidget()
        self.y_columns_list.setSelectionMode(QListWidget.MultiSelection)
        self.y_columns_list.setMinimumHeight(120)
        self.y_columns_list.itemSelectionChanged.connect(self.schedule_dataset_render)
        controls_layout.addWidget(QLabel("y-axis columns"), 3, 0, 1, 2)
        controls_layout.addWidget(self.y_columns_list, 4, 0, 1, 2)

        self.metric_columns_list = QListWidget()
        self.metric_columns_list.setSelectionMode(QListWidget.MultiSelection)
        self.metric_columns_list.setMinimumHeight(120)
        self.metric_columns_list.itemSelectionChanged.connect(self.schedule_dataset_render)
        controls_layout.addWidget(QLabel("Metric columns"), 3, 2, 1, 2)
        controls_layout.addWidget(self.metric_columns_list, 4, 2, 1, 2)
        layout.addWidget(controls_group)

        self.dataset_info_label = QLabel("Choose a source table to start graphing.")
        self.dataset_info_label.setWordWrap(True)
        layout.addWidget(self.dataset_info_label)

        splitter = QSplitter(Qt.Horizontal)
        splitter.setChildrenCollapsible(False)
        self.dataset_image = QLabel()
        self.configure_preview_label(self.dataset_image, "Dataset graph previews update automatically here.", minimum_height=250)
        splitter.addWidget(self.dataset_image)

        self.dataset_table_view = QTableView()
        self.dataset_table_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.dataset_table_view.setModel(self.preview_model)
        splitter.addWidget(self.dataset_table_view)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        splitter.setSizes([700, 420])
        layout.addWidget(splitter, stretch=1)
        return self.create_scroll_area(widget)

    def build_distribution_tab(self) -> QWidget:
        widget = QWidget()
        layout = QVBoxLayout(widget)
        layout.setSpacing(10)
        layout.setContentsMargins(0, 0, 0, 0)

        source_group = QGroupBox("Distribution source")
        source_layout = QGridLayout(source_group)
        source_layout.setHorizontalSpacing(10)
        source_layout.setVerticalSpacing(8)

        self.distribution_source_combo = QComboBox()
        self.distribution_source_combo.currentIndexChanged.connect(self.refresh_distribution_controls)
        source_layout.addWidget(QLabel("Source table"), 0, 0)
        source_layout.addWidget(self.distribution_source_combo, 1, 0, 1, 2)

        self.distribution_row_limit_spin = QSpinBox()
        self.distribution_row_limit_spin.setRange(25, 5000)
        self.distribution_row_limit_spin.setValue(1000)
        self.distribution_row_limit_spin.valueChanged.connect(self.refresh_distribution_preview)
        source_layout.addWidget(QLabel("Rows to include"), 0, 2)
        source_layout.addWidget(self.distribution_row_limit_spin, 1, 2)

        self.distribution_filter_column_combo = QComboBox()
        self.distribution_filter_column_combo.currentIndexChanged.connect(self.refresh_distribution_controls)
        source_layout.addWidget(QLabel("Filter column"), 2, 0)
        source_layout.addWidget(self.distribution_filter_column_combo, 3, 0)

        self.distribution_filter_operator_combo = QComboBox()
        self.distribution_filter_operator_combo.addItems(FILTER_OPERATORS)
        self.distribution_filter_operator_combo.currentIndexChanged.connect(self.refresh_distribution_preview)
        source_layout.addWidget(QLabel("Operator"), 2, 1)
        source_layout.addWidget(self.distribution_filter_operator_combo, 3, 1)

        self.distribution_filter_value_edit = QPlainTextEdit()
        self.distribution_filter_value_edit.setPlaceholderText("Optional filter value")
        self.distribution_filter_value_edit.setMaximumHeight(42)
        self.distribution_filter_value_edit.textChanged.connect(self.refresh_distribution_preview)
        source_layout.addWidget(QLabel("Value"), 2, 2)
        source_layout.addWidget(self.distribution_filter_value_edit, 3, 2)
        layout.addWidget(source_group)

        controls_group = QGroupBox("Distribution controls")
        controls_layout = QGridLayout(controls_group)
        controls_layout.setHorizontalSpacing(10)
        controls_layout.setVerticalSpacing(8)

        self.distribution_metric_combo = QComboBox()
        self.distribution_metric_combo.currentIndexChanged.connect(self.refresh_distribution_metric_bounds)
        controls_layout.addWidget(QLabel("Primary metric"), 0, 0)
        controls_layout.addWidget(self.distribution_metric_combo, 1, 0)

        self.distribution_secondary_combo = QComboBox()
        self.distribution_secondary_combo.currentIndexChanged.connect(self.schedule_distribution_render)
        controls_layout.addWidget(QLabel("Secondary metric"), 0, 1)
        controls_layout.addWidget(self.distribution_secondary_combo, 1, 1)

        self.distribution_lower_spin = QDoubleSpinBox()
        self.distribution_lower_spin.setDecimals(6)
        self.distribution_lower_spin.setRange(-1000000, 1000000)
        self.distribution_lower_spin.valueChanged.connect(self.on_distribution_bounds_changed)
        controls_layout.addWidget(QLabel("Lower bound"), 0, 2)
        controls_layout.addWidget(self.distribution_lower_spin, 1, 2)

        self.distribution_upper_spin = QDoubleSpinBox()
        self.distribution_upper_spin.setDecimals(6)
        self.distribution_upper_spin.setRange(-1000000, 1000000)
        self.distribution_upper_spin.valueChanged.connect(self.on_distribution_bounds_changed)
        controls_layout.addWidget(QLabel("Upper bound"), 0, 3)
        controls_layout.addWidget(self.distribution_upper_spin, 1, 3)

        self.distribution_lower_slider = QSlider(Qt.Horizontal)
        self.distribution_lower_slider.setRange(0, 1000)
        self.distribution_lower_slider.valueChanged.connect(self.on_distribution_slider_changed)
        controls_layout.addWidget(self.distribution_lower_slider, 2, 2)

        self.distribution_upper_slider = QSlider(Qt.Horizontal)
        self.distribution_upper_slider.setRange(0, 1000)
        self.distribution_upper_slider.setValue(1000)
        self.distribution_upper_slider.valueChanged.connect(self.on_distribution_slider_changed)
        controls_layout.addWidget(self.distribution_upper_slider, 2, 3)

        self.distribution_band_label = QLabel("Tune the selected band after filtering the table.")
        self.distribution_band_label.setWordWrap(True)
        controls_layout.addWidget(self.distribution_band_label, 3, 0, 1, 4)
        layout.addWidget(controls_group)

        self.distribution_info_label = QLabel("Choose a source table and metric to build a gated distribution.")
        self.distribution_info_label.setWordWrap(True)
        layout.addWidget(self.distribution_info_label)

        image_splitter = QSplitter(Qt.Horizontal)
        image_splitter.setChildrenCollapsible(False)
        self.distribution_image = QLabel()
        self.configure_preview_label(self.distribution_image, "Distribution previews update automatically here.", minimum_height=240)
        image_splitter.addWidget(self.distribution_image)

        self.distribution_scatter_image = QLabel()
        self.configure_preview_label(
            self.distribution_scatter_image,
            "Choose a secondary metric to preview gated scatter here.",
            minimum_height=240,
        )
        image_splitter.addWidget(self.distribution_scatter_image)
        image_splitter.setStretchFactor(0, 1)
        image_splitter.setStretchFactor(1, 1)
        image_splitter.setSizes([560, 560])
        layout.addWidget(image_splitter, stretch=1)

        self.distribution_table_view = QTableView()
        self.distribution_table_view.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.distribution_table_view.setModel(self.distribution_model)
        layout.addWidget(self.distribution_table_view, stretch=1)
        return self.create_scroll_area(widget)

    def set_workspace(self, workspace: Any | None, catalog_bundle: CatalogBundle) -> None:
        self.workspace = workspace
        self.catalog_bundle = catalog_bundle
        self.graph_sources, self.graph_source_warnings = load_workspace_graph_sources(workspace, catalog_bundle)
        self.warning_label.setText("\n".join(self.graph_source_warnings))
        self.populate_source_options()

    def load_formula_preset(self) -> None:
        preset_name = self.formula_preset_combo.currentText()
        self.formula_editor.setPlainText(FORMULA_PRESETS.get(preset_name, ""))

    def active_formula_source_frame(self) -> pd.DataFrame:
        source_name = self.formula_source_combo.currentText()
        frame = self.graph_sources.get(source_name, pd.DataFrame()).copy()
        if frame.empty:
            return frame
        if len(frame) > self.formula_row_limit_spin.value():
            frame = frame.head(self.formula_row_limit_spin.value()).copy()
        filter_column = self.formula_filter_column_combo.currentText()
        operator = self.formula_filter_operator_combo.currentText()
        filter_value = self.formula_filter_value_edit.toPlainText()
        filtered, warning = apply_dataframe_filter(frame, filter_column, operator, filter_value)
        self.formula_source_info_label.setText(
            warning or f"{len(filtered)} rows available for auto-mapping. Adjust sliders after the suggestions fill in."
        )
        return filtered

    def refresh_formula_preview(self) -> None:
        self.active_formula_source_frame()
        for control in self.variable_controls.values():
            self.apply_variable_mapping(control)
        self.schedule_function_render()

    def refresh_formula_source_controls(self) -> None:
        source_name = self.formula_source_combo.currentText()
        frame = self.graph_sources.get(source_name, pd.DataFrame())
        columns = frame.columns.tolist()
        for combo, values in (
            (self.formula_filter_column_combo, [""] + columns),
        ):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(values)
            combo.blockSignals(False)
            if current:
                index = combo.findText(current)
                if index >= 0:
                    combo.setCurrentIndex(index)
        self.refresh_formula_preview()
        self.refresh_variable_controls()

    def refresh_variable_controls(self) -> None:
        variable_names = extract_formula_variables(self.formula_editor.toPlainText())
        formula_frame = self.active_formula_source_frame()
        numeric_columns = [
            column
            for column in formula_frame.columns
            if pd.api.types.is_numeric_dtype(formula_frame[column]) or to_numeric_series(formula_frame[column]).notna().sum() > 0
        ]
        existing_state = {
            name: {
                "min": control.min_spin.value(),
                "max": control.max_spin.value(),
                "value": control.value(),
                "mapped_column": control.mapped_column(),
                "mapped_mode": control.mapped_mode(),
            }
            for name, control in self.variable_controls.items()
        }
        while self.variable_container_layout.count():
            item = self.variable_container_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.variable_controls = {}
        if not variable_names:
            message = QLabel("No extra variables detected. Expressions can use `x` directly or add names like `mu`, `sigma`, `gain`, or `cutoff` to get sliders.")
            message.setWordWrap(True)
            self.variable_container_layout.addWidget(message)
            self.variable_container_layout.addStretch(1)
            return

        for variable_name in variable_names:
            suggested_column = suggest_variable_column(variable_name, numeric_columns)
            suggested_mode = default_reference_mode(variable_name)
            state = existing_state.get(
                variable_name,
                {
                    "min": -5.0,
                    "max": 5.0,
                    "value": 1.0,
                    "mapped_column": suggested_column,
                    "mapped_mode": suggested_mode,
                },
            )
            if variable_name in {"sigma", "wide_sigma", "gain", "amplitude", "height"}:
                state["min"] = max(0.01, state["min"])
            control = VariableControl(variable_name, state["min"], state["max"], state["value"])
            control.set_mapping_options(
                numeric_columns,
                selected_column=str(state.get("mapped_column") or suggested_column),
                selected_mode=str(state.get("mapped_mode") or suggested_mode),
            )
            control.mappingChanged.connect(lambda *_args, control=control: self.apply_variable_mapping(control))
            control.changed.connect(self.schedule_function_render)
            self.variable_container_layout.addWidget(control)
            self.variable_controls[variable_name] = control
            self.apply_variable_mapping(control)
        self.variable_container_layout.addStretch(1)
        self.schedule_function_render()

    def function_variables(self) -> dict[str, float]:
        return {name: control.value() for name, control in self.variable_controls.items()}

    def apply_variable_mapping(self, control: VariableControl) -> None:
        column_name = control.mapped_column()
        if not column_name:
            return
        frame = self.active_formula_source_frame()
        if column_name not in frame.columns:
            return
        summary = summarize_reference_series(frame[column_name], control.mapped_mode())
        if summary is None:
            return
        minimum, maximum, value = summary
        control.min_spin.blockSignals(True)
        control.max_spin.blockSignals(True)
        control.min_spin.setValue(minimum)
        control.max_spin.setValue(maximum)
        control.min_spin.blockSignals(False)
        control.max_spin.blockSignals(False)
        control.set_value(value)
        self.schedule_function_render()

    def set_preview_image(self, label: QLabel, pixmap_bytes: bytes | None, empty_message: str) -> None:
        if not pixmap_bytes:
            label.setPixmap(QPixmap())
            label.setText(empty_message)
            return
        pixmap = QPixmap()
        pixmap.loadFromData(pixmap_bytes)
        if pixmap.isNull():
            label.setPixmap(QPixmap())
            label.setText(empty_message)
            return
        label.setText("")
        label.setPixmap(pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        for label in (self.function_image, self.dataset_image, self.distribution_image, self.distribution_scatter_image):
            pixmap = label.pixmap()
            if pixmap is not None and not pixmap.isNull():
                label.setPixmap(pixmap.scaled(label.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def render_function_graph(self) -> None:
        fig, errors = plot_formula_studio(
            self.formula_editor.toPlainText(),
            self.x_min_spin.value(),
            self.x_max_spin.value(),
            self.samples_spin.value(),
            self.function_variables(),
            separate_panels=self.formula_separate_check.isChecked(),
            fill_area=self.formula_fill_check.isChecked(),
            log_y=self.formula_log_y_check.isChecked(),
            step_mode=self.formula_step_check.isChecked(),
        )
        self.function_error_box.setPlainText("\n".join(errors))
        if fig is None:
            self.set_preview_image(self.function_image, None, "Function graph previews update automatically here.")
            return
        png_bytes = figure_to_png_bytes(fig)
        plt.close(fig)
        self.set_preview_image(self.function_image, png_bytes, "Function graph previews update automatically here.")

    def populate_source_options(self) -> None:
        self.populate_source_combo(self.formula_source_combo)
        self.populate_source_combo(self.dataset_source_combo)
        self.populate_source_combo(self.distribution_source_combo)
        self.refresh_formula_source_controls()
        self.refresh_dataset_controls()
        self.refresh_distribution_controls()

    def populate_source_combo(self, combo: QComboBox) -> None:
        current = combo.currentText()
        combo.blockSignals(True)
        combo.clear()
        combo.addItems(sorted(self.graph_sources))
        combo.blockSignals(False)
        if current:
            index = combo.findText(current)
            if index >= 0:
                combo.setCurrentIndex(index)
            elif combo.count() > 0:
                combo.setCurrentIndex(0)
        elif combo.count() > 0:
            combo.setCurrentIndex(0)

    def active_source_frame(self) -> pd.DataFrame:
        source_name = self.dataset_source_combo.currentText()
        frame = self.graph_sources.get(source_name, pd.DataFrame()).copy()
        if frame.empty:
            return frame
        if len(frame) > self.row_limit_spin.value():
            frame = frame.head(self.row_limit_spin.value()).copy()
        filter_column = self.filter_column_combo.currentText()
        operator = self.filter_operator_combo.currentText()
        filter_value = self.filter_value_edit.toPlainText()
        filtered, warning = apply_dataframe_filter(frame, filter_column, operator, filter_value)
        self.dataset_info_label.setText(warning or f"{len(filtered)} rows available after filtering.")
        return filtered

    def refresh_dataset_preview(self) -> None:
        preview = self.active_source_frame()
        self.preview_model.set_frame(preview.head(200))
        self.dataset_table_view.resizeColumnsToContents()
        self.schedule_dataset_render()

    def refresh_dataset_controls(self) -> None:
        source_name = self.dataset_source_combo.currentText()
        frame = self.graph_sources.get(source_name, pd.DataFrame())
        columns = frame.columns.tolist()
        numeric_columns = [
            column
            for column in columns
            if pd.api.types.is_numeric_dtype(frame[column]) or to_numeric_series(frame[column]).notna().sum() > 0
        ]
        categorical_columns = [column for column in columns if column not in numeric_columns]

        for combo, values in (
            (self.filter_column_combo, [""] + columns),
            (self.x_column_combo, numeric_columns),
            (self.group_column_combo, [""] + categorical_columns),
            (self.error_column_combo, [""] + numeric_columns),
        ):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(values)
            combo.blockSignals(False)
            if current:
                index = combo.findText(current)
                if index >= 0:
                    combo.setCurrentIndex(index)

        selected_x = self.x_column_combo.currentText()
        y_candidates = [column for column in numeric_columns if column != selected_x]
        self.populate_list_widget(self.y_columns_list, y_candidates)
        self.populate_list_widget(self.metric_columns_list, numeric_columns)

        relation_chart = self.chart_type_combo.currentText() in RELATION_CHART_TYPES
        self.x_column_combo.setEnabled(relation_chart)
        self.error_column_combo.setEnabled(relation_chart)
        self.y_columns_list.setEnabled(relation_chart)
        self.metric_columns_list.setEnabled(not relation_chart)
        self.smoothing_spin.setEnabled(relation_chart)
        self.refresh_dataset_preview()

    def populate_list_widget(self, widget: QListWidget, columns: list[str]) -> None:
        existing_selection = {item.text() for item in widget.selectedItems()}
        widget.clear()
        for column in columns:
            item = QListWidgetItem(column)
            widget.addItem(item)
            if column in existing_selection or (not existing_selection and widget.count() <= 2):
                item.setSelected(True)

    def selected_list_values(self, widget: QListWidget) -> list[str]:
        return [item.text() for item in widget.selectedItems()]

    def render_dataset_graph(self) -> None:
        frame = self.active_source_frame()
        if frame.empty:
            self.set_preview_image(self.dataset_image, None, "No rows remain after filtering.")
            self.preview_model.set_frame(frame)
            return
        chart_type = self.chart_type_combo.currentText()
        relation_chart = chart_type in RELATION_CHART_TYPES

        fig, warnings = plot_dataset_graph(
            frame,
            chart_type,
            x_column=self.x_column_combo.currentText() or None,
            y_columns=self.selected_list_values(self.y_columns_list) if relation_chart else None,
            metric_columns=self.selected_list_values(self.metric_columns_list) if not relation_chart else None,
            group_column=self.group_column_combo.currentText() or None,
            error_column=self.error_column_combo.currentText() or None,
            separate_panels=self.separate_panels_check.isChecked(),
            log_x=self.log_x_check.isChecked(),
            log_y=self.log_y_check.isChecked(),
            smoothing_window=self.smoothing_spin.value(),
        )
        self.preview_model.set_frame(frame.head(200))
        self.dataset_table_view.resizeColumnsToContents()
        self.dataset_info_label.setText("\n".join(warnings) if warnings else f"{len(frame)} rows graphed from {self.dataset_source_combo.currentText()}.")
        if fig is None:
            self.set_preview_image(self.dataset_image, None, "Dataset graph previews update automatically here.")
            return
        png_bytes = figure_to_png_bytes(fig)
        plt.close(fig)
        self.set_preview_image(self.dataset_image, png_bytes, "Dataset graph previews update automatically here.")

    def active_distribution_frame(self) -> pd.DataFrame:
        source_name = self.distribution_source_combo.currentText()
        frame = self.graph_sources.get(source_name, pd.DataFrame()).copy()
        if frame.empty:
            return frame
        if len(frame) > self.distribution_row_limit_spin.value():
            frame = frame.head(self.distribution_row_limit_spin.value()).copy()
        filter_column = self.distribution_filter_column_combo.currentText()
        operator = self.distribution_filter_operator_combo.currentText()
        filter_value = self.distribution_filter_value_edit.toPlainText()
        filtered, warning = apply_dataframe_filter(frame, filter_column, operator, filter_value)
        self.distribution_info_label.setText(warning or f"{len(filtered)} rows available after filtering.")
        return filtered

    def refresh_distribution_preview(self) -> None:
        frame = self.active_distribution_frame()
        self.distribution_model.set_frame(frame.head(200))
        self.distribution_table_view.resizeColumnsToContents()
        self.schedule_distribution_render()

    def refresh_distribution_controls(self) -> None:
        source_name = self.distribution_source_combo.currentText()
        frame = self.graph_sources.get(source_name, pd.DataFrame())
        columns = frame.columns.tolist()
        numeric_columns = [
            column
            for column in columns
            if pd.api.types.is_numeric_dtype(frame[column]) or to_numeric_series(frame[column]).notna().sum() > 0
        ]

        for combo, values in (
            (self.distribution_filter_column_combo, [""] + columns),
            (self.distribution_metric_combo, numeric_columns),
            (self.distribution_secondary_combo, [""] + numeric_columns),
        ):
            current = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            combo.addItems(values)
            combo.blockSignals(False)
            if current:
                index = combo.findText(current)
                if index >= 0:
                    combo.setCurrentIndex(index)

        self.refresh_distribution_metric_bounds()
        self.refresh_distribution_preview()

    def refresh_distribution_metric_bounds(self) -> None:
        frame = self.active_distribution_frame()
        metric_name = self.distribution_metric_combo.currentText()
        secondary_current = self.distribution_secondary_combo.currentText()
        secondary_options = [""] + [column for column in frame.columns if column != metric_name and (pd.api.types.is_numeric_dtype(frame[column]) or to_numeric_series(frame[column]).notna().sum() > 0)]
        self.distribution_secondary_combo.blockSignals(True)
        self.distribution_secondary_combo.clear()
        self.distribution_secondary_combo.addItems(secondary_options)
        self.distribution_secondary_combo.blockSignals(False)
        if secondary_current:
            secondary_index = self.distribution_secondary_combo.findText(secondary_current)
            if secondary_index >= 0:
                self.distribution_secondary_combo.setCurrentIndex(secondary_index)
        if metric_name not in frame.columns:
            self.distribution_lower_spin.setEnabled(False)
            self.distribution_upper_spin.setEnabled(False)
            self.distribution_lower_slider.setEnabled(False)
            self.distribution_upper_slider.setEnabled(False)
            self.distribution_band_label.setText("Choose a numeric metric to unlock the band controls.")
            self.refresh_distribution_preview()
            return

        series = to_numeric_series(frame[metric_name]).dropna()
        if series.empty:
            self.distribution_lower_spin.setEnabled(False)
            self.distribution_upper_spin.setEnabled(False)
            self.distribution_lower_slider.setEnabled(False)
            self.distribution_upper_slider.setEnabled(False)
            self.distribution_band_label.setText("The selected metric has no numeric values after filtering.")
            self.refresh_distribution_preview()
            return

        self.distribution_lower_spin.setEnabled(True)
        self.distribution_upper_spin.setEnabled(True)
        self.distribution_lower_slider.setEnabled(True)
        self.distribution_upper_slider.setEnabled(True)

        series_min = float(series.min())
        series_max = float(series.max())
        step = slider_step(series_min, series_max)
        lower_default = float(series.quantile(0.1))
        upper_default = float(series.quantile(0.9))

        current_lower = clamp_float(self.distribution_lower_spin.value(), series_min, series_max)
        current_upper = clamp_float(self.distribution_upper_spin.value(), series_min, series_max)
        if current_upper <= current_lower:
            current_lower = lower_default
            current_upper = upper_default if upper_default > lower_default else series_max
        current_lower = clamp_float(current_lower, series_min, series_max)
        current_upper = clamp_float(max(current_upper, current_lower), series_min, series_max)

        for spin, value in (
            (self.distribution_lower_spin, current_lower),
            (self.distribution_upper_spin, current_upper),
        ):
            spin.blockSignals(True)
            spin.setRange(series_min, series_max)
            spin.setSingleStep(step)
            spin.setValue(value)
            spin.blockSignals(False)

        self.sync_distribution_sliders()
        self.update_distribution_band_label(series)
        self.refresh_distribution_preview()

    def sync_distribution_sliders(self) -> None:
        minimum = self.distribution_lower_spin.minimum()
        maximum = self.distribution_lower_spin.maximum()
        span = maximum - minimum
        if span <= 0:
            return
        lower_value = self.distribution_lower_spin.value()
        upper_value = self.distribution_upper_spin.value()
        lower_slider = int(round(((lower_value - minimum) / span) * 1000))
        upper_slider = int(round(((upper_value - minimum) / span) * 1000))
        self.distribution_lower_slider.blockSignals(True)
        self.distribution_upper_slider.blockSignals(True)
        self.distribution_lower_slider.setValue(lower_slider)
        self.distribution_upper_slider.setValue(max(upper_slider, lower_slider))
        self.distribution_lower_slider.blockSignals(False)
        self.distribution_upper_slider.blockSignals(False)

    def on_distribution_slider_changed(self) -> None:
        minimum = self.distribution_lower_spin.minimum()
        maximum = self.distribution_lower_spin.maximum()
        span = maximum - minimum
        if span <= 0:
            return
        lower_value = minimum + (self.distribution_lower_slider.value() / 1000.0) * span
        upper_value = minimum + (self.distribution_upper_slider.value() / 1000.0) * span
        if upper_value < lower_value:
            upper_value = lower_value
            self.distribution_upper_slider.blockSignals(True)
            self.distribution_upper_slider.setValue(self.distribution_lower_slider.value())
            self.distribution_upper_slider.blockSignals(False)
        self.distribution_lower_spin.blockSignals(True)
        self.distribution_upper_spin.blockSignals(True)
        self.distribution_lower_spin.setValue(lower_value)
        self.distribution_upper_spin.setValue(upper_value)
        self.distribution_lower_spin.blockSignals(False)
        self.distribution_upper_spin.blockSignals(False)
        self.update_distribution_band_from_controls()

    def on_distribution_bounds_changed(self) -> None:
        lower_value = self.distribution_lower_spin.value()
        upper_value = self.distribution_upper_spin.value()
        if upper_value < lower_value:
            self.distribution_upper_spin.blockSignals(True)
            self.distribution_upper_spin.setValue(lower_value)
            self.distribution_upper_spin.blockSignals(False)
        self.sync_distribution_sliders()
        self.update_distribution_band_from_controls()

    def update_distribution_band_from_controls(self) -> None:
        frame = self.active_distribution_frame()
        metric_name = self.distribution_metric_combo.currentText()
        if metric_name not in frame.columns:
            self.refresh_distribution_preview()
            return
        series = to_numeric_series(frame[metric_name]).dropna()
        if series.empty:
            self.refresh_distribution_preview()
            return
        self.update_distribution_band_label(series)
        self.refresh_distribution_preview()

    def update_distribution_band_label(self, series: pd.Series) -> None:
        lower = self.distribution_lower_spin.value()
        upper = self.distribution_upper_spin.value()
        lower_pct = percentile_for_value(series, lower)
        upper_pct = percentile_for_value(series, upper)
        selected_share = float(((series >= lower) & (series <= upper)).mean() * 100) if len(series) else 0.0
        self.distribution_band_label.setText(
            f"Selected band: {lower:.4g} to {upper:.4g} • {selected_share:.1f}% of rows • percentile window {lower_pct:.1f}% to {upper_pct:.1f}%."
        )

    def render_distribution_graph(self) -> None:
        frame = self.active_distribution_frame()
        metric_name = self.distribution_metric_combo.currentText()
        secondary_metric = self.distribution_secondary_combo.currentText()
        if frame.empty or metric_name not in frame.columns:
            self.set_preview_image(self.distribution_image, None, "Distribution previews update automatically here.")
            self.set_preview_image(self.distribution_scatter_image, None, "Choose a secondary metric to preview gated scatter here.")
            self.distribution_model.set_frame(frame.head(200))
            return

        metric_series = to_numeric_series(frame[metric_name])
        lower_bound = self.distribution_lower_spin.value()
        upper_bound = self.distribution_upper_spin.value()
        gate_mask = (metric_series >= lower_bound) & (metric_series <= upper_bound)

        suite_fig = plot_distribution_suite(
            frame,
            metric_name,
            lower_bound=lower_bound,
            upper_bound=upper_bound,
            highlight_mask=gate_mask,
        )
        if suite_fig is None:
            self.set_preview_image(self.distribution_image, None, "Distribution previews update automatically here.")
        else:
            suite_png = figure_to_png_bytes(suite_fig)
            plt.close(suite_fig)
            self.set_preview_image(self.distribution_image, suite_png, "Distribution previews update automatically here.")

        if secondary_metric and secondary_metric in frame.columns and secondary_metric != metric_name:
            scatter_fig = plot_gate_scatter(frame, metric_name, secondary_metric, gate_mask)
            if scatter_fig is None:
                self.set_preview_image(self.distribution_scatter_image, None, "Choose a secondary metric to preview gated scatter here.")
            else:
                scatter_png = figure_to_png_bytes(scatter_fig)
                plt.close(scatter_fig)
                self.set_preview_image(
                    self.distribution_scatter_image,
                    scatter_png,
                    "Choose a secondary metric to preview gated scatter here.",
                )
        else:
            self.set_preview_image(self.distribution_scatter_image, None, "Choose a secondary metric to preview gated scatter here.")

        table_frame = frame.assign(in_selected_band=gate_mask.fillna(False))
        self.distribution_model.set_frame(table_frame.sort_values("in_selected_band", ascending=False).head(200))
        self.distribution_table_view.resizeColumnsToContents()
        selected_rows = int(gate_mask.fillna(False).sum())
        self.distribution_info_label.setText(
            f"{selected_rows} of {len(frame)} rows fall inside the selected band from {self.distribution_source_combo.currentText()}."
        )

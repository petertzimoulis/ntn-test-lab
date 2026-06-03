from __future__ import annotations

import io
import math
import re
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .catalog_loader import CatalogBundle
from .load_data import discover_input_files, load_input_tables


FORMULA_PRESETS = {
    "Bell Curve": "\n".join(
        [
            "Standard normal: exp(-0.5 * ((x - mu) / sigma)**2) / (sigma * sqrt(2*pi))",
            "Wide bell: exp(-0.5 * ((x - mu) / wide_sigma)**2) / (wide_sigma * sqrt(2*pi))",
        ]
    ),
    "Signal Playground": "\n".join(
        [
            "Damped sine: amplitude * exp(-decay * x) * sin(freq * x)",
            "Shifted cosine: 0.45 * cos(1.2 * x - phase)",
            "Trend: slope * x - 0.3",
        ]
    ),
    "Classification Curves": "\n".join(
        [
            "Sigmoid: 1 / (1 + exp(-(x - midpoint) * gain))",
            "Thresholded score: where(x > cutoff, high_value, low_value)",
        ]
    ),
    "Polynomial Mix": "\n".join(
        [
            "Cubic: cubic_scale*x**3 - linear_scale*x",
            "Quadratic: -quad_scale*(x-shift)**2 + height",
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

RELATION_CHART_TYPES = ("Line", "Scatter", "Error Bars")
DISTRIBUTION_CHART_TYPES = ("Histogram", "Density", "CDF", "CCDF", "Box", "Violin")
FILTER_OPERATORS = ("(none)", "equals", "contains", ">=", "<=", ">", "<")
VARIABLE_REFERENCE_MODES = ("Mean", "Median", "Std Dev", "Min", "Max", "P10", "P90")
RESERVED_FORMULA_NAMES = set(SAFE_MATH_NAMESPACE) | {"x"}


def to_numeric_series(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def slider_step(minimum: float, maximum: float) -> float:
    span = abs(maximum - minimum)
    if span <= 1:
        return max(span / 200, 0.001)
    if span <= 10:
        return max(span / 200, 0.01)
    if span <= 200:
        return max(span / 200, 0.1)
    return max(span / 250, 1.0)


def clamp_float(value: float, lower: float, upper: float) -> float:
    return float(min(max(value, lower), upper))


def percentile_for_value(series: pd.Series, value: float) -> float:
    numeric = to_numeric_series(series).dropna()
    if numeric.empty:
        return 0.0
    return float((numeric <= value).mean() * 100)


def normalize_identifier(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def default_reference_mode(variable_name: str) -> str:
    normalized = normalize_identifier(variable_name)
    if normalized in {"sigma", "widesigma", "std", "stdev", "stddev"}:
        return "Std Dev"
    if normalized in {"lowvalue", "minimum", "min"}:
        return "Min"
    if normalized in {"highvalue", "maximum", "max", "height", "amplitude"}:
        return "Max"
    if normalized in {"cutoff", "threshold"}:
        return "P90"
    return "Mean"


def suggest_variable_column(variable_name: str, numeric_columns: Sequence[str]) -> str:
    if not numeric_columns:
        return ""
    normalized_variable = normalize_identifier(variable_name)
    normalized_columns = {column: normalize_identifier(column) for column in numeric_columns}

    exact_matches = [column for column, normalized in normalized_columns.items() if normalized == normalized_variable]
    if exact_matches:
        return exact_matches[0]

    partial_matches = [
        column
        for column, normalized in normalized_columns.items()
        if normalized_variable and (normalized_variable in normalized or normalized in normalized_variable)
    ]
    if partial_matches:
        return partial_matches[0]

    preferred_names = {
        "mu": ("mean", "avg", "average", "score", "value", "x"),
        "sigma": ("std", "spread", "width", "score", "value", "x"),
        "widesigma": ("std", "spread", "width", "score", "value", "x"),
        "midpoint": ("mid", "center", "score", "value", "x"),
        "cutoff": ("cut", "threshold", "score", "value", "x"),
        "shift": ("offset", "score", "value", "x"),
        "height": ("score", "value", "peak", "y"),
        "amplitude": ("score", "value", "peak", "y"),
        "highvalue": ("max", "high", "score", "value", "y"),
        "lowvalue": ("min", "low", "score", "value", "y"),
    }
    for token in preferred_names.get(normalized_variable, ()):
        for column, normalized in normalized_columns.items():
            if token in normalized:
                return column

    return list(numeric_columns)[0]


def summarize_reference_series(series: pd.Series, mode: str) -> tuple[float, float, float] | None:
    numeric = to_numeric_series(series).dropna()
    if numeric.empty:
        return None
    series_min = float(numeric.min())
    series_max = float(numeric.max())
    if math.isclose(series_min, series_max):
        series_max = series_min + 1.0

    if mode == "Median":
        value = float(numeric.median())
    elif mode == "Std Dev":
        std_value = float(numeric.std(ddof=0))
        value = max(std_value, 0.01)
        series_min = 0.0
        series_max = max(value * 4, float((numeric.quantile(0.95) - numeric.quantile(0.05)) or 1.0), 1.0)
    elif mode == "Min":
        value = float(numeric.min())
    elif mode == "Max":
        value = float(numeric.max())
    elif mode == "P10":
        value = float(numeric.quantile(0.10))
    elif mode == "P90":
        value = float(numeric.quantile(0.90))
    else:
        value = float(numeric.mean())

    value = clamp_float(value, series_min, series_max)
    return series_min, series_max, value


def plot_palette() -> list[str]:
    return [
        "#0f766e",
        "#1d4ed8",
        "#f97316",
        "#0891b2",
        "#dc2626",
        "#16a34a",
        "#7c3aed",
        "#ca8a04",
    ]


def hex_to_mpl_rgba(hex_color: str, alpha: float) -> tuple[float, float, float, float]:
    color = hex_color.lstrip("#")
    if len(color) != 6:
        return (15 / 255, 118 / 255, 110 / 255, alpha)
    red = int(color[0:2], 16) / 255
    green = int(color[2:4], 16) / 255
    blue = int(color[4:6], 16) / 255
    return (red, green, blue, alpha)


def figure_to_png_bytes(fig: plt.Figure) -> bytes:
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=180, bbox_inches="tight")
    buffer.seek(0)
    return buffer.getvalue()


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


def extract_formula_variables(raw_text: str) -> list[str]:
    variables: set[str] = set()
    token_pattern = re.compile(r"\b[a-zA-Z_]\w*\b")
    for _label, expression in parse_formula_lines(raw_text):
        for token in token_pattern.findall(expression):
            if token in RESERVED_FORMULA_NAMES:
                continue
            variables.add(token)
    return sorted(variables)


def evaluate_formula_expression(expression: str, x_values: np.ndarray, variables: dict[str, float]) -> np.ndarray:
    namespace = dict(SAFE_MATH_NAMESPACE)
    namespace["x"] = x_values
    namespace.update(variables)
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
    variables: dict[str, float],
    separate_panels: bool = False,
    fill_area: bool = False,
    log_y: bool = False,
    step_mode: bool = False,
) -> tuple[plt.Figure | None, list[str]]:
    formulas = parse_formula_lines(raw_text)
    if not formulas:
        return None, ["Add at least one expression to plot."]

    x_values = np.linspace(x_min, x_max, samples)
    palette = plot_palette()
    errors: list[str] = []
    evaluated: list[tuple[str, np.ndarray]] = []
    for label, expression in formulas:
        try:
            y_values = evaluate_formula_expression(expression, x_values, variables)
            finite_mask = np.isfinite(y_values)
            if finite_mask.any():
                evaluated.append((label, y_values))
            else:
                errors.append(f"{label}: produced no finite y-values.")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{label}: {exc}")

    if not evaluated:
        return None, errors or ["No valid expressions were plotted."]

    axis_count = len(evaluated) if separate_panels else 1
    fig, axes = plt.subplots(axis_count, 1, figsize=(8.2, 3.7 * axis_count), sharex=axis_count > 1)
    if not isinstance(axes, np.ndarray):
        axes = np.array([axes])

    for index, (label, y_values) in enumerate(evaluated):
        ax = axes[index if separate_panels else 0]
        color = plot_palette()[index % len(palette)]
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
    palette = plot_palette()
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

    if chart_type in DISTRIBUTION_CHART_TYPES:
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


def plot_distribution_suite(
    df: pd.DataFrame,
    metric: str,
    lower_bound: float | None = None,
    upper_bound: float | None = None,
    highlight_mask: pd.Series | None = None,
    title: str | None = None,
) -> plt.Figure | None:
    series = to_numeric_series(df[metric]).dropna()
    if len(series) < 2:
        return None

    accent_color, highlight_color = plot_palette()[:2]
    mean = float(series.mean())
    std = float(series.std(ddof=0))
    sorted_values = np.sort(series.to_numpy(dtype=float))
    cdf_values = np.arange(1, len(sorted_values) + 1) / len(sorted_values)
    bins = min(20, max(10, int(math.sqrt(len(series)))))
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2))
    hist_ax, cdf_ax = axes

    hist_ax.hist(
        series,
        bins=bins,
        density=True,
        color=hex_to_mpl_rgba(accent_color, 0.38),
        edgecolor=accent_color,
        linewidth=1.1,
    )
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
) -> plt.Figure | None:
    working = df[[x_metric, y_metric]].copy()
    working[x_metric] = to_numeric_series(working[x_metric])
    working[y_metric] = to_numeric_series(working[y_metric])
    working = working.dropna()
    if working.empty:
        return None

    accent_color, highlight_color = plot_palette()[:2]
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


def load_workspace_graph_sources(workspace: Any, catalog_bundle: CatalogBundle) -> tuple[dict[str, pd.DataFrame], list[str]]:
    sources: dict[str, pd.DataFrame] = {}
    warnings: list[str] = []

    if not catalog_bundle.catalog.empty:
        sources["Result Catalog"] = catalog_bundle.catalog.copy()
    if not catalog_bundle.predictions.empty:
        sources["Predictions"] = catalog_bundle.predictions.copy()
    for name, frame in catalog_bundle.raw_tables.items():
        if not frame.empty:
            sources[f"Processed: {name}"] = frame.copy()
    for name, frame in catalog_bundle.context_tables.items():
        if not frame.empty:
            sources[f"Context: {name}"] = frame.copy()

    if workspace is None:
        return sources, warnings

    try:
        files = discover_input_files(workspace.raw_dir)
        tables = load_input_tables(files)
        for name, frame in tables.items():
            if isinstance(frame, pd.DataFrame) and not frame.empty:
                sources[f"Imported: {name}"] = frame.copy()
    except Exception as exc:  # noqa: BLE001
        warnings.append(str(exc))

    return sources, warnings


def apply_dataframe_filter(df: pd.DataFrame, column: str, operator: str, raw_value: str) -> tuple[pd.DataFrame, str | None]:
    if column not in df.columns or operator == "(none)" or not raw_value.strip():
        return df, None

    series = df[column]
    value = raw_value.strip()
    if operator == "contains":
        mask = series.astype(str).str.contains(value, case=False, na=False)
        return df.loc[mask].copy(), None

    numeric_series = to_numeric_series(series)
    if operator in {">=", "<=", ">", "<"}:
        try:
            numeric_value = float(value)
        except ValueError:
            return df, f"Filter value must be numeric for operator {operator}."
        if operator == ">=":
            mask = numeric_series >= numeric_value
        elif operator == "<=":
            mask = numeric_series <= numeric_value
        elif operator == ">":
            mask = numeric_series > numeric_value
        else:
            mask = numeric_series < numeric_value
        return df.loc[mask.fillna(False)].copy(), None

    try:
        numeric_value = float(value)
        numeric_mask = np.isclose(numeric_series, numeric_value, atol=1e-9)
        if numeric_mask.notna().any():
            return df.loc[numeric_mask.fillna(False)].copy(), None
    except ValueError:
        pass

    normalized = series.astype(str).str.strip().str.lower()
    return df.loc[normalized.eq(value.lower())].copy(), None

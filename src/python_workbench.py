from __future__ import annotations

import ast
import contextlib
import io
import traceback
from dataclasses import dataclass
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .catalog_loader import CatalogBundle

WORKBENCH_COLUMN_SHORTCUTS = [
    "subject_id",
    "true_label",
    "track_votes",
    "cascade_votes",
    "track_ratio",
    "vote_margin",
    "raw_total_votes",
    "majority_vote_prediction",
    "confidence_weighted_prediction",
]

WORKBENCH_SNIPPETS: dict[str, str] = {
    "Track beats cascade": (
        'result = df.loc[track_votes > cascade_votes, ["subject_id", "track_votes", "cascade_votes", "true_label"]]\n'
        "result = result.sort_values([\"track_votes\", \"cascade_votes\"], ascending=[False, True]).head(50)\n"
    ),
    "Cascade beats track": (
        'result = df.loc[cascade_votes > track_votes, ["subject_id", "track_votes", "cascade_votes", "true_label"]]\n'
        "result = result.sort_values([\"cascade_votes\", \"track_votes\"], ascending=[False, True]).head(50)\n"
    ),
    "Add vote gap": "result = df.assign(vote_gap=track_votes - cascade_votes).head(100)\n",
    "Top track ratio rows": "result = df.sort_values(\"track_ratio\", ascending=False).head(50)\n",
    "Describe vote columns": (
        'print(df[["track_votes", "cascade_votes", "track_ratio", "vote_margin"]].describe(include="all"))\n'
        "result = df.head(25)\n"
    ),
}

WORKBENCH_STARTER_CODE = """# `df` is the selected table after the optional source filter.
# `track_votes`, `cascade_votes`, `track_ratio`, and `vote_margin`
# are exposed as shortcuts whenever they are available.
# Assign to `result` or `preview_df`, or leave an expression on the last line.

result = df.assign(vote_gap=track_votes - cascade_votes)[
    ["subject_id", "track_votes", "cascade_votes", "vote_gap", "true_label"]
].sort_values("vote_gap", ascending=False).head(25)
"""


@dataclass
class WorkbenchExecutionResult:
    namespace: dict[str, Any]
    stdout: str
    preview_frame: pd.DataFrame
    result_summary: str
    error_text: str | None = None


def build_workbench_namespace(
    graph_sources: dict[str, pd.DataFrame],
    catalog_bundle: CatalogBundle,
    selected_source_name: str,
    filtered_frame: pd.DataFrame,
) -> dict[str, Any]:
    sources = {name: frame.copy() for name, frame in graph_sources.items()}
    selected_source = sources.get(selected_source_name, pd.DataFrame()).copy()
    active_frame = filtered_frame.copy() if isinstance(filtered_frame, pd.DataFrame) else pd.DataFrame()
    raw_tables = {name: frame.copy() for name, frame in catalog_bundle.raw_tables.items()}
    context_tables = {name: frame.copy() for name, frame in catalog_bundle.context_tables.items()}
    vote_context = context_tables.get("vote_context", pd.DataFrame()).copy()

    def source(name: str) -> pd.DataFrame:
        frame = sources.get(name)
        return frame.copy() if isinstance(frame, pd.DataFrame) else pd.DataFrame()

    namespace: dict[str, Any] = {
        "__name__": "__workbench__",
        "pd": pd,
        "np": np,
        "plt": plt,
        "df": active_frame,
        "selected_df": active_frame.copy(),
        "source_df": selected_source,
        "selected_source_name": selected_source_name,
        "source": source,
        "sources": sources,
        "catalog": catalog_bundle.catalog.copy(),
        "predictions": catalog_bundle.predictions.copy(),
        "raw_tables": raw_tables,
        "context_tables": context_tables,
        "vote_context": vote_context,
    }

    primary_frame = active_frame if not active_frame.empty else vote_context
    _attach_column_shortcuts(namespace, primary_frame, vote_context)
    return namespace


def run_workbench_code(code: str, namespace: dict[str, Any]) -> WorkbenchExecutionResult:
    execution_namespace = dict(namespace)
    stdout_buffer = io.StringIO()
    compiled = _compile_workbench_code(code)
    error_text: str | None = None
    with contextlib.redirect_stdout(stdout_buffer):
        try:
            exec(compiled, {"__builtins__": __builtins__}, execution_namespace)
        except Exception:  # noqa: BLE001
            error_text = traceback.format_exc()

    stdout = stdout_buffer.getvalue().strip()
    result_value = execution_namespace.get("result", execution_namespace.get("_last_value"))
    preview_value = execution_namespace.get("preview_df", result_value)
    preview_frame = _coerce_preview_frame(preview_value)
    summary = _summarize_result(result_value, preview_frame, error_text)
    return WorkbenchExecutionResult(
        namespace=execution_namespace,
        stdout=stdout,
        preview_frame=preview_frame,
        result_summary=summary,
        error_text=error_text,
    )


def _attach_column_shortcuts(namespace: dict[str, Any], primary_frame: pd.DataFrame, vote_context: pd.DataFrame) -> None:
    for column in WORKBENCH_COLUMN_SHORTCUTS:
        if column in primary_frame.columns:
            namespace[column] = primary_frame[column].copy()
        elif primary_frame.empty and column in vote_context.columns:
            namespace[column] = vote_context[column].copy()
        if column in vote_context.columns:
            namespace[f"vote_context_{column}"] = vote_context[column].copy()


def _compile_workbench_code(code: str):
    tree = ast.parse(code or "pass", mode="exec")
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        tree.body[-1] = ast.Assign(
            targets=[ast.Name(id="_last_value", ctx=ast.Store())],
            value=tree.body[-1].value,
        )
    ast.fix_missing_locations(tree)
    return compile(tree, "<python-workbench>", "exec")


def _coerce_preview_frame(value: Any) -> pd.DataFrame:
    if isinstance(value, pd.DataFrame):
        return value.head(500).copy()
    if isinstance(value, pd.Series):
        column_name = value.name if value.name is not None else "value"
        return value.head(500).to_frame(name=column_name)
    if isinstance(value, dict):
        return pd.DataFrame([value]).head(500)
    if isinstance(value, (list, tuple)):
        if not value:
            return pd.DataFrame()
        try:
            return pd.DataFrame(value).head(500)
        except Exception:  # noqa: BLE001
            return pd.DataFrame({"value": [repr(value)]})
    if value is None:
        return pd.DataFrame()
    return pd.DataFrame({"result": [value]})


def _summarize_result(result_value: Any, preview_frame: pd.DataFrame, error_text: str | None) -> str:
    if error_text:
        return "Execution stopped with an error."
    if isinstance(result_value, pd.DataFrame):
        return f"Returned DataFrame with {len(result_value)} rows and {len(result_value.columns)} columns."
    if isinstance(result_value, pd.Series):
        return f"Returned Series with {len(result_value)} rows."
    if result_value is None and not preview_frame.empty:
        return f"Previewing {len(preview_frame)} rows from preview_df."
    if result_value is None:
        return "Code ran. Assign to result or preview_df, or leave an expression on the last line."
    return f"Result: {result_value!r}"

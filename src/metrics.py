from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

from .aggregate_votes import MULTICLASS_LABEL_ORDER

LABEL_ORDER = ["Track", "Cascade"]


def compute_binary_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    sample_weight: pd.Series | np.ndarray | None = None,
) -> dict[str, float | int]:
    true_series = pd.Series(y_true, copy=False)
    pred_series = pd.Series(y_pred, copy=False)
    weight_series = (
        pd.Series(sample_weight, index=true_series.index, copy=False)
        if sample_weight is not None
        else pd.Series(1.0, index=true_series.index)
    )
    weight_series = pd.to_numeric(weight_series, errors="coerce").fillna(0.0)

    valid_mask = true_series.notna() & pred_series.notna()
    counted = float(weight_series[valid_mask].sum())
    skipped = float(weight_series[true_series.notna() & pred_series.isna()].sum())

    if counted == 0:
        return {
            "TP": 0,
            "FP": 0,
            "FN": 0,
            "TN": 0,
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "precision": np.nan,
            "recall": np.nan,
            "f1": np.nan,
            "track_recall": np.nan,
            "cascade_recall": np.nan,
            "subjects_counted": 0,
            "subjects_skipped": int(round(skipped)),
        }

    matrix = confusion_matrix(
        true_series[valid_mask],
        pred_series[valid_mask],
        labels=LABEL_ORDER,
        sample_weight=weight_series[valid_mask],
    )
    tp, fn = matrix[0, 0], matrix[0, 1]
    fp, tn = matrix[1, 0], matrix[1, 1]

    accuracy = (tp + tn) / counted if counted else np.nan
    track_recall = tp / (tp + fn) if (tp + fn) else np.nan
    cascade_recall = tn / (tn + fp) if (tn + fp) else np.nan
    balanced_accuracy = np.nanmean([track_recall, cascade_recall])
    precision = tp / (tp + fp) if (tp + fp) else np.nan
    recall = track_recall
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall else 0.0

    return {
        "TP": int(tp),
        "FP": int(fp),
        "FN": int(fn),
        "TN": int(tn),
        "accuracy": float(accuracy),
        "balanced_accuracy": float(balanced_accuracy),
        "precision": float(precision) if not np.isnan(precision) else np.nan,
        "recall": float(recall) if not np.isnan(recall) else np.nan,
        "f1": float(f1) if not np.isnan(f1) else np.nan,
        "track_recall": float(track_recall) if not np.isnan(track_recall) else np.nan,
        "cascade_recall": float(cascade_recall) if not np.isnan(cascade_recall) else np.nan,
        "subjects_counted": int(round(counted)),
        "subjects_skipped": int(round(skipped)),
    }


def rank_methods(summary_df: pd.DataFrame) -> pd.DataFrame:
    ranked = summary_df.copy()
    ranked["accuracy_rank"] = ranked["accuracy"].rank(ascending=False, method="dense")
    ranked = ranked.sort_values(
        by=["accuracy", "balanced_accuracy", "f1", "subjects_counted"],
        ascending=[False, False, False, False],
        na_position="last",
    )
    return ranked.reset_index(drop=True)


def compute_multiclass_metrics(
    y_true: pd.Series,
    y_pred: pd.Series,
    labels: list[str] | None = None,
    sample_weight: pd.Series | np.ndarray | None = None,
) -> dict[str, float | int | str]:
    label_order = labels if labels is not None else MULTICLASS_LABEL_ORDER
    true_series = pd.Series(y_true, copy=False)
    pred_series = pd.Series(y_pred, copy=False)
    weight_series = (
        pd.Series(sample_weight, index=true_series.index, copy=False)
        if sample_weight is not None
        else pd.Series(1.0, index=true_series.index)
    )
    weight_series = pd.to_numeric(weight_series, errors="coerce").fillna(0.0)

    valid_mask = true_series.notna() & pred_series.notna()
    counted = float(weight_series[valid_mask].sum())
    skipped = float(weight_series[true_series.notna() & pred_series.isna()].sum())

    if counted == 0:
        zero_matrix = np.zeros((len(label_order), len(label_order)), dtype=int)
        return {
            "accuracy": np.nan,
            "balanced_accuracy": np.nan,
            "macro_precision": np.nan,
            "macro_recall": np.nan,
            "macro_f1": np.nan,
            "subjects_counted": 0,
            "subjects_skipped": int(round(skipped)),
            "matrix_counts_json": json.dumps(zero_matrix.tolist()),
            "label_order_json": json.dumps(label_order),
        }

    y_true_valid = true_series[valid_mask]
    y_pred_valid = pred_series[valid_mask]
    sample_weight_valid = weight_series[valid_mask]
    matrix = confusion_matrix(y_true_valid, y_pred_valid, labels=label_order, sample_weight=sample_weight_valid)
    row_totals = matrix.sum(axis=1)
    class_recalls = np.divide(
        np.diag(matrix),
        row_totals,
        out=np.full(len(label_order), np.nan, dtype=float),
        where=row_totals > 0,
    )

    accuracy = float(sample_weight_valid[y_true_valid == y_pred_valid].sum() / counted)
    balanced_accuracy = float(np.nanmean(class_recalls))
    macro_precision = float(
        precision_score(
            y_true_valid,
            y_pred_valid,
            labels=label_order,
            average="macro",
            zero_division=0,
            sample_weight=sample_weight_valid,
        )
    )
    macro_recall = float(
        recall_score(
            y_true_valid,
            y_pred_valid,
            labels=label_order,
            average="macro",
            zero_division=0,
            sample_weight=sample_weight_valid,
        )
    )
    macro_f1 = float(
        f1_score(
            y_true_valid,
            y_pred_valid,
            labels=label_order,
            average="macro",
            zero_division=0,
            sample_weight=sample_weight_valid,
        )
    )

    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "subjects_counted": int(round(counted)),
        "subjects_skipped": int(round(skipped)),
        "matrix_counts_json": json.dumps(matrix.tolist()),
        "label_order_json": json.dumps(label_order),
    }

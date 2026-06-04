from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import compute_binary_metrics

LIVE_THRESHOLD_GROUP_COLUMNS = [
    "method_family",
    "method_name",
    "mapping_type",
    "subset_group",
    "count_unit",
    "source_table",
    "vote_gate_type",
    "minimum_total_votes_required",
    "bayesian_prior_strength",
    "classification_depth",
    "raw_classification_cap_per_video",
    "user_z_threshold",
    "selection_size",
    "matrix_count_basis",
]

LIVE_THRESHOLD_PREDICTION_COLUMNS = [
    "method_family",
    "method_name",
    "mapping_type",
    "subset_group",
    "count_unit",
    "vote_gate_type",
    "minimum_total_votes_required",
    "bayesian_prior_strength",
    "classification_depth",
    "raw_classification_cap_per_video",
    "user_z_threshold",
]

MARGIN_THRESHOLD_FAMILIES = {
    "Confident Duck",
    "Summary Export Margin-Gated Majority Vote",
}

METHOD_NAME_THRESHOLD_FAMILIES = {
    "Summary Export Margin-Gated Majority Vote",
}


def supports_live_threshold(catalog_rows: pd.DataFrame, predictions: pd.DataFrame) -> bool:
    if catalog_rows.empty or predictions.empty or "threshold" not in catalog_rows.columns:
        return False
    if catalog_rows["threshold"].dropna().nunique() <= 1:
        return False
    if "method_family" not in catalog_rows.columns:
        return False
    families = catalog_rows["method_family"].dropna().astype(str).unique().tolist()
    return len(families) == 1


def build_live_threshold_rows(
    catalog_rows: pd.DataFrame,
    predictions: pd.DataFrame,
    threshold: float,
) -> pd.DataFrame:
    if not supports_live_threshold(catalog_rows, predictions):
        return catalog_rows.iloc[0:0].copy()

    normalized_threshold = float(threshold)
    family_name = str(catalog_rows["method_family"].dropna().astype(str).iloc[0])
    group_columns = _group_columns_for_family(catalog_rows, family_name)

    derived_rows: list[dict[str, object]] = []
    grouped = catalog_rows.groupby(group_columns, dropna=False, sort=False) if group_columns else [((), catalog_rows)]
    for _group_key, group_frame in grouped:
        template = group_frame.iloc[0].copy()
        matched_predictions = _matching_prediction_rows(group_frame, predictions, family_name)
        if matched_predictions.empty:
            continue

        live_predictions = _apply_live_threshold(matched_predictions, family_name, normalized_threshold)
        if live_predictions.empty:
            continue

        metrics = compute_binary_metrics(
            live_predictions["true_label"],
            live_predictions["prediction"],
            sample_weight=live_predictions.get("contributing_votes"),
        )
        row = template.to_dict()
        row.update(metrics)
        row["threshold"] = normalized_threshold
        row["subjects_counted"] = metrics["subjects_counted"]
        row["subjects_skipped"] = metrics["subjects_skipped"]
        total = metrics["subjects_counted"] + metrics["subjects_skipped"]
        row["coverage"] = (metrics["subjects_counted"] / total) if total else np.nan
        row["confusion_matrix_path"] = ""
        row["comparison_key"] = f"live_threshold::{family_name}::{len(derived_rows)}"
        row["catalog_row_id"] = np.nan
        row["variant_label"] = _live_method_name(template, family_name, normalized_threshold)
        row["variant_handle"] = row["variant_label"]
        row["method_name"] = row["variant_label"]
        existing_notes = str(template.get("notes") or "").strip()
        live_note = f"Live threshold control set to {normalized_threshold:.2f}."
        row["notes"] = live_note if not existing_notes else f"{existing_notes} {live_note}"
        if family_name in MARGIN_THRESHOLD_FAMILIES and "minimum_vote_margin_required" in row:
            row["minimum_vote_margin_required"] = normalized_threshold
        derived_rows.append(row)

    if not derived_rows:
        return catalog_rows.iloc[0:0].copy()
    return pd.DataFrame(derived_rows)


def _group_columns_for_family(catalog_rows: pd.DataFrame, family_name: str) -> list[str]:
    columns = [column for column in LIVE_THRESHOLD_GROUP_COLUMNS if column in catalog_rows.columns]
    if family_name in METHOD_NAME_THRESHOLD_FAMILIES and "method_name" in columns:
        columns.remove("method_name")
    return columns


def _matching_prediction_rows(
    group_frame: pd.DataFrame,
    predictions: pd.DataFrame,
    family_name: str,
) -> pd.DataFrame:
    template = group_frame.iloc[0]
    working = predictions.copy()
    for column in LIVE_THRESHOLD_PREDICTION_COLUMNS:
        if column not in working.columns or column not in group_frame.columns:
            continue
        if family_name in METHOD_NAME_THRESHOLD_FAMILIES and column == "method_name":
            continue
        value = template.get(column)
        if pd.isna(value):
            continue
        working = working[working[column] == value].copy()
    if working.empty:
        return working
    sort_columns = [column for column in ["threshold", "subject_id"] if column in working.columns]
    if sort_columns:
        working = working.sort_values(sort_columns, na_position="last").copy()
    return working.drop_duplicates(subset=["subject_id"], keep="first")


def _apply_live_threshold(predictions: pd.DataFrame, family_name: str, threshold: float) -> pd.DataFrame:
    frame = predictions.copy()
    track_score = pd.to_numeric(frame.get("track_score"), errors="coerce")
    cascade_score = pd.to_numeric(frame.get("cascade_score"), errors="coerce")
    if family_name in MARGIN_THRESHOLD_FAMILIES:
        margin = (track_score - cascade_score).abs() / (track_score + cascade_score).replace({0: np.nan})
        majority_prediction = pd.Series(
            np.where(
                track_score > cascade_score,
                "Track",
                np.where(cascade_score > track_score, "Cascade", pd.NA),
            ),
            index=frame.index,
            dtype=object,
        )
        frame["prediction"] = majority_prediction.where(margin >= threshold, pd.NA)
    else:
        frame["prediction"] = pd.Series(
            np.where(track_score >= threshold, "Track", "Cascade"),
            index=frame.index,
            dtype=object,
        )
        frame["prediction"] = frame["prediction"].where(track_score.notna(), pd.NA)
    return frame


def _live_method_name(template: pd.Series, family_name: str, threshold: float) -> str:
    pieces = [family_name]
    prior = template.get("bayesian_prior_strength")
    if pd.notna(prior):
        pieces.append(f"prior={float(prior):g}")
    minimum_votes = template.get("minimum_total_votes_required")
    if pd.notna(minimum_votes):
        pieces.append(f"min votes>={int(float(minimum_votes))}")
    return " | ".join(pieces) + f" | live thr={threshold:.2f}"

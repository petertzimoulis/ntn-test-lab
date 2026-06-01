from __future__ import annotations

import numpy as np
import pandas as pd


GOLD_MEDAL_LITERATURE_SUMMARY_SPECS = [
    {
        "summary_method_name": "Gold Medal Literature Summary Best Overall",
        "mapping_type": "gold_medal_literature_summary_best_overall",
        "filter_method_prefix": None,
        "label": "overall literature-backed Gold Medal slice",
    },
    {
        "summary_method_name": "Gold Medal Literature Summary Dawid-Skene",
        "mapping_type": "gold_medal_literature_summary_dawid_skene",
        "filter_method_prefix": "Gold Medal Dawid-Skene EM Vote",
        "label": "Dawid-Skene family",
    },
    {
        "summary_method_name": "Gold Medal Literature Summary One-Coin EM",
        "mapping_type": "gold_medal_literature_summary_one_coin_em",
        "filter_method_prefix": "Gold Medal One-Coin EM Vote",
        "label": "one-coin EM family",
    },
    {
        "summary_method_name": "Gold Medal Literature Summary Raykar LOO Skill",
        "mapping_type": "gold_medal_literature_summary_raykar_loo_skill",
        "filter_method_prefix": "Gold Medal Raykar LOO Skill Vote",
        "label": "Raykar LOO skill family",
    },
]


def _candidate_binary_rows(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    required = {"method_name", "accuracy", "balanced_accuracy", "f1", "subjects_counted"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    candidates = frame[
        frame["accuracy"].notna()
        & (pd.to_numeric(frame["subjects_counted"], errors="coerce").fillna(0) > 0)
    ].copy()
    if "TP" in candidates.columns:
        candidates = candidates[candidates["TP"].notna()].copy()
    return candidates


def _add_coverage_first_mix_score(
    frame: pd.DataFrame,
    *,
    counted_column: str = "subjects_counted",
) -> pd.DataFrame:
    scored = frame.copy()
    counted = pd.to_numeric(scored[counted_column], errors="coerce").fillna(0.0)
    max_counted = float(counted.max()) if len(counted) else 0.0
    if max_counted <= 0:
        max_counted = 1.0

    scored["count_share"] = (counted / max_counted).clip(lower=0.0, upper=1.0)
    scored["accuracy_priority_score"] = (
        (0.75 * pd.to_numeric(scored["accuracy"], errors="coerce").fillna(0.0))
        + (0.15 * pd.to_numeric(scored.get("balanced_accuracy"), errors="coerce").fillna(0.0))
        + (0.10 * pd.to_numeric(scored.get("f1"), errors="coerce").fillna(0.0))
    ).clip(lower=0.0, upper=1.0)
    scored["coverage_first_mix_score"] = (
        np.power(scored["count_share"].clip(lower=1e-9), 0.60)
        * np.power(scored["accuracy_priority_score"].clip(lower=1e-9), 0.40)
    )
    return scored


def build_gold_medal_literature_summary_rows(method_comparison: pd.DataFrame) -> pd.DataFrame:
    candidates = _candidate_binary_rows(method_comparison)
    if candidates.empty:
        return pd.DataFrame()

    candidates = candidates[
        candidates["method_family"].eq("Gold Medal Literature Tests")
        & candidates["count_unit"].eq("subject")
    ].copy()
    if candidates.empty:
        return pd.DataFrame()

    summary_rows: list[dict[str, object]] = []
    for spec in GOLD_MEDAL_LITERATURE_SUMMARY_SPECS:
        subset = candidates.copy()
        if spec["filter_method_prefix"] is not None:
            subset = subset[subset["method_name"].str.startswith(spec["filter_method_prefix"], na=False)].copy()
        if subset.empty:
            continue

        subset = subset.sort_values(
            by=["balanced_accuracy", "accuracy", "f1", "subjects_counted"],
            ascending=[False, False, False, False],
            na_position="last",
        )
        best_row = subset.iloc[0].to_dict()
        best_row["source_method_name"] = best_row["method_name"]
        best_row["source_mapping_type"] = best_row["mapping_type"]
        best_row["source_threshold"] = best_row.get("threshold", np.nan)
        best_row["method_name"] = spec["summary_method_name"]
        best_row["method_family"] = "Summary Matrix"
        best_row["mapping_type"] = spec["mapping_type"]
        best_row["subset_group"] = "summary_matrix"
        best_row["notes"] = (
            f"Best {spec['label']}. "
            f"Source method: {best_row['source_method_name']} [{best_row['source_mapping_type']}]"
            + (
                "."
                if pd.isna(best_row["source_threshold"])
                else f", score threshold={float(best_row['source_threshold']):.2f}."
            )
        )
        summary_rows.append(best_row)

    if not summary_rows:
        return pd.DataFrame()

    summary_df = pd.DataFrame(summary_rows)
    summary_df["summary_rank"] = np.arange(1, len(summary_df) + 1)
    return summary_df


def build_top_matrix_rows(*frames: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
    combined = pd.concat([frame for frame in frames if frame is not None and not frame.empty], ignore_index=True, sort=False)
    candidates = _candidate_binary_rows(combined)
    if candidates.empty:
        return pd.DataFrame()
    if "count_unit" in candidates.columns:
        candidates = candidates[candidates["count_unit"].eq("subject")].copy()
    if candidates.empty:
        return pd.DataFrame()

    candidates = _add_coverage_first_mix_score(candidates)
    candidates["threshold_sort"] = pd.to_numeric(candidates.get("threshold"), errors="coerce")
    group_columns = [column for column in ["method_name", "mapping_type", "subset_group"] if column in candidates.columns]
    if group_columns:
        candidates = candidates.sort_values(
            by=[
                "coverage_first_mix_score",
                "subjects_counted",
                "accuracy_priority_score",
                "accuracy",
                "balanced_accuracy",
                "f1",
                "threshold_sort",
            ],
            ascending=[False, False, False, False, False, False, True],
            na_position="last",
        )
        candidates = candidates.drop_duplicates(subset=group_columns, keep="first")

    candidates = candidates.sort_values(
        by=[
            "coverage_first_mix_score",
            "subjects_counted",
            "accuracy_priority_score",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "threshold_sort",
        ],
        ascending=[False, False, False, False, False, False, True],
        na_position="last",
    ).head(top_n).copy()
    candidates["top_matrix_rank"] = np.arange(1, len(candidates) + 1)
    return candidates.drop(columns=["threshold_sort"], errors="ignore").reset_index(drop=True)


def rank_subject_level_methods_for_consensus(method_comparison: pd.DataFrame) -> pd.DataFrame:
    candidates = _candidate_binary_rows(method_comparison)
    if candidates.empty:
        return pd.DataFrame()

    candidates = candidates[
        candidates["count_unit"].eq("subject")
        & candidates["method_name"].notna()
    ].copy()
    if candidates.empty:
        return pd.DataFrame()

    candidates = _add_coverage_first_mix_score(candidates)
    candidates["threshold_sort"] = pd.to_numeric(candidates.get("threshold"), errors="coerce")
    candidates = candidates.sort_values(
        by=[
            "coverage_first_mix_score",
            "subjects_counted",
            "accuracy_priority_score",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "threshold_sort",
        ],
        ascending=[False, False, False, False, False, False, True],
        na_position="last",
    ).reset_index(drop=True)
    candidates["consensus_rank"] = np.arange(1, len(candidates) + 1)
    return candidates.drop(columns=["threshold_sort"], errors="ignore")

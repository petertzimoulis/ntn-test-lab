from __future__ import annotations

import numpy as np
import pandas as pd

CHRISTY_SUMMARY_SPECS = [
    {
        "method_name": "Gold Medal Summary Best Overall",
        "mapping_type": "gold_medal_summary_best_overall",
        "label": "overall",
        "filter_mapping_type": None,
    },
    {
        "method_name": "Gold Medal Summary Best Broad",
        "mapping_type": "gold_medal_summary_best_broad",
        "label": "broad mapping",
        "filter_mapping_type": "broad",
    },
    {
        "method_name": "Gold Medal Summary Best Strict",
        "mapping_type": "gold_medal_summary_best_strict",
        "label": "strict mapping",
        "filter_mapping_type": "strict",
    },
]


def build_christy_summary_rows(method_comparison: pd.DataFrame) -> pd.DataFrame:
    if method_comparison.empty:
        return pd.DataFrame()

    christy_rows = method_comparison[
        (method_comparison["method_name"].str.startswith("Gold Medal", na=False))
        & (method_comparison["count_unit"] == "subject")
        & method_comparison["accuracy"].notna()
        & (method_comparison["subjects_counted"] > 0)
    ].copy()
    if christy_rows.empty:
        return pd.DataFrame()

    summary_rows: list[dict[str, object]] = []
    for spec in CHRISTY_SUMMARY_SPECS:
        subset = christy_rows.copy()
        if spec["filter_mapping_type"] is not None:
            subset = subset[subset["mapping_type"] == spec["filter_mapping_type"]].copy()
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
        best_row["method_name"] = spec["method_name"]
        best_row["method_family"] = "Summary Matrix"
        best_row["mapping_type"] = spec["mapping_type"]
        best_row["subset_group"] = "summary_matrix"
        best_row["notes"] = (
            f"Best Gold Medal genuine-user weighted test for the {spec['label']} slice. "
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

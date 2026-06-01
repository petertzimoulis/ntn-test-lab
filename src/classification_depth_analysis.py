from __future__ import annotations

import numpy as np
import pandas as pd

from .aggregate_votes import aggregate_subject_votes
from .voting_methods import _append_threshold_family, _evaluate_subject_table, _normalize_probability

CLASSIFICATION_DEPTH_TARGETS = [1, 2, 3, 5, 8, 10, 12, 15, 20, 25, 30, 40]
CLASSIFICATION_DEPTH_SUMMARY_WINDOWS = [
    {
        "method_name": "Classification-Depth Summary Early-Vote Best",
        "mapping_type": "classification_depth_summary_early",
        "subset_group": "summary_matrix",
        "min_depth": 1,
        "max_depth": 3,
        "label": "1 to 3 classifications per video",
    },
    {
        "method_name": "Classification-Depth Summary Mid-Vote Best",
        "mapping_type": "classification_depth_summary_mid",
        "subset_group": "summary_matrix",
        "min_depth": 5,
        "max_depth": 8,
        "label": "5 to 8 classifications per video",
    },
    {
        "method_name": "Classification-Depth Summary Deep-Vote Best",
        "mapping_type": "classification_depth_summary_deep",
        "subset_group": "summary_matrix",
        "min_depth": 10,
        "max_depth": None,
        "label": "10 or more classifications per video",
    },
]


def _empty_results() -> dict[str, pd.DataFrame]:
    return {
        "classification_depth_results": pd.DataFrame(),
        "classification_depth_predictions": pd.DataFrame(),
        "classification_depth_coverage": pd.DataFrame(),
    }


def _observed_depth_levels(votes_with_truth: pd.DataFrame) -> tuple[list[int], pd.Series]:
    truth_votes = votes_with_truth[votes_with_truth["true_label"].notna()].copy()
    if truth_votes.empty:
        return [], pd.Series(dtype="int64")

    truth_counts = (
        truth_votes.groupby("subject_id", dropna=True)["classification_id"]
        .size()
        .sort_values()
    )
    max_depth = int(truth_counts.max())
    depth_levels = [depth for depth in CLASSIFICATION_DEPTH_TARGETS if depth <= max_depth]
    if max_depth not in depth_levels:
        depth_levels.append(max_depth)
    return sorted(set(depth_levels)), truth_counts


def _annotate_summary(summary: dict[str, object], depth: int, eligible_subjects: int) -> dict[str, object]:
    summary["classification_depth"] = depth
    summary["eligible_subjects"] = eligible_subjects
    summary["raw_classification_cap_per_video"] = depth
    return summary


def _annotate_predictions(predictions: pd.DataFrame, depth: int, eligible_subjects: int) -> pd.DataFrame:
    frame = predictions.copy()
    frame["classification_depth"] = depth
    frame["eligible_subjects"] = eligible_subjects
    frame["raw_classification_cap_per_video"] = depth
    return frame


def _depth_note(base_note: str, depth: int) -> str:
    classification_label = "classification" if depth == 1 else "classifications"
    return (
        f"{base_note} Only videos with at least {depth} raw {classification_label} are included, "
        f"and each eligible video is truncated to its first {depth} {classification_label} "
        f"in created-at order before aggregation."
    )


def run_classification_depth_suite(votes_with_truth: pd.DataFrame) -> dict[str, pd.DataFrame]:
    depth_levels, truth_counts = _observed_depth_levels(votes_with_truth)
    if not depth_levels:
        return _empty_results()

    ordered_votes = votes_with_truth.sort_values(
        ["subject_id", "created_at", "classification_id"],
        na_position="last",
    ).copy()

    summaries: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    coverage_rows: list[dict[str, object]] = []

    for depth in depth_levels:
        eligible_subject_ids = truth_counts[truth_counts >= depth].index
        eligible_count = int(len(eligible_subject_ids))
        coverage_rows.append(
            {
                "classification_depth": depth,
                "eligible_subjects": eligible_count,
                "raw_classification_cap_per_video": depth,
                "count_logic": (
                    "Truth-matched videos with at least this many raw classifications, "
                    "evaluated after truncating each video to its first N classifications."
                ),
            }
        )
        if eligible_count == 0:
            continue

        eligible_votes = ordered_votes[ordered_votes["subject_id"].isin(eligible_subject_ids)].copy()
        capped_votes = eligible_votes.groupby("subject_id", dropna=True, sort=False).head(depth).copy()
        subset_group = f"first_{depth}_raw_classifications_per_video"

        for mapping_type in ("strict", "broad"):
            subject_votes = aggregate_subject_votes(capped_votes, mapping_name=mapping_type)

            majority_summary, majority_predictions = _evaluate_subject_table(
                subject_df=subject_votes,
                prediction=subject_votes["majority_vote_prediction"],
                method_name="Classification-Depth Majority Vote",
                mapping_type=mapping_type,
                threshold=np.nan,
                notes=_depth_note("Subject-level majority vote on the truncated per-video classification window.", depth),
                subset_group=subset_group,
                method_family="Classification-Depth Majority Vote",
                track_score=subject_votes["track_votes"],
                cascade_score=subject_votes["cascade_votes"],
            )
            summaries.append(_annotate_summary(majority_summary, depth, eligible_count))
            prediction_frames.append(_annotate_predictions(majority_predictions, depth, eligible_count))

            threshold_start = len(summaries)
            prediction_start = len(prediction_frames)
            _append_threshold_family(
                summaries=summaries,
                prediction_frames=prediction_frames,
                subject_votes=subject_votes,
                mapping_type=mapping_type,
                method_name="Classification-Depth Track Ratio",
                method_family="Classification-Depth Track Ratio",
                notes=_depth_note(
                    "Predict Track when the truncated per-video Track Ratio meets or exceeds the threshold.",
                    depth,
                ),
                subset_group=subset_group,
            )
            for index in range(threshold_start, len(summaries)):
                summaries[index] = _annotate_summary(summaries[index], depth, eligible_count)
            for index in range(prediction_start, len(prediction_frames)):
                prediction_frames[index] = _annotate_predictions(prediction_frames[index], depth, eligible_count)

            confidence_probability = _normalize_probability(
                subject_votes["confidence_weighted_track_score"],
                subject_votes["confidence_weighted_cascade_score"],
            )
            confidence_summary, confidence_predictions = _evaluate_subject_table(
                subject_df=subject_votes,
                prediction=subject_votes["confidence_weighted_prediction"],
                method_name="Classification-Depth Confidence-Weighted Vote",
                mapping_type=mapping_type,
                threshold=np.nan,
                notes=_depth_note(
                    "Each vote in the truncated per-video window is weighted by self-reported confidence before aggregation.",
                    depth,
                ),
                subset_group=subset_group,
                method_family="Classification-Depth Confidence-Weighted Vote",
                track_score=confidence_probability,
                cascade_score=1 - confidence_probability,
            )
            summaries.append(_annotate_summary(confidence_summary, depth, eligible_count))
            prediction_frames.append(_annotate_predictions(confidence_predictions, depth, eligible_count))

    classification_depth_results = pd.DataFrame(summaries)
    classification_depth_predictions = (
        pd.concat(prediction_frames, ignore_index=True, sort=False)
        if prediction_frames
        else pd.DataFrame()
    )
    classification_depth_coverage = pd.DataFrame(coverage_rows)
    return {
        "classification_depth_results": classification_depth_results,
        "classification_depth_predictions": classification_depth_predictions,
        "classification_depth_coverage": classification_depth_coverage,
    }


def build_classification_depth_summary_rows(classification_depth_results: pd.DataFrame) -> pd.DataFrame:
    if classification_depth_results.empty:
        return pd.DataFrame()

    subject_rows = classification_depth_results[
        (classification_depth_results["count_unit"] == "subject")
        & classification_depth_results["accuracy"].notna()
        & (classification_depth_results["subjects_counted"] > 0)
    ].copy()
    if subject_rows.empty:
        return pd.DataFrame()

    summary_rows: list[dict[str, object]] = []
    for window in CLASSIFICATION_DEPTH_SUMMARY_WINDOWS:
        subset = subject_rows[subject_rows["classification_depth"] >= window["min_depth"]].copy()
        if window["max_depth"] is not None:
            subset = subset[subset["classification_depth"] <= window["max_depth"]].copy()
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
        best_row["source_classification_depth"] = best_row["classification_depth"]
        best_row["method_name"] = window["method_name"]
        best_row["method_family"] = "Summary Matrix"
        best_row["mapping_type"] = window["mapping_type"]
        best_row["subset_group"] = window["subset_group"]
        best_row["notes"] = (
            f"Best classification-depth test within the {window['label']} window. "
            f"Source method: {best_row['source_method_name']} [{best_row['source_mapping_type']}] "
            f"at depth={best_row['source_classification_depth']}"
            + (
                "."
                if pd.isna(best_row["source_threshold"])
                else f", threshold={float(best_row['source_threshold']):.2f}."
            )
        )
        summary_rows.append(best_row)

    if not summary_rows:
        return pd.DataFrame()

    summary_df = pd.DataFrame(summary_rows)
    summary_df["summary_rank"] = np.arange(1, len(summary_df) + 1)
    return summary_df

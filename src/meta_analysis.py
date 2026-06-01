from __future__ import annotations

import numpy as np
import pandas as pd

from .matrix_selection import rank_subject_level_methods_for_consensus
from .metrics import compute_binary_metrics

META_CONSENSUS_THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]


def _threshold_label(value: float | int | None) -> str:
    if pd.isna(value):
        return "default"
    return f"{float(value):.2f}"


def _with_method_key(frame: pd.DataFrame) -> pd.DataFrame:
    keyed = frame.copy()
    keyed["method_key"] = keyed.apply(
        lambda row: (
            f"{row['method_name']}|"
            f"{row['mapping_type']}|"
            f"{row['subset_group']}|"
            f"{_threshold_label(row['threshold'])}"
        ),
        axis=1,
    )
    return keyed


def _infer_track_probability(predictions: pd.DataFrame) -> pd.Series:
    track_score = pd.to_numeric(predictions["track_score"], errors="coerce")
    cascade_score = pd.to_numeric(predictions["cascade_score"], errors="coerce")
    denominator = (track_score + cascade_score).replace({0: np.nan})
    probability = track_score / denominator
    fallback = np.where(
        predictions["prediction"] == "Track",
        1.0,
        np.where(predictions["prediction"] == "Cascade", 0.0, np.nan),
    )
    probability = probability.fillna(pd.Series(fallback, index=predictions.index))
    return probability.clip(lower=0.0, upper=1.0)


def _prediction_fingerprint(group: pd.DataFrame) -> str:
    ordered = group.sort_values("subject_id")
    return "||".join(
        f"{subject_id}:{prediction}"
        for subject_id, prediction in zip(
            ordered["subject_id"].astype(str),
            ordered["prediction"].fillna("SKIP"),
            strict=False,
        )
    )


def _meta_summary_row(
    *,
    true_label: pd.Series,
    prediction: pd.Series,
    sample_weight: pd.Series | None = None,
    method_name: str,
    notes: str,
    threshold: float | None = np.nan,
    count_unit: str = "subject",
    mapping_type: str = "meta",
    extra_fields: dict[str, object] | None = None,
) -> dict[str, object]:
    metrics = compute_binary_metrics(true_label, prediction, sample_weight=sample_weight)
    summary = {
        "method_name": method_name,
        "method_family": "Meta Analysis",
        "mapping_type": mapping_type,
        "threshold": threshold,
        "subset_group": "meta_analysis",
        "count_unit": count_unit,
        "matrix_count_basis": "video_votes" if count_unit in {"subject", "subject_prediction"} else "votes",
        "notes": notes,
        **metrics,
    }
    if extra_fields:
        summary.update(extra_fields)
    return summary


def _select_top_distinct_methods(
    method_comparison: pd.DataFrame,
    subject_level_predictions: pd.DataFrame,
    top_n: int,
) -> pd.DataFrame:
    candidate_methods = method_comparison[
        (method_comparison["count_unit"] == "subject")
        & method_comparison["accuracy"].notna()
        & (method_comparison["subjects_counted"] > 0)
        & (method_comparison["subset_group"] == "full_dataset")
        & (method_comparison["mapping_type"] == "broad")
        & (method_comparison["subjects_skipped"] == 0)
    ].copy()
    candidate_methods = candidate_methods[
        ~candidate_methods["method_name"].str.startswith("User Reliability Weighting (Global", na=False)
    ].copy()
    candidate_methods = _with_method_key(candidate_methods)

    candidate_methods["total_subjects"] = candidate_methods["subjects_counted"] + candidate_methods["subjects_skipped"]
    candidate_methods["coverage"] = candidate_methods["subjects_counted"] / candidate_methods["total_subjects"].replace(
        {0: np.nan}
    )
    candidate_methods["quality_score"] = candidate_methods[
        ["accuracy", "balanced_accuracy", "f1"]
    ].mean(axis=1, skipna=True)
    candidate_methods["efficiency_score"] = candidate_methods["coverage"] * candidate_methods["quality_score"]

    subject_methods = _with_method_key(
        subject_level_predictions[
            (subject_level_predictions["count_unit"] == "subject")
            & subject_level_predictions["true_label"].notna()
        ].copy()
    )
    fingerprints = (
        subject_methods.groupby("method_key", group_keys=False)
        .apply(_prediction_fingerprint)
        .rename("prediction_fingerprint")
        .reset_index()
    )
    candidate_methods = candidate_methods.merge(fingerprints, on="method_key", how="left")
    candidate_methods = candidate_methods.sort_values(
        by=[
            "efficiency_score",
            "balanced_accuracy",
            "accuracy",
            "f1",
            "subjects_counted",
        ],
        ascending=[False, False, False, False, False],
        na_position="last",
    )
    candidate_methods = candidate_methods.drop_duplicates(subset="prediction_fingerprint", keep="first")
    selected = candidate_methods.head(top_n).copy()
    selected["selection_rank"] = np.arange(1, len(selected) + 1)

    raw_weight = selected["efficiency_score"].fillna(0.0).clip(lower=0.0)
    if raw_weight.sum() > 0:
        selected["normalized_weight"] = raw_weight / raw_weight.sum()
    elif len(selected) > 0:
        selected["normalized_weight"] = 1.0 / len(selected)
    else:
        selected["normalized_weight"] = pd.Series(dtype=float)
    return selected


def _build_pooled_all_tests_summary(subject_level_predictions: pd.DataFrame) -> dict[str, object]:
    subject_predictions = subject_level_predictions[
        (subject_level_predictions["count_unit"] == "subject")
        & subject_level_predictions["true_label"].notna()
        & subject_level_predictions["counted"]
    ].copy()
    return _meta_summary_row(
        true_label=subject_predictions["true_label"],
        prediction=subject_predictions["prediction"],
        sample_weight=subject_predictions.get("contributing_votes"),
        method_name="All Subject-Level Tests Pooled",
        notes=(
            "Pools every counted subject-level prediction from every method into one combined confusion matrix. "
            "The vote-level baseline is excluded because it uses a different count unit."
        ),
        count_unit="subject_prediction",
        mapping_type="all",
        extra_fields={
            "selection_size": _with_method_key(subject_predictions)["method_key"].nunique(),
            "coverage": np.nan,
            "quality_score": np.nan,
            "efficiency_score": np.nan,
        },
    )


def _build_curated_pooled_summary(
    subject_level_predictions: pd.DataFrame,
    selected_methods: pd.DataFrame,
) -> dict[str, object]:
    subject_predictions = _with_method_key(
        subject_level_predictions[
            (subject_level_predictions["count_unit"] == "subject")
            & subject_level_predictions["true_label"].notna()
            & subject_level_predictions["counted"]
        ].copy()
    )
    curated_predictions = subject_predictions[subject_predictions["method_key"].isin(selected_methods["method_key"])].copy()
    return _meta_summary_row(
        true_label=curated_predictions["true_label"],
        prediction=curated_predictions["prediction"],
        sample_weight=curated_predictions.get("contributing_votes"),
        method_name=f"Curated Top-{len(selected_methods)} Methods Pooled",
        notes=(
            "Pools only the curated full-coverage broad methods that feed the weighted consensus, "
            "instead of pooling every subject-level test equally."
        ),
        count_unit="subject_prediction",
        mapping_type="curated_top_methods",
        extra_fields={
            "selection_size": len(selected_methods),
            "coverage": np.nan,
            "quality_score": np.nan,
            "efficiency_score": np.nan,
        },
    )


def _build_weighted_consensus(
    subject_level_predictions: pd.DataFrame,
    selected_methods: pd.DataFrame,
    *,
    method_name: str | None = None,
    notes: str | None = None,
    mapping_type: str = "weighted_broad_full_coverage_consensus",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    subject_predictions = _with_method_key(
        subject_level_predictions[
            (subject_level_predictions["count_unit"] == "subject")
            & subject_level_predictions["true_label"].notna()
        ].copy()
    )
    selected_predictions = subject_predictions.merge(
        selected_methods[
            [
                "method_key",
                "selection_rank",
                "normalized_weight",
                "efficiency_score",
                "quality_score",
                "coverage",
            ]
        ],
        on="method_key",
        how="inner",
    )
    selected_predictions = selected_predictions[selected_predictions["counted"]].copy()
    selected_predictions["track_probability"] = _infer_track_probability(selected_predictions)
    selected_predictions["weighted_track_component"] = (
        selected_predictions["normalized_weight"] * selected_predictions["track_probability"]
    )
    selected_predictions["weighted_cascade_component"] = (
        selected_predictions["normalized_weight"] * (1 - selected_predictions["track_probability"])
    )

    consensus = (
        selected_predictions.groupby("subject_id", as_index=False)
        .agg(
            true_label=("true_label", "first"),
            total_method_weight=("normalized_weight", "sum"),
            selected_methods_count=("method_key", "nunique"),
            weighted_track_sum=("weighted_track_component", "sum"),
            weighted_cascade_sum=("weighted_cascade_component", "sum"),
            contributing_votes=("contributing_votes", "first"),
        )
        .copy()
    )
    consensus["track_score"] = consensus["weighted_track_sum"] / consensus["total_method_weight"].replace({0: np.nan})
    consensus["cascade_score"] = consensus["weighted_cascade_sum"] / consensus["total_method_weight"].replace(
        {0: np.nan}
    )

    summaries: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    method_name = method_name or f"Weighted Broad Full-Coverage Top-{len(selected_methods)} Consensus"
    notes = notes or (
        "Uses only broad-mapping, full-dataset, no-skip subject-level methods so every truth-matched subject is "
        "classified and vote-dropping method families are excluded. Distinct methods are weighted by "
        "coverage * mean(accuracy, balanced_accuracy, f1). Global same-dataset reliability methods are excluded."
    )

    for threshold in META_CONSENSUS_THRESHOLDS:
        prediction = pd.Series(
            np.where(
                consensus["track_score"].notna(),
                np.where(consensus["track_score"] >= threshold, "Track", "Cascade"),
                pd.NA,
            ),
            index=consensus.index,
        )
        summary = _meta_summary_row(
            true_label=consensus["true_label"],
            prediction=prediction,
            sample_weight=consensus.get("contributing_votes"),
            method_name=method_name,
            notes=notes,
            threshold=threshold,
            count_unit="subject",
            mapping_type=mapping_type,
        )
        summary["selection_size"] = len(selected_methods)
        summary["coverage"] = summary["subjects_counted"] / (
            summary["subjects_counted"] + summary["subjects_skipped"]
        )
        summary["quality_score"] = np.nanmean(
            [summary["accuracy"], summary["balanced_accuracy"], summary["f1"]]
        )
        summary["efficiency_score"] = summary["coverage"] * summary["quality_score"]
        summaries.append(summary)

        prediction_frame = consensus.loc[
            :,
            [
                "subject_id",
                "true_label",
                "track_score",
                "cascade_score",
                "total_method_weight",
                "selected_methods_count",
                "contributing_votes",
            ],
        ].copy()
        prediction_frame["prediction"] = prediction.values
        prediction_frame["method_name"] = method_name
        prediction_frame["method_family"] = "Meta Analysis"
        prediction_frame["mapping_type"] = mapping_type
        prediction_frame["threshold"] = threshold
        prediction_frame["notes"] = notes
        prediction_frame["subset_group"] = "meta_analysis"
        prediction_frame["count_unit"] = "subject"
        prediction_frame["counted"] = prediction_frame["prediction"].notna()
        prediction_frames.append(prediction_frame)

    threshold_results = pd.DataFrame(summaries)
    threshold_results = threshold_results.sort_values(
        by=["efficiency_score", "balanced_accuracy", "accuracy", "f1"],
        ascending=[False, False, False, False],
        na_position="last",
    ).reset_index(drop=True)
    best_threshold = threshold_results.iloc[0]["threshold"]
    best_predictions = pd.concat(prediction_frames, ignore_index=True, sort=False)
    best_predictions = best_predictions[best_predictions["threshold"] == best_threshold].reset_index(drop=True)

    return threshold_results, best_predictions


def _select_best_single_method(
    method_comparison: pd.DataFrame,
    *,
    exploratory: bool,
) -> pd.DataFrame:
    candidates = method_comparison[
        (method_comparison["count_unit"] == "subject")
        & (method_comparison["subset_group"] == "full_dataset")
        & (method_comparison["mapping_type"] == "broad")
        & (method_comparison["subjects_skipped"] == 0)
        & method_comparison["accuracy"].notna()
    ].copy()

    if exploratory:
        candidates = candidates[candidates["method_name"].str.contains("Rescue", na=False)].copy()
    else:
        candidates = candidates[
            ~candidates["method_name"].str.contains("Rescue", na=False)
            & ~candidates["method_name"].str.startswith("User Reliability Weighting (Global", na=False)
        ].copy()

    candidates = candidates.sort_values(
        by=["balanced_accuracy", "accuracy", "f1", "subjects_counted"],
        ascending=[False, False, False, False],
        na_position="last",
    )
    return candidates.head(1).copy()


def _build_summary_matrix_rows(
    method_comparison: pd.DataFrame,
    pooled_summary: dict[str, object],
    curated_pooled_summary: dict[str, object],
    weighted_consensus_summary: pd.DataFrame,
    selected_methods: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = [pooled_summary, curated_pooled_summary]

    if not weighted_consensus_summary.empty:
        weighted_row = weighted_consensus_summary.iloc[0].to_dict()
        rows.append(weighted_row)

    best_robust = _select_best_single_method(method_comparison, exploratory=False)
    if not best_robust.empty:
        robust_row = best_robust.iloc[0].to_dict()
        robust_row["notes"] = (
            "Best robust single-method full-dataset broad classifier. "
            f"Source method: {robust_row['method_name']}."
        )
        robust_row["method_name"] = "Best Robust Single Method"
        robust_row["method_family"] = "Summary Matrix"
        robust_row["mapping_type"] = "summary_best_robust"
        robust_row["subset_group"] = "summary_matrix"
        rows.append(robust_row)

    best_exploratory = _select_best_single_method(method_comparison, exploratory=True)
    if not best_exploratory.empty:
        exploratory_row = best_exploratory.iloc[0].to_dict()
        exploratory_row["notes"] = (
            "Best exploratory cascade-sensitive full-dataset broad classifier. "
            f"Source method: {exploratory_row['method_name']}."
        )
        exploratory_row["method_name"] = "Best Exploratory Cascade-Sensitive Method"
        exploratory_row["method_family"] = "Summary Matrix"
        exploratory_row["mapping_type"] = "summary_best_exploratory"
        exploratory_row["subset_group"] = "summary_matrix"
        rows.append(exploratory_row)

    summary_rows = pd.DataFrame(rows)
    summary_rows["selection_size"] = summary_rows.get("selection_size", np.nan)
    summary_rows["summary_rank"] = np.arange(1, len(summary_rows) + 1)
    summary_rows["selected_method_pool_size"] = len(selected_methods)
    return summary_rows


def _build_rank_range_consensus(
    method_comparison: pd.DataFrame,
    subject_level_predictions: pd.DataFrame,
    *,
    rank_start: int,
    rank_end: int,
) -> dict[str, pd.DataFrame] | None:
    ranked_methods = _with_method_key(rank_subject_level_methods_for_consensus(method_comparison))
    if ranked_methods.empty:
        return None

    selected_methods = ranked_methods[
        ranked_methods["consensus_rank"].between(rank_start, rank_end, inclusive="both")
    ].copy()
    if selected_methods.empty:
        return None

    raw_weight = pd.to_numeric(selected_methods["coverage_first_mix_score"], errors="coerce").fillna(0.0).clip(lower=0.0)
    if raw_weight.sum() > 0:
        selected_methods["normalized_weight"] = raw_weight / raw_weight.sum()
    else:
        selected_methods["normalized_weight"] = 1.0 / len(selected_methods)
    selected_methods["selection_rank"] = selected_methods["consensus_rank"]
    selected_methods["efficiency_score"] = selected_methods["coverage_first_mix_score"]
    selected_methods["quality_score"] = selected_methods["accuracy_priority_score"]
    selected_methods["coverage"] = selected_methods["count_share"]

    threshold_results, best_predictions = _build_weighted_consensus(
        subject_level_predictions=subject_level_predictions,
        selected_methods=selected_methods,
        method_name=f"Coverage-First Top-{rank_start}-to-{rank_end} Consensus",
        notes=(
            f"Combines subject-level methods ranked {rank_start} through {rank_end} by a coverage-first mix score. "
            "That score prioritizes counted video-vote weight first, then accuracy, while still penalizing weak "
            "high-coverage methods. The final per-video answer is a weighted consensus of those methods and is "
            "compared against the track-vs-cascade truth labels already merged into the analysis."
        ),
        mapping_type=f"coverage_first_top_{rank_start}_to_{rank_end}_consensus",
    )
    best_summary = threshold_results.iloc[[0]].copy()
    return {
        "ranked_methods": ranked_methods,
        "selected_methods": selected_methods.reset_index(drop=True),
        "threshold_results": threshold_results,
        "best_summary": best_summary,
        "best_predictions": best_predictions,
    }


def run_meta_analysis(
    method_comparison: pd.DataFrame,
    subject_level_predictions: pd.DataFrame,
    top_n: int = 20,
) -> dict[str, pd.DataFrame]:
    pooled_summary = _build_pooled_all_tests_summary(subject_level_predictions)
    selected_methods = _select_top_distinct_methods(method_comparison, subject_level_predictions, top_n=top_n)
    threshold_results, best_predictions = _build_weighted_consensus(subject_level_predictions, selected_methods)
    curated_pooled_summary = _build_curated_pooled_summary(subject_level_predictions, selected_methods)

    best_summary = threshold_results.iloc[[0]].copy()
    meta_method_comparison = pd.concat([pd.DataFrame([pooled_summary]), best_summary], ignore_index=True, sort=False)
    summary_matrix_rows = _build_summary_matrix_rows(
        method_comparison=method_comparison,
        pooled_summary=pooled_summary,
        curated_pooled_summary=curated_pooled_summary,
        weighted_consensus_summary=best_summary,
        selected_methods=selected_methods,
    )

    rank_range_consensus = _build_rank_range_consensus(
        method_comparison=method_comparison,
        subject_level_predictions=subject_level_predictions,
        rank_start=10,
        rank_end=50,
    )
    if rank_range_consensus is not None:
        meta_method_comparison = pd.concat(
            [meta_method_comparison, rank_range_consensus["best_summary"]],
            ignore_index=True,
            sort=False,
        )
        best_rank_range_row = rank_range_consensus["best_summary"].iloc[0].to_dict()
        best_rank_range_row["source_method_name"] = best_rank_range_row["method_name"]
        best_rank_range_row["source_mapping_type"] = best_rank_range_row["mapping_type"]
        best_rank_range_row["source_threshold"] = best_rank_range_row.get("threshold", np.nan)
        best_rank_range_row["method_name"] = "Coverage-First Top-10-to-50 Consensus"
        best_rank_range_row["method_family"] = "Summary Matrix"
        best_rank_range_row["mapping_type"] = "summary_coverage_first_top_10_to_50_consensus"
        best_rank_range_row["subset_group"] = "summary_matrix"
        best_rank_range_row["notes"] = (
            "Best threshold from the coverage-first consensus built from methods ranked 10 through 50. "
            f"Source method: {best_rank_range_row['source_method_name']}."
        )
        summary_matrix_rows = pd.concat([summary_matrix_rows, pd.DataFrame([best_rank_range_row])], ignore_index=True, sort=False)

    results = {
        "meta_method_comparison": meta_method_comparison,
        "meta_subject_level_predictions": best_predictions,
        "meta_selected_method_weights": selected_methods.reset_index(drop=True),
        "meta_consensus_threshold_results": threshold_results,
        "summary_matrix_rows": summary_matrix_rows,
    }
    if rank_range_consensus is not None:
        results.update(
            {
                "coverage_first_ranked_methods": rank_range_consensus["ranked_methods"],
                "coverage_first_top_10_to_50_selected_methods": rank_range_consensus["selected_methods"],
                "coverage_first_top_10_to_50_threshold_results": rank_range_consensus["threshold_results"],
                "coverage_first_top_10_to_50_method_comparison": rank_range_consensus["best_summary"],
                "coverage_first_top_10_to_50_predictions": rank_range_consensus["best_predictions"],
            }
        )
    return results

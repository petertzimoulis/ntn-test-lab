from __future__ import annotations

import numpy as np
import pandas as pd

from .aggregate_votes import (
    MULTICLASS_LABEL_ORDER,
    add_binary_vote_columns,
    aggregate_subject_votes,
    aggregate_subject_votes_multiclass,
    available_confidence_filters,
)
from .metrics import compute_binary_metrics, compute_multiclass_metrics

TRACK_RATIO_THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
CONFIDENT_DUCK_THRESHOLDS = [0.10, 0.20, 0.30, 0.40, 0.50]
ENSEMBLE_THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
BAYESIAN_PRIOR_STRENGTHS = [1.0, 3.0, 5.0]
SUMMARY_MIN_VOTE_THRESHOLDS = [3, 5, 8, 12, 20]
SUMMARY_MARGIN_GATE_THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]
PERSONAL_DURATION_ZSCORE_THRESHOLDS = [1.5, 2.0, 2.5, 3.0]
CHRISTY_TRACK_SCORE_THRESHOLDS = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
REDUCER_ACCURACY_CUTOFF = 0.20
REDUCER_MIN_DURATION_SECONDS = 6.0
REDUCER_LONG_DURATION_SECONDS = 10.0
REDUCER_LONG_DURATION_FACTOR = 1.2
REDUCER_SHORT_DURATION_FACTOR = 0.5
CASCADE_RESCUE_RULES = [
    {"entropy_min": 1.50, "max_share_max": 0.45, "mean_conf_max": 0.45, "min_votes": 6},
    {"entropy_min": 1.70, "max_share_max": 0.50, "mean_conf_max": 0.45, "min_votes": 6},
]
EM_MAX_ITERATIONS = 100
EM_CONVERGENCE_TOLERANCE = 1e-6
PROBABILITY_EPSILON = 1e-6
RAYKAR_BETA_PRIOR = 1.0


def _subject_prediction_frame(
    subject_df: pd.DataFrame,
    prediction: pd.Series,
    method_name: str,
    mapping_type: str,
    threshold: float | None,
    notes: str,
    subset_group: str,
    method_family: str,
    track_score: pd.Series | None = None,
    cascade_score: pd.Series | None = None,
    count_unit: str = "subject",
    contributing_votes: pd.Series | None = None,
) -> pd.DataFrame:
    default_contributing_votes = (
        contributing_votes
        if contributing_votes is not None
        else subject_df.get("total_votes", pd.Series(1.0, index=subject_df.index))
    )
    frame = pd.DataFrame(
        {
            "subject_id": subject_df["subject_id"],
            "true_label": subject_df["true_label"],
            "prediction": prediction,
            "track_score": track_score if track_score is not None else pd.Series(np.nan, index=subject_df.index),
            "cascade_score": cascade_score if cascade_score is not None else pd.Series(np.nan, index=subject_df.index),
            "contributing_votes": pd.to_numeric(default_contributing_votes, errors="coerce").fillna(0.0),
        }
    )
    frame["method_name"] = method_name
    frame["method_family"] = method_family
    frame["mapping_type"] = mapping_type
    frame["threshold"] = threshold
    frame["notes"] = notes
    frame["subset_group"] = subset_group
    frame["count_unit"] = count_unit
    frame["counted"] = frame["prediction"].notna()
    return frame


def _method_summary(
    predictions_df: pd.DataFrame,
    method_name: str,
    mapping_type: str,
    threshold: float | None,
    notes: str,
    subset_group: str,
    method_family: str,
    count_unit: str = "subject",
) -> dict[str, object]:
    metrics = compute_binary_metrics(
        predictions_df["true_label"],
        predictions_df["prediction"],
        sample_weight=predictions_df.get("contributing_votes"),
    )
    return {
        "method_name": method_name,
        "method_family": method_family,
        "mapping_type": mapping_type,
        "threshold": threshold,
        "subset_group": subset_group,
        "count_unit": count_unit,
        "matrix_count_basis": "video_votes" if count_unit == "subject" else "votes",
        "notes": notes,
        **metrics,
    }


def _normalize_probability(track_score: pd.Series, cascade_score: pd.Series) -> pd.Series:
    denominator = track_score + cascade_score
    return track_score / denominator.replace({0: np.nan})


def _attach_behavior_flags(votes_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    working = votes_df.copy()
    duration = pd.to_numeric(working.get("classification_duration_seconds"), errors="coerce").where(lambda value: value >= 0)
    working["classification_duration_seconds"] = duration

    user_stats = working.groupby("user_identifier").agg(
        user_vote_count=("classification_id", "size"),
        mean_duration_seconds=("classification_duration_seconds", "mean"),
        std_duration_seconds=("classification_duration_seconds", "std"),
        median_duration_seconds=("classification_duration_seconds", "median"),
    )
    dominant_answer = (
        working.groupby("user_identifier")["normalized_answer"]
        .value_counts(normalize=True)
        .groupby(level=0)
        .max()
        .rename("dominant_answer_fraction")
    )
    user_stats = user_stats.join(dominant_answer, how="left").reset_index()
    working = working.merge(user_stats, on="user_identifier", how="left")

    std = working["std_duration_seconds"].replace({0: np.nan})
    working["duration_zscore"] = (working["classification_duration_seconds"] - working["mean_duration_seconds"]) / std
    working["is_too_fast_absolute"] = working["classification_duration_seconds"].lt(15)
    working["is_too_slow_absolute"] = working["classification_duration_seconds"].gt(3600)
    working["is_too_fast_relative"] = working["user_vote_count"].ge(5) & working["duration_zscore"].lt(-2.5)
    working["is_too_slow_relative"] = working["user_vote_count"].ge(5) & working["duration_zscore"].gt(2.5)
    working["is_likely_spam_user"] = (
        working["user_vote_count"].ge(8)
        & working["median_duration_seconds"].le(20)
        & working["dominant_answer_fraction"].ge(0.85)
    )
    working["passes_behavior_filter"] = ~(
        working["is_too_fast_absolute"].fillna(False)
        | working["is_too_slow_absolute"].fillna(False)
        | working["is_too_fast_relative"].fillna(False)
        | working["is_too_slow_relative"].fillna(False)
        | working["is_likely_spam_user"].fillna(False)
    )

    return working, user_stats


def _attach_user_experience_features(votes_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    working = votes_df.copy()
    working = working.sort_values(["user_identifier", "created_at", "classification_id"], na_position="last").copy()
    working["user_vote_order"] = working.groupby("user_identifier").cumcount() + 1

    user_stats = working.groupby("user_identifier").agg(
        user_total_votes=("classification_id", "size"),
    )
    max_votes = user_stats["user_total_votes"].max() if not user_stats.empty else 1
    if pd.isna(max_votes) or max_votes <= 0:
        max_votes = 1

    user_stats["experience_weight"] = 0.5 + 0.5 * (
        np.log1p(user_stats["user_total_votes"]) / np.log1p(max_votes)
    )
    working = working.merge(user_stats.reset_index(), on="user_identifier", how="left")

    denominator = (working["user_total_votes"] - 1).replace({0: np.nan})
    user_progress = (working["user_vote_order"] - 1) / denominator
    working["user_progress"] = user_progress.fillna(0.5).clip(lower=0.0, upper=1.0)
    working["learning_weight"] = 0.75 + 0.50 * working["user_progress"]
    return working, user_stats.reset_index()


def _attach_soft_behavior_weights(votes_df: pd.DataFrame) -> pd.DataFrame:
    working = votes_df.copy()
    duration_penalty = np.exp(-working["duration_zscore"].abs().fillna(0) / 3.0).clip(lower=0.40, upper=1.0)
    absolute_penalty = np.where(
        working["is_too_fast_absolute"].fillna(False) | working["is_too_slow_absolute"].fillna(False),
        0.50,
        1.0,
    )
    spam_penalty = np.where(working["is_likely_spam_user"].fillna(False), 0.35, 1.0)
    working["soft_behavior_weight"] = (duration_penalty * absolute_penalty * spam_penalty).clip(lower=0.10, upper=1.0)
    return working


def _global_user_reliability(votes_df: pd.DataFrame) -> pd.DataFrame:
    counted = votes_df[votes_df["counted_vote"] & votes_df["true_label"].notna()].copy()
    if counted.empty:
        return pd.DataFrame(
            columns=[
                "user_identifier",
                "correct_votes",
                "total_votes",
                "accuracy",
                "smoothed_accuracy",
                "centered_accuracy",
                "logit_smoothed_accuracy",
            ]
        )

    counted["correct"] = (counted["binary_vote"] == counted["true_label"]).astype(int)
    grouped = counted.groupby("user_identifier").agg(
        correct_votes=("correct", "sum"),
        total_votes=("correct", "size"),
    )
    grouped["accuracy"] = grouped["correct_votes"] / grouped["total_votes"]
    grouped["smoothed_accuracy"] = (grouped["correct_votes"] + 1) / (grouped["total_votes"] + 2)
    grouped["centered_accuracy"] = (grouped["smoothed_accuracy"] - 0.5).clip(lower=0)
    grouped["logit_smoothed_accuracy"] = np.log(grouped["smoothed_accuracy"] / (1 - grouped["smoothed_accuracy"]))
    return grouped.reset_index()


def _attach_global_reliability_weights(votes_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    reliability = _global_user_reliability(votes_df)
    return votes_df.merge(reliability, on="user_identifier", how="left"), reliability


def _reducer_style_user_reliability(votes_df: pd.DataFrame) -> pd.DataFrame:
    counted = votes_df[votes_df["counted_vote"] & votes_df["true_label"].notna()].copy()
    if counted.empty:
        return pd.DataFrame(
            columns=[
                "user_identifier",
                "reducer_correct_votes",
                "reducer_total_votes",
                "reducer_accuracy",
                "reducer_accuracy_squared_weight",
                "reducer_passes_accuracy_cut",
            ]
        )

    counted["correct"] = (counted["binary_vote"] == counted["true_label"]).astype(int)
    grouped = counted.groupby("user_identifier").agg(
        reducer_correct_votes=("correct", "sum"),
        reducer_total_votes=("correct", "size"),
    )
    grouped["reducer_accuracy"] = grouped["reducer_correct_votes"] / grouped["reducer_total_votes"]
    grouped["reducer_accuracy_squared_weight"] = grouped["reducer_accuracy"] ** 2
    grouped["reducer_passes_accuracy_cut"] = grouped["reducer_accuracy"].ge(REDUCER_ACCURACY_CUTOFF)
    return grouped.reset_index()


def _attach_reducer_style_weights(votes_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    reliability = _reducer_style_user_reliability(votes_df)
    working = votes_df.merge(reliability, on="user_identifier", how="left")
    duration = pd.to_numeric(working.get("classification_duration_seconds"), errors="coerce")
    working["reducer_time_factor"] = np.where(
        duration > REDUCER_LONG_DURATION_SECONDS,
        REDUCER_LONG_DURATION_FACTOR,
        np.where(duration < REDUCER_MIN_DURATION_SECONDS, REDUCER_SHORT_DURATION_FACTOR, 1.0),
    )
    working["reducer_keep_vote"] = working["reducer_passes_accuracy_cut"].fillna(False) & (
        duration.isna() | duration.gt(REDUCER_MIN_DURATION_SECONDS)
    )
    working["reducer_weight"] = np.where(
        working["reducer_keep_vote"],
        working["reducer_accuracy_squared_weight"].fillna(0.0) * working["reducer_time_factor"].fillna(1.0),
        0.0,
    )
    return working, reliability


def _attach_leave_one_subject_out_weights(votes_df: pd.DataFrame) -> pd.DataFrame:
    counted = votes_df[votes_df["counted_vote"] & votes_df["true_label"].notna()].copy()
    counted["correct"] = (counted["binary_vote"] == counted["true_label"]).astype(int)

    if counted.empty:
        result = votes_df.copy()
        for column in [
            "loo_accuracy",
            "loo_smoothed_accuracy",
            "loo_centered_accuracy",
            "loo_logit_smoothed_accuracy",
        ]:
            result[column] = np.nan
        return result

    user_totals = counted.groupby("user_identifier").agg(
        global_correct_votes=("correct", "sum"),
        global_total_votes=("correct", "size"),
    )
    user_subject_totals = counted.groupby(["user_identifier", "subject_id"]).agg(
        subject_correct_votes=("correct", "sum"),
        subject_total_votes=("correct", "size"),
    )

    enriched = counted.merge(user_totals, on="user_identifier", how="left")
    enriched = enriched.merge(user_subject_totals, on=["user_identifier", "subject_id"], how="left")
    enriched["loo_correct_votes"] = enriched["global_correct_votes"] - enriched["subject_correct_votes"]
    enriched["loo_total_votes"] = enriched["global_total_votes"] - enriched["subject_total_votes"]
    enriched["loo_accuracy"] = np.where(
        enriched["loo_total_votes"] > 0,
        enriched["loo_correct_votes"] / enriched["loo_total_votes"],
        0.5,
    )
    enriched["loo_smoothed_accuracy"] = (enriched["loo_correct_votes"] + 1) / (enriched["loo_total_votes"] + 2)
    enriched["loo_centered_accuracy"] = (enriched["loo_smoothed_accuracy"] - 0.5).clip(lower=0)
    enriched["loo_logit_smoothed_accuracy"] = np.log(
        enriched["loo_smoothed_accuracy"] / (1 - enriched["loo_smoothed_accuracy"])
    )

    keep_columns = [
        "classification_id",
        "loo_accuracy",
        "loo_smoothed_accuracy",
        "loo_centered_accuracy",
        "loo_logit_smoothed_accuracy",
    ]
    return votes_df.merge(enriched[keep_columns], on="classification_id", how="left")


def _attach_leave_one_subject_out_confidence_weights(votes_df: pd.DataFrame) -> pd.DataFrame:
    counted = votes_df[votes_df["counted_vote"] & votes_df["true_label"].notna()].copy()
    counted["correct"] = (counted["binary_vote"] == counted["true_label"]).astype(int)

    if counted.empty:
        result = votes_df.copy()
        result["loo_confidence_accuracy"] = np.nan
        result["loo_confidence_smoothed_accuracy"] = np.nan
        return result

    confidence_totals = counted.groupby("confidence").agg(
        global_correct_votes=("correct", "sum"),
        global_total_votes=("correct", "size"),
    )
    confidence_subject_totals = counted.groupby(["confidence", "subject_id"]).agg(
        subject_correct_votes=("correct", "sum"),
        subject_total_votes=("correct", "size"),
    )

    enriched = counted.merge(confidence_totals, on="confidence", how="left")
    enriched = enriched.merge(confidence_subject_totals, on=["confidence", "subject_id"], how="left")
    enriched["loo_confidence_correct_votes"] = enriched["global_correct_votes"] - enriched["subject_correct_votes"]
    enriched["loo_confidence_total_votes"] = enriched["global_total_votes"] - enriched["subject_total_votes"]
    enriched["loo_confidence_accuracy"] = np.where(
        enriched["loo_confidence_total_votes"] > 0,
        enriched["loo_confidence_correct_votes"] / enriched["loo_confidence_total_votes"],
        0.5,
    )
    enriched["loo_confidence_smoothed_accuracy"] = (
        (enriched["loo_confidence_correct_votes"] + 1) / (enriched["loo_confidence_total_votes"] + 2)
    )

    keep_columns = [
        "classification_id",
        "loo_confidence_accuracy",
        "loo_confidence_smoothed_accuracy",
    ]
    return votes_df.merge(enriched[keep_columns], on="classification_id", how="left")


def _global_track_prior(votes_df: pd.DataFrame) -> float:
    counted = votes_df[votes_df["counted_vote"]].copy()
    if counted.empty:
        return 0.5
    return float((counted["binary_vote"] == "Track").mean())


def _filter_personal_duration_deviation(votes_df: pd.DataFrame, max_abs_zscore: float) -> pd.DataFrame:
    keep_mask = votes_df["duration_zscore"].isna() | votes_df["duration_zscore"].abs().le(max_abs_zscore)
    return votes_df[keep_mask].copy()


def _weighted_otsu_threshold(values: pd.Series, weights: pd.Series) -> float:
    valid = pd.DataFrame({"value": values, "weight": weights}).dropna()
    valid = valid[valid["weight"] > 0].sort_values("value").reset_index(drop=True)
    if valid.empty:
        return np.nan

    grouped = valid.groupby("value", as_index=False)["weight"].sum().sort_values("value").reset_index(drop=True)
    if len(grouped) == 1:
        return float(grouped.loc[0, "value"])

    value_array = grouped["value"].to_numpy(dtype=float)
    weight_array = grouped["weight"].to_numpy(dtype=float)
    cumulative_weight = np.cumsum(weight_array)
    cumulative_weighted_value = np.cumsum(weight_array * value_array)
    total_weight = cumulative_weight[-1]
    total_weighted_value = cumulative_weighted_value[-1]

    best_score = -np.inf
    best_threshold = float(value_array[0])
    for index in range(len(grouped) - 1):
        weight_left = cumulative_weight[index]
        weight_right = total_weight - weight_left
        if weight_left <= 0 or weight_right <= 0:
            continue

        mean_left = cumulative_weighted_value[index] / weight_left
        mean_right = (total_weighted_value - cumulative_weighted_value[index]) / weight_right
        score = weight_left * weight_right * (mean_left - mean_right) ** 2
        if score > best_score:
            best_score = score
            best_threshold = float((value_array[index] + value_array[index + 1]) / 2)

    return best_threshold


def _derive_christy_accuracy_floor(reliability_table: pd.DataFrame, n_answer_classes: int) -> float:
    if reliability_table.empty:
        return np.nan

    smoothed_accuracy = pd.to_numeric(reliability_table["smoothed_accuracy"], errors="coerce")
    vote_weights = pd.to_numeric(reliability_table["total_votes"], errors="coerce").fillna(0.0)
    derived_threshold = _weighted_otsu_threshold(smoothed_accuracy, vote_weights)
    chance_floor = 1.0 / max(int(n_answer_classes), 1)
    if pd.isna(derived_threshold):
        return float(chance_floor)
    return float(max(chance_floor, derived_threshold))


def _derive_population_duration_band(reliability_table: pd.DataFrame) -> tuple[float, float]:
    if reliability_table.empty:
        return np.nan, np.nan

    duration_reference = pd.to_numeric(reliability_table["median_duration_seconds"], errors="coerce")
    positive_durations = duration_reference[duration_reference > 0].dropna()
    if positive_durations.empty:
        return np.nan, np.nan

    log_durations = np.log(positive_durations)
    q1 = float(log_durations.quantile(0.25))
    q3 = float(log_durations.quantile(0.75))
    iqr = q3 - q1

    if iqr == 0:
        median_log = float(log_durations.median())
        return float(np.exp(median_log)), float(np.exp(median_log))

    lower_bound = float(np.exp(q1 - (1.5 * iqr)))
    upper_bound = float(np.exp(q3 + (1.5 * iqr)))
    return lower_bound, upper_bound


def _attach_christy_genuine_user_flags(reliability_table: pd.DataFrame, n_answer_classes: int) -> pd.DataFrame:
    if reliability_table.empty:
        result = reliability_table.copy()
        result["derived_accuracy_floor"] = np.nan
        result["population_duration_band_lower_seconds"] = np.nan
        result["population_duration_band_upper_seconds"] = np.nan
        result["accuracy_floor_method"] = pd.NA
        result["population_duration_band_method"] = pd.NA
        result["meets_accuracy_floor"] = False
        result["within_population_duration_band"] = False
        result["is_genuine_user"] = False
        return result

    result = reliability_table.copy()
    duration_reference = pd.to_numeric(result["median_duration_seconds"], errors="coerce")
    derived_accuracy_floor = _derive_christy_accuracy_floor(result, n_answer_classes=n_answer_classes)
    lower_bound, upper_bound = _derive_population_duration_band(result)
    if pd.isna(lower_bound) or pd.isna(upper_bound):
        within_duration_band = pd.Series(False, index=result.index)
    else:
        within_duration_band = duration_reference.between(lower_bound, upper_bound, inclusive="both")

    result["derived_accuracy_floor"] = derived_accuracy_floor
    result["population_duration_band_lower_seconds"] = lower_bound
    result["population_duration_band_upper_seconds"] = upper_bound
    result["accuracy_floor_method"] = "weighted_otsu_on_smoothed_accuracy_with_chance_floor"
    result["population_duration_band_method"] = "log_duration_tukey_fence_on_user_medians"
    result["meets_accuracy_floor"] = pd.to_numeric(result["accuracy"], errors="coerce").ge(derived_accuracy_floor)
    result["within_population_duration_band"] = within_duration_band.fillna(False)
    result["is_genuine_user"] = (
        result["meets_accuracy_floor"].fillna(False)
        & result["within_population_duration_band"].fillna(False)
        & pd.to_numeric(result["total_votes"], errors="coerce").gt(0)
    )
    return result


def _prepare_christy_votes(
    base_votes: pd.DataFrame,
    reliability_table: pd.DataFrame,
    max_abs_zscore: float,
) -> pd.DataFrame:
    christy_votes = base_votes.merge(
        reliability_table[
            [
                "user_identifier",
                "accuracy",
                "smoothed_accuracy",
                "total_votes",
                "median_duration_seconds",
                "derived_accuracy_floor",
                "population_duration_band_lower_seconds",
                "population_duration_band_upper_seconds",
                "meets_accuracy_floor",
                "within_population_duration_band",
                "is_genuine_user",
            ]
        ],
        on="user_identifier",
        how="left",
        suffixes=("", "_christy"),
    )
    christy_votes = christy_votes[christy_votes["is_genuine_user"].fillna(False)].copy()
    christy_votes = _filter_personal_duration_deviation(christy_votes, max_abs_zscore=max_abs_zscore)
    return christy_votes


def _clip_probability_array(values: np.ndarray | pd.Series, epsilon: float = PROBABILITY_EPSILON) -> np.ndarray:
    return np.clip(np.asarray(values, dtype=float), epsilon, 1.0 - epsilon)


def _sigmoid(values: np.ndarray) -> np.ndarray:
    clipped = np.clip(values, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _counted_binary_votes(votes_df: pd.DataFrame) -> pd.DataFrame:
    counted = votes_df[
        votes_df["counted_vote"] & votes_df["binary_vote"].isin(["Track", "Cascade"]) & votes_df["user_identifier"].notna()
    ].copy()
    if counted.empty:
        return counted
    counted["observed_label_index"] = np.where(counted["binary_vote"] == "Track", 0, 1)
    return counted


def _run_dawid_skene_em(
    votes_df: pd.DataFrame,
    max_iterations: int = EM_MAX_ITERATIONS,
    tolerance: float = EM_CONVERGENCE_TOLERANCE,
    smoothing: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    counted = _counted_binary_votes(votes_df)
    if counted.empty:
        return pd.DataFrame(), pd.DataFrame()

    subject_ids = pd.Index(counted["subject_id"].drop_duplicates().sort_values(), name="subject_id")
    user_ids = pd.Index(counted["user_identifier"].drop_duplicates().sort_values(), name="user_identifier")
    subject_index = pd.Series(np.arange(len(subject_ids)), index=subject_ids)
    user_index = pd.Series(np.arange(len(user_ids)), index=user_ids)

    counted["subject_position"] = counted["subject_id"].map(subject_index).astype(int)
    counted["user_position"] = counted["user_identifier"].map(user_index).astype(int)

    subject_positions = counted["subject_position"].to_numpy(dtype=int)
    user_positions = counted["user_position"].to_numpy(dtype=int)
    observed = counted["observed_label_index"].to_numpy(dtype=int)

    initialization = (
        counted.groupby("subject_id")["observed_label_index"]
        .apply(lambda value: float((value == 0).mean()))
        .reindex(subject_ids)
        .fillna(0.5)
        .to_numpy(dtype=float)
    )
    initialization = _clip_probability_array(initialization)

    posterior = np.column_stack([initialization, 1.0 - initialization])
    class_prior = posterior.mean(axis=0)
    confusion = np.full((len(user_ids), 2, 2), 0.5, dtype=float)

    for _ in range(max_iterations):
        prior_counts = posterior.sum(axis=0) + smoothing
        class_prior = prior_counts / prior_counts.sum()

        confusion_counts = np.full((len(user_ids), 2, 2), smoothing, dtype=float)
        np.add.at(confusion_counts, (user_positions, 0, observed), posterior[subject_positions, 0])
        np.add.at(confusion_counts, (user_positions, 1, observed), posterior[subject_positions, 1])
        confusion = confusion_counts / confusion_counts.sum(axis=2, keepdims=True)
        confusion = _clip_probability_array(confusion)

        log_posterior = np.tile(np.log(class_prior), (len(subject_ids), 1))
        vote_log_likelihood = np.log(confusion[user_positions, :, observed])
        np.add.at(log_posterior, (subject_positions, np.zeros(len(counted), dtype=int)), vote_log_likelihood[:, 0])
        np.add.at(log_posterior, (subject_positions, np.ones(len(counted), dtype=int)), vote_log_likelihood[:, 1])

        log_posterior -= log_posterior.max(axis=1, keepdims=True)
        next_posterior = np.exp(log_posterior)
        next_posterior /= next_posterior.sum(axis=1, keepdims=True)

        if np.max(np.abs(next_posterior - posterior)) < tolerance:
            posterior = next_posterior
            break
        posterior = next_posterior

    subject_probabilities = pd.DataFrame(
        {
            "subject_id": subject_ids.to_numpy(),
            "track_score": posterior[:, 0],
            "cascade_score": posterior[:, 1],
            "model_prior_track": class_prior[0],
            "model_prior_cascade": class_prior[1],
        }
    )
    worker_diagnostics = pd.DataFrame(
        {
            "user_identifier": user_ids.to_numpy(),
            "dawid_skene_p_vote_track_given_true_track": confusion[:, 0, 0],
            "dawid_skene_p_vote_cascade_given_true_track": confusion[:, 0, 1],
            "dawid_skene_p_vote_track_given_true_cascade": confusion[:, 1, 0],
            "dawid_skene_p_vote_cascade_given_true_cascade": confusion[:, 1, 1],
            "dawid_skene_expected_accuracy": (class_prior[0] * confusion[:, 0, 0]) + (class_prior[1] * confusion[:, 1, 1]),
        }
    )
    return subject_probabilities, worker_diagnostics


def _run_one_coin_em(
    votes_df: pd.DataFrame,
    max_iterations: int = EM_MAX_ITERATIONS,
    tolerance: float = EM_CONVERGENCE_TOLERANCE,
    smoothing: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    counted = _counted_binary_votes(votes_df)
    if counted.empty:
        return pd.DataFrame(), pd.DataFrame()

    subject_ids = pd.Index(counted["subject_id"].drop_duplicates().sort_values(), name="subject_id")
    user_ids = pd.Index(counted["user_identifier"].drop_duplicates().sort_values(), name="user_identifier")
    subject_index = pd.Series(np.arange(len(subject_ids)), index=subject_ids)
    user_index = pd.Series(np.arange(len(user_ids)), index=user_ids)

    counted["subject_position"] = counted["subject_id"].map(subject_index).astype(int)
    counted["user_position"] = counted["user_identifier"].map(user_index).astype(int)

    subject_positions = counted["subject_position"].to_numpy(dtype=int)
    user_positions = counted["user_position"].to_numpy(dtype=int)
    observed = counted["observed_label_index"].to_numpy(dtype=int)

    initialization = (
        counted.groupby("subject_id")["observed_label_index"]
        .apply(lambda value: float((value == 0).mean()))
        .reindex(subject_ids)
        .fillna(0.5)
        .to_numpy(dtype=float)
    )
    initialization = _clip_probability_array(initialization)
    posterior = np.column_stack([initialization, 1.0 - initialization])
    class_prior = posterior.mean(axis=0)
    worker_accuracy = np.full(len(user_ids), 0.7, dtype=float)

    for _ in range(max_iterations):
        prior_counts = posterior.sum(axis=0) + smoothing
        class_prior = prior_counts / prior_counts.sum()

        worker_vote_totals = np.full(len(user_ids), 2.0 * smoothing, dtype=float)
        expected_correct = np.full(len(user_ids), smoothing, dtype=float)
        np.add.at(worker_vote_totals, user_positions, 1.0)
        np.add.at(expected_correct, user_positions, posterior[subject_positions, observed])
        worker_accuracy = _clip_probability_array(expected_correct / worker_vote_totals)

        log_posterior = np.tile(np.log(class_prior), (len(subject_ids), 1))
        vote_worker_accuracy = worker_accuracy[user_positions]
        log_if_track = np.where(observed == 0, np.log(vote_worker_accuracy), np.log(1.0 - vote_worker_accuracy))
        log_if_cascade = np.where(observed == 1, np.log(vote_worker_accuracy), np.log(1.0 - vote_worker_accuracy))
        np.add.at(log_posterior, (subject_positions, np.zeros(len(counted), dtype=int)), log_if_track)
        np.add.at(log_posterior, (subject_positions, np.ones(len(counted), dtype=int)), log_if_cascade)

        log_posterior -= log_posterior.max(axis=1, keepdims=True)
        next_posterior = np.exp(log_posterior)
        next_posterior /= next_posterior.sum(axis=1, keepdims=True)

        if np.max(np.abs(next_posterior - posterior)) < tolerance:
            posterior = next_posterior
            break
        posterior = next_posterior

    subject_probabilities = pd.DataFrame(
        {
            "subject_id": subject_ids.to_numpy(),
            "track_score": posterior[:, 0],
            "cascade_score": posterior[:, 1],
            "model_prior_track": class_prior[0],
            "model_prior_cascade": class_prior[1],
        }
    )
    worker_diagnostics = pd.DataFrame(
        {
            "user_identifier": user_ids.to_numpy(),
            "one_coin_accuracy": worker_accuracy,
        }
    )
    return subject_probabilities, worker_diagnostics


def _run_raykar_skill_vote(
    votes_df: pd.DataFrame,
    beta_prior: float = RAYKAR_BETA_PRIOR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    counted = _counted_binary_votes(votes_df)
    if counted.empty:
        return pd.DataFrame(), pd.DataFrame()

    truth_counted = counted[counted["true_label"].isin(["Track", "Cascade"])].copy()
    if truth_counted.empty:
        return pd.DataFrame(), pd.DataFrame()

    truth_counted["is_true_track"] = truth_counted["true_label"].eq("Track")
    truth_counted["is_true_cascade"] = truth_counted["true_label"].eq("Cascade")
    truth_counted["is_vote_track"] = truth_counted["binary_vote"].eq("Track")
    truth_counted["is_vote_cascade"] = truth_counted["binary_vote"].eq("Cascade")
    truth_counted["correct_track_given_track"] = (
        truth_counted["is_true_track"] & truth_counted["is_vote_track"]
    ).astype(int)
    truth_counted["correct_cascade_given_cascade"] = (
        truth_counted["is_true_cascade"] & truth_counted["is_vote_cascade"]
    ).astype(int)

    user_totals = truth_counted.groupby("user_identifier").agg(
        true_track_total=("is_true_track", "sum"),
        true_cascade_total=("is_true_cascade", "sum"),
        track_hits=("correct_track_given_track", "sum"),
        cascade_hits=("correct_cascade_given_cascade", "sum"),
    )
    user_subject_totals = truth_counted.groupby(["user_identifier", "subject_id"]).agg(
        subject_true_track_total=("is_true_track", "sum"),
        subject_true_cascade_total=("is_true_cascade", "sum"),
        subject_track_hits=("correct_track_given_track", "sum"),
        subject_cascade_hits=("correct_cascade_given_cascade", "sum"),
    )

    scored_votes = counted.merge(user_totals.reset_index(), on="user_identifier", how="left")
    scored_votes = scored_votes.merge(user_subject_totals.reset_index(), on=["user_identifier", "subject_id"], how="left")
    fill_zero_columns = [
        "true_track_total",
        "true_cascade_total",
        "track_hits",
        "cascade_hits",
        "subject_true_track_total",
        "subject_true_cascade_total",
        "subject_track_hits",
        "subject_cascade_hits",
    ]
    for column in fill_zero_columns:
        scored_votes[column] = pd.to_numeric(scored_votes[column], errors="coerce").fillna(0.0)

    scored_votes["loo_true_track_total"] = scored_votes["true_track_total"] - scored_votes["subject_true_track_total"]
    scored_votes["loo_true_cascade_total"] = scored_votes["true_cascade_total"] - scored_votes["subject_true_cascade_total"]
    scored_votes["loo_track_hits"] = scored_votes["track_hits"] - scored_votes["subject_track_hits"]
    scored_votes["loo_cascade_hits"] = scored_votes["cascade_hits"] - scored_votes["subject_cascade_hits"]

    scored_votes["worker_sensitivity"] = np.where(
        scored_votes["loo_true_track_total"] > 0,
        (scored_votes["loo_track_hits"] + beta_prior) / (scored_votes["loo_true_track_total"] + (2.0 * beta_prior)),
        0.5,
    )
    scored_votes["worker_specificity"] = np.where(
        scored_votes["loo_true_cascade_total"] > 0,
        (scored_votes["loo_cascade_hits"] + beta_prior) / (scored_votes["loo_true_cascade_total"] + (2.0 * beta_prior)),
        0.5,
    )
    scored_votes["worker_sensitivity"] = _clip_probability_array(scored_votes["worker_sensitivity"])
    scored_votes["worker_specificity"] = _clip_probability_array(scored_votes["worker_specificity"])

    truth_subjects = truth_counted.loc[:, ["subject_id", "true_label"]].drop_duplicates("subject_id")
    global_track_subjects = int(truth_subjects["true_label"].eq("Track").sum())
    global_truth_subjects = int(len(truth_subjects))

    subject_truth_lookup = truth_subjects.set_index("subject_id")["true_label"].to_dict()
    subject_ids = pd.Index(counted["subject_id"].drop_duplicates().sort_values(), name="subject_id")
    subject_truth = subject_ids.to_series(index=subject_ids).map(subject_truth_lookup)
    subject_has_truth = subject_truth.notna().astype(int)
    subject_is_track = subject_truth.eq("Track").astype(int)
    subject_track_prior = (
        (global_track_subjects - subject_is_track + beta_prior)
        / (global_truth_subjects - subject_has_truth + (2.0 * beta_prior))
    )
    subject_track_prior = _clip_probability_array(subject_track_prior)

    scored_votes["vote_log_odds"] = np.where(
        scored_votes["binary_vote"].eq("Track"),
        np.log(scored_votes["worker_sensitivity"]) - np.log(1.0 - scored_votes["worker_specificity"]),
        np.log(1.0 - scored_votes["worker_sensitivity"]) - np.log(scored_votes["worker_specificity"]),
    )
    subject_vote_log_odds = scored_votes.groupby("subject_id")["vote_log_odds"].sum().reindex(subject_ids).fillna(0.0)
    subject_prior_log_odds = np.log(subject_track_prior) - np.log(1.0 - subject_track_prior)
    subject_track_probability = _sigmoid(subject_prior_log_odds + subject_vote_log_odds.to_numpy(dtype=float))

    subject_probabilities = pd.DataFrame(
        {
            "subject_id": subject_ids.to_numpy(),
            "track_score": subject_track_probability,
            "cascade_score": 1.0 - subject_track_probability,
            "model_prior_track": subject_track_prior,
            "model_prior_cascade": 1.0 - subject_track_prior,
        }
    )
    worker_diagnostics = user_totals.reset_index().copy()
    worker_diagnostics["raykar_sensitivity"] = np.where(
        worker_diagnostics["true_track_total"] > 0,
        (worker_diagnostics["track_hits"] + beta_prior) / (worker_diagnostics["true_track_total"] + (2.0 * beta_prior)),
        0.5,
    )
    worker_diagnostics["raykar_specificity"] = np.where(
        worker_diagnostics["true_cascade_total"] > 0,
        (worker_diagnostics["cascade_hits"] + beta_prior) / (worker_diagnostics["true_cascade_total"] + (2.0 * beta_prior)),
        0.5,
    )
    worker_diagnostics["raykar_balanced_accuracy"] = (
        worker_diagnostics["raykar_sensitivity"] + worker_diagnostics["raykar_specificity"]
    ) / 2.0
    return subject_probabilities, worker_diagnostics


def _evaluate_subject_table(
    subject_df: pd.DataFrame,
    prediction: pd.Series,
    method_name: str,
    mapping_type: str,
    threshold: float | None,
    notes: str,
    subset_group: str,
    method_family: str,
    track_score: pd.Series | None = None,
    cascade_score: pd.Series | None = None,
    count_unit: str = "subject",
    contributing_votes: pd.Series | None = None,
) -> tuple[dict[str, object], pd.DataFrame]:
    predictions_df = _subject_prediction_frame(
        subject_df=subject_df,
        prediction=prediction,
        method_name=method_name,
        mapping_type=mapping_type,
        threshold=threshold,
        notes=notes,
        subset_group=subset_group,
        method_family=method_family,
        track_score=track_score,
        cascade_score=cascade_score,
        count_unit=count_unit,
        contributing_votes=contributing_votes,
    )
    summary = _method_summary(
        predictions_df,
        method_name=method_name,
        mapping_type=mapping_type,
        threshold=threshold,
        notes=notes,
        subset_group=subset_group,
        method_family=method_family,
        count_unit=count_unit,
    )
    return summary, predictions_df


def _annotate_variant(
    summary: dict[str, object],
    predictions: pd.DataFrame,
    **metadata: object,
) -> tuple[dict[str, object], pd.DataFrame]:
    for key, value in metadata.items():
        summary[key] = value
        predictions[key] = value
    return summary, predictions


def _vote_level_baseline(votes_df: pd.DataFrame, mapping_type: str) -> tuple[dict[str, object], pd.DataFrame]:
    counted = votes_df[votes_df["counted_vote"] & votes_df["true_label"].notna()].copy()
    counted["prediction"] = counted["binary_vote"]
    metrics = compute_binary_metrics(
        counted["true_label"],
        counted["prediction"],
        sample_weight=pd.Series(1.0, index=counted.index),
    )
    summary = {
        "method_name": "Individual Vote Matrix",
        "method_family": "Individual Vote Matrix",
        "mapping_type": mapping_type,
        "threshold": np.nan,
        "subset_group": "full_dataset",
        "count_unit": "vote",
        "matrix_count_basis": "votes",
        "notes": "Each counted user vote is compared directly to the binary truth label.",
        **metrics,
    }
    predictions = counted.loc[:, ["subject_id", "true_label", "prediction"]].copy()
    predictions["track_score"] = np.where(predictions["prediction"] == "Track", 1.0, 0.0)
    predictions["cascade_score"] = np.where(predictions["prediction"] == "Cascade", 1.0, 0.0)
    predictions["contributing_votes"] = 1.0
    predictions["method_name"] = "Individual Vote Matrix"
    predictions["method_family"] = "Individual Vote Matrix"
    predictions["mapping_type"] = mapping_type
    predictions["threshold"] = np.nan
    predictions["notes"] = "Vote-level baseline."
    predictions["subset_group"] = "full_dataset"
    predictions["count_unit"] = "vote"
    predictions["counted"] = True
    return summary, predictions


def _summary_vote_level_baseline(summary_subject_votes: pd.DataFrame, mapping_type: str) -> tuple[dict[str, object], pd.DataFrame]:
    eligible = summary_subject_votes[summary_subject_votes["true_label"].notna()].copy()
    records: list[dict[str, object]] = []
    for row in eligible.itertuples():
        track_votes = float(getattr(row, "track_votes", 0) or 0)
        cascade_votes = float(getattr(row, "cascade_votes", 0) or 0)
        if track_votes > 0:
            records.append(
                {
                    "subject_id": row.subject_id,
                    "true_label": row.true_label,
                    "prediction": "Track",
                    "track_score": 1.0,
                    "cascade_score": 0.0,
                    "contributing_votes": track_votes,
                }
            )
        if cascade_votes > 0:
            records.append(
                {
                    "subject_id": row.subject_id,
                    "true_label": row.true_label,
                    "prediction": "Cascade",
                    "track_score": 0.0,
                    "cascade_score": 1.0,
                    "contributing_votes": cascade_votes,
                }
            )

    predictions = pd.DataFrame.from_records(
        records,
        columns=[
            "subject_id",
            "true_label",
            "prediction",
            "track_score",
            "cascade_score",
            "contributing_votes",
        ],
    )
    predictions["method_name"] = "Summary Export Individual Vote Matrix"
    predictions["method_family"] = "Summary Export Individual Vote Matrix"
    predictions["mapping_type"] = mapping_type
    predictions["threshold"] = np.nan
    predictions["notes"] = (
        "Each Track and Cascade vote from the per-video summary export is counted directly into the confusion matrix."
    )
    predictions["subset_group"] = "full_dataset"
    predictions["count_unit"] = "vote"
    predictions["counted"] = predictions["prediction"].notna()

    summary = _method_summary(
        predictions_df=predictions,
        method_name="Summary Export Individual Vote Matrix",
        mapping_type=mapping_type,
        threshold=np.nan,
        notes=predictions["notes"].iloc[0] if not predictions.empty else "",
        subset_group="full_dataset",
        method_family="Summary Export Individual Vote Matrix",
        count_unit="vote",
    )
    return summary, predictions


def _margin_bin_table(subject_df: pd.DataFrame, mapping_type: str) -> pd.DataFrame:
    subset = subject_df[subject_df["majority_vote_prediction"].notna() & subject_df["vote_margin"].notna()].copy()
    if subset.empty:
        return pd.DataFrame(columns=["mapping_type", "margin_bin", "bin_midpoint", "subjects", "accuracy"])

    subset["correct"] = (subset["majority_vote_prediction"] == subset["true_label"]).astype(int)
    bins = np.arange(0.0, 1.01, 0.1)
    subset["margin_bin"] = pd.cut(subset["vote_margin"], bins=bins, include_lowest=True, right=True)
    grouped = subset.groupby("margin_bin", observed=False).agg(
        subjects=("subject_id", "size"),
        accuracy=("correct", "mean"),
        min_margin=("vote_margin", "min"),
        max_margin=("vote_margin", "max"),
    )
    grouped = grouped.reset_index()
    grouped["mapping_type"] = mapping_type
    grouped["bin_midpoint"] = (grouped["min_margin"] + grouped["max_margin"]) / 2
    return grouped.loc[:, ["mapping_type", "margin_bin", "bin_midpoint", "subjects", "accuracy"]]


def _confidence_accuracy_table(votes_df: pd.DataFrame, mapping_type: str) -> pd.DataFrame:
    counted = votes_df[votes_df["counted_vote"] & votes_df["true_label"].notna()].copy()
    if counted.empty:
        return pd.DataFrame(
            columns=[
                "analysis_type",
                "mapping_type",
                "confidence_level",
                "votes_counted",
                "correct_votes",
                "accuracy",
            ]
        )

    counted["correct"] = (counted["binary_vote"] == counted["true_label"]).astype(int)

    exact = (
        counted.groupby("confidence")
        .agg(votes_counted=("correct", "size"), correct_votes=("correct", "sum"), accuracy=("correct", "mean"))
        .reset_index()
        .rename(columns={"confidence": "confidence_level"})
    )
    exact["analysis_type"] = "exact_confidence_accuracy"
    exact["mapping_type"] = mapping_type

    cumulative_rows = []
    for filter_name, allowed in available_confidence_filters().items():
        subset = counted[counted["confidence"].isin(allowed)]
        if subset.empty:
            continue
        cumulative_rows.append(
            {
                "analysis_type": "cumulative_confidence_accuracy",
                "mapping_type": mapping_type,
                "confidence_level": filter_name,
                "votes_counted": int(len(subset)),
                "correct_votes": int(subset["correct"].sum()),
                "accuracy": float(subset["correct"].mean()),
            }
        )

    cumulative = pd.DataFrame(cumulative_rows)
    return pd.concat([exact, cumulative], ignore_index=True, sort=False)


def _append_threshold_family(
    summaries: list[dict[str, object]],
    prediction_frames: list[pd.DataFrame],
    subject_votes: pd.DataFrame,
    mapping_type: str,
    method_name: str,
    method_family: str,
    notes: str,
    subset_group: str,
) -> None:
    for threshold in TRACK_RATIO_THRESHOLDS:
        prediction = np.where(subject_votes["track_ratio"] >= threshold, "Track", "Cascade")
        prediction = pd.Series(np.where(subject_votes["track_ratio"].notna(), prediction, pd.NA), index=subject_votes.index)
        summary, predictions = _evaluate_subject_table(
            subject_df=subject_votes,
            prediction=prediction,
            method_name=method_name,
            mapping_type=mapping_type,
            threshold=threshold,
            notes=notes,
            subset_group=subset_group,
            method_family=method_family,
            track_score=subject_votes["track_ratio"],
            cascade_score=subject_votes["cascade_ratio"],
        )
        summaries.append(summary)
        prediction_frames.append(predictions)


def _append_score_threshold_family(
    summaries: list[dict[str, object]],
    prediction_frames: list[pd.DataFrame],
    subject_df: pd.DataFrame,
    mapping_type: str,
    method_name: str,
    method_family: str,
    notes: str,
    subset_group: str,
    track_score: pd.Series,
    cascade_score: pd.Series,
    thresholds: list[float] | None = None,
) -> None:
    thresholds = thresholds if thresholds is not None else CHRISTY_TRACK_SCORE_THRESHOLDS
    for threshold in thresholds:
        prediction = np.where(track_score >= threshold, "Track", "Cascade")
        prediction = pd.Series(np.where(track_score.notna(), prediction, pd.NA), index=subject_df.index)
        summary, predictions = _evaluate_subject_table(
            subject_df=subject_df,
            prediction=prediction,
            method_name=method_name,
            mapping_type=mapping_type,
            threshold=threshold,
            notes=notes,
            subset_group=subset_group,
            method_family=method_family,
            track_score=track_score,
            cascade_score=cascade_score,
        )
        summaries.append(summary)
        prediction_frames.append(predictions)


def _append_bayesian_threshold_family(
    summaries: list[dict[str, object]],
    prediction_frames: list[pd.DataFrame],
    subject_votes: pd.DataFrame,
    mapping_type: str,
    global_track_prior: float,
) -> None:
    for prior_strength in BAYESIAN_PRIOR_STRENGTHS:
        denominator = subject_votes["total_votes"] + prior_strength
        smoothed_track_ratio = (subject_votes["track_votes"] + (prior_strength * global_track_prior)) / denominator.replace(
            {0: np.nan}
        )
        smoothed_cascade_ratio = 1 - smoothed_track_ratio
        for threshold in TRACK_RATIO_THRESHOLDS:
            prediction = np.where(smoothed_track_ratio >= threshold, "Track", "Cascade")
            prediction = pd.Series(np.where(smoothed_track_ratio.notna(), prediction, pd.NA), index=subject_votes.index)
            summary, predictions = _evaluate_subject_table(
                subject_df=subject_votes,
                prediction=prediction,
                method_name=f"Bayesian-Smoothed Track Ratio (prior={prior_strength:g})",
                mapping_type=mapping_type,
                threshold=threshold,
                notes=(
                    "Shrinks each subject's track ratio toward the global track prior to stabilize low-vote subjects."
                ),
                subset_group="full_dataset",
                method_family="Bayesian-Smoothed Track Ratio",
                track_score=smoothed_track_ratio,
                cascade_score=smoothed_cascade_ratio,
            )
            summaries.append(summary)
            prediction_frames.append(predictions)


def _cascade_rescue_mask(subject_votes: pd.DataFrame, rule: dict[str, float | int]) -> pd.Series:
    return (
        subject_votes["track_ratio"].eq(1.0)
        & subject_votes["total_votes"].ge(int(rule["min_votes"]))
        & subject_votes["track_subtype_entropy"].ge(float(rule["entropy_min"]))
        & subject_votes["max_track_subtype_share"].le(float(rule["max_share_max"]))
        & subject_votes["mean_confidence_weight"].le(float(rule["mean_conf_max"]))
    )


def _append_cascade_rescue_methods(
    summaries: list[dict[str, object]],
    prediction_frames: list[pd.DataFrame],
    subject_votes: pd.DataFrame,
    mapping_type: str,
    global_track_prior: float,
) -> None:
    for rule_index, rule in enumerate(CASCADE_RESCUE_RULES, start=1):
        rescue_mask = _cascade_rescue_mask(subject_votes, rule)
        rule_label = (
            f"entropy>={rule['entropy_min']:.2f}, "
            f"maxshare<={rule['max_share_max']:.2f}, "
            f"meanconf<={rule['mean_conf_max']:.2f}, "
            f"n>={int(rule['min_votes'])}"
        )

        base_prediction = pd.Series(
            np.where(subject_votes["track_ratio"] >= 0.25, "Track", "Cascade"),
            index=subject_votes.index,
        )
        rescue_prediction = pd.Series(np.where(rescue_mask, "Cascade", base_prediction), index=subject_votes.index)
        rescue_track_score = pd.Series(np.where(rescue_mask, 0.0, subject_votes["track_ratio"]), index=subject_votes.index)
        rescue_cascade_score = 1 - rescue_track_score
        summary, predictions = _evaluate_subject_table(
            subject_df=subject_votes,
            prediction=rescue_prediction,
            method_name=f"Subtype-Disagreement Cascade Rescue (rule {rule_index})",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes=(
                "Exploratory cascade-rescue heuristic layered on top of broad track-ratio classification. "
                f"Rule: {rule_label}."
            ),
            subset_group="full_dataset",
            method_family="Subtype-Disagreement Cascade Rescue",
            track_score=rescue_track_score,
            cascade_score=rescue_cascade_score,
        )
        summaries.append(summary)
        prediction_frames.append(predictions)

        denominator = subject_votes["total_votes"] + 1.0
        bayes_track_score = (subject_votes["track_votes"] + global_track_prior) / denominator.replace({0: np.nan})
        bayes_prediction = pd.Series(
            np.where(bayes_track_score >= 0.30, "Track", "Cascade"),
            index=subject_votes.index,
        )
        bayes_rescue_prediction = pd.Series(np.where(rescue_mask, "Cascade", bayes_prediction), index=subject_votes.index)
        bayes_rescue_track_score = pd.Series(np.where(rescue_mask, 0.0, bayes_track_score), index=subject_votes.index)
        bayes_rescue_cascade_score = 1 - bayes_rescue_track_score
        summary, predictions = _evaluate_subject_table(
            subject_df=subject_votes,
            prediction=bayes_rescue_prediction,
            method_name=f"Bayesian + Cascade Rescue (rule {rule_index})",
            mapping_type=mapping_type,
            threshold=0.30,
            notes=(
                "Exploratory cascade-rescue heuristic layered on top of Bayesian-smoothed broad classification "
                f"(prior=1, threshold=0.30). Rule: {rule_label}."
            ),
            subset_group="full_dataset",
            method_family="Bayesian + Cascade Rescue",
            track_score=bayes_rescue_track_score,
            cascade_score=bayes_rescue_cascade_score,
        )
        summaries.append(summary)
        prediction_frames.append(predictions)


def run_all_methods(votes_with_truth: pd.DataFrame) -> dict[str, pd.DataFrame]:
    votes_with_truth, behavior_stats = _attach_behavior_flags(votes_with_truth)
    votes_with_truth, experience_stats = _attach_user_experience_features(votes_with_truth)
    votes_with_truth = _attach_soft_behavior_weights(votes_with_truth)

    summaries: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    confidence_tables: list[pd.DataFrame] = []
    margin_bins: list[pd.DataFrame] = []
    reliability_tables: list[pd.DataFrame] = []
    subject_vote_tables: list[pd.DataFrame] = []
    christy_user_tables: list[pd.DataFrame] = []
    gold_literature_tables: list[pd.DataFrame] = []

    for mapping_type in ("strict", "broad"):
        mapped_votes = add_binary_vote_columns(votes_with_truth, mapping_type)

        baseline_summary, baseline_predictions = _vote_level_baseline(mapped_votes, mapping_type)
        summaries.append(baseline_summary)
        prediction_frames.append(baseline_predictions)

        global_track_prior = _global_track_prior(mapped_votes)

        subject_votes = aggregate_subject_votes(votes_with_truth, mapping_name=mapping_type)
        subject_vote_tables.append(subject_votes.assign(table_type="full_votes"))

        majority_summary, majority_predictions = _evaluate_subject_table(
            subject_df=subject_votes,
            prediction=subject_votes["majority_vote_prediction"],
            method_name="Walk Like a Duck / Majority Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes="Simple subject-level majority vote. Ties are skipped.",
            subset_group="full_dataset",
            method_family="Walk Like a Duck / Majority Vote",
            track_score=subject_votes["track_votes"],
            cascade_score=subject_votes["cascade_votes"],
        )
        summaries.append(majority_summary)
        prediction_frames.append(majority_predictions)

        _append_threshold_family(
            summaries=summaries,
            prediction_frames=prediction_frames,
            subject_votes=subject_votes,
            mapping_type=mapping_type,
            method_name="Track Ratio Threshold",
            method_family="Track Ratio Threshold",
            notes="Predict Track when the subject's Track Ratio meets or exceeds the threshold.",
            subset_group="full_dataset",
        )
        _append_bayesian_threshold_family(
            summaries=summaries,
            prediction_frames=prediction_frames,
            subject_votes=subject_votes,
            mapping_type=mapping_type,
            global_track_prior=global_track_prior,
        )
        _append_cascade_rescue_methods(
            summaries=summaries,
            prediction_frames=prediction_frames,
            subject_votes=subject_votes,
            mapping_type=mapping_type,
            global_track_prior=global_track_prior,
        )

        confidence_probability = _normalize_probability(
            subject_votes["confidence_weighted_track_score"],
            subject_votes["confidence_weighted_cascade_score"],
        )
        confidence_summary, confidence_predictions = _evaluate_subject_table(
            subject_df=subject_votes,
            prediction=subject_votes["confidence_weighted_prediction"],
            method_name="Confidence-Weighted Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes="Each vote is weighted by self-reported confidence before aggregation.",
            subset_group="full_dataset",
            method_family="Confidence-Weighted Vote",
            track_score=confidence_probability,
            cascade_score=1 - confidence_probability,
        )
        summaries.append(confidence_summary)
        prediction_frames.append(confidence_predictions)

        experience_subject_votes = aggregate_subject_votes(
            votes_with_truth,
            mapping_name=mapping_type,
            weight_column="experience_weight",
            weighted_tie_break="cascade",
        )
        experience_probability = _normalize_probability(
            experience_subject_votes["weighted_track_score"].clip(lower=0),
            experience_subject_votes["weighted_cascade_score"].clip(lower=0),
        )
        experience_summary, experience_predictions = _evaluate_subject_table(
            subject_df=experience_subject_votes,
            prediction=experience_subject_votes["weighted_prediction"],
            method_name="Experience-Weighted Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes="Weights votes by each user's total amount of prior participation in the export.",
            subset_group="full_dataset",
            method_family="Experience-Weighted Vote",
            track_score=experience_probability,
            cascade_score=1 - experience_probability,
        )
        summaries.append(experience_summary)
        prediction_frames.append(experience_predictions)

        exp_conf_votes = votes_with_truth.copy()
        exp_conf_votes["experience_confidence_weight"] = (
            exp_conf_votes["experience_weight"].fillna(1.0) * exp_conf_votes["confidence_weight"].fillna(0.0)
        )
        exp_conf_subject_votes = aggregate_subject_votes(
            exp_conf_votes,
            mapping_name=mapping_type,
            weight_column="experience_confidence_weight",
            weighted_tie_break="cascade",
        )
        exp_conf_probability = _normalize_probability(
            exp_conf_subject_votes["weighted_track_score"].clip(lower=0),
            exp_conf_subject_votes["weighted_cascade_score"].clip(lower=0),
        )
        exp_conf_summary, exp_conf_predictions = _evaluate_subject_table(
            subject_df=exp_conf_subject_votes,
            prediction=exp_conf_subject_votes["weighted_prediction"],
            method_name="Experience x Confidence Weighted Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes="Multiplies user participation weight by self-reported confidence for each vote.",
            subset_group="full_dataset",
            method_family="Experience x Confidence Weighted Vote",
            track_score=exp_conf_probability,
            cascade_score=1 - exp_conf_probability,
        )
        summaries.append(exp_conf_summary)
        prediction_frames.append(exp_conf_predictions)

        soft_behavior_subject_votes = aggregate_subject_votes(
            votes_with_truth,
            mapping_name=mapping_type,
            weight_column="soft_behavior_weight",
            weighted_tie_break="cascade",
        )
        soft_behavior_probability = _normalize_probability(
            soft_behavior_subject_votes["weighted_track_score"].clip(lower=0),
            soft_behavior_subject_votes["weighted_cascade_score"].clip(lower=0),
        )
        soft_behavior_summary, soft_behavior_predictions = _evaluate_subject_table(
            subject_df=soft_behavior_subject_votes,
            prediction=soft_behavior_subject_votes["weighted_prediction"],
            method_name="Soft Behavior-Weighted Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes="Downweights suspiciously fast, slow, or overly repetitive user behavior without dropping the vote.",
            subset_group="full_dataset",
            method_family="Soft Behavior-Weighted Vote",
            track_score=soft_behavior_probability,
            cascade_score=1 - soft_behavior_probability,
        )
        summaries.append(soft_behavior_summary)
        prediction_frames.append(soft_behavior_predictions)

        quality_votes = votes_with_truth[votes_with_truth["passes_behavior_filter"]].copy()
        quality_subject_votes = aggregate_subject_votes(quality_votes, mapping_name=mapping_type)
        subject_vote_tables.append(quality_subject_votes.assign(table_type="behavior_filtered"))

        quality_majority_summary, quality_majority_predictions = _evaluate_subject_table(
            subject_df=quality_subject_votes,
            prediction=quality_subject_votes["majority_vote_prediction"],
            method_name="Behavior-Filtered Majority Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes="Removes duration outliers and likely spam-through users before majority vote.",
            subset_group="filtered_dataset",
            method_family="Behavior-Filtered Majority Vote",
            track_score=quality_subject_votes["track_votes"],
            cascade_score=quality_subject_votes["cascade_votes"],
        )
        summaries.append(quality_majority_summary)
        prediction_frames.append(quality_majority_predictions)

        quality_confidence_probability = _normalize_probability(
            quality_subject_votes["confidence_weighted_track_score"],
            quality_subject_votes["confidence_weighted_cascade_score"],
        )
        quality_conf_summary, quality_conf_predictions = _evaluate_subject_table(
            subject_df=quality_subject_votes,
            prediction=quality_subject_votes["confidence_weighted_prediction"],
            method_name="Behavior-Filtered Confidence-Weighted Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes="Confidence weighting after removing duration outliers and likely spam-through users.",
            subset_group="filtered_dataset",
            method_family="Behavior-Filtered Confidence-Weighted Vote",
            track_score=quality_confidence_probability,
            cascade_score=1 - quality_confidence_probability,
        )
        summaries.append(quality_conf_summary)
        prediction_frames.append(quality_conf_predictions)

        _append_threshold_family(
            summaries=summaries,
            prediction_frames=prediction_frames,
            subject_votes=quality_subject_votes,
            mapping_type=mapping_type,
            method_name="Behavior-Filtered Track Ratio",
            method_family="Behavior-Filtered Track Ratio",
            notes="Track-ratio threshold after removing duration outliers and likely spam-through users.",
            subset_group="filtered_dataset",
        )

        for margin_threshold in CONFIDENT_DUCK_THRESHOLDS:
            prediction = subject_votes["majority_vote_prediction"].where(subject_votes["vote_margin"] >= margin_threshold, pd.NA)
            summary, predictions = _evaluate_subject_table(
                subject_df=subject_votes,
                prediction=prediction,
                method_name="Confident Duck",
                mapping_type=mapping_type,
                threshold=margin_threshold,
                notes="High-confidence subset: only classify subjects with strong vote-margin agreement.",
                subset_group="high_confidence_subset",
                method_family="Confident Duck",
                track_score=subject_votes["track_ratio"],
                cascade_score=subject_votes["cascade_ratio"],
            )
            summaries.append(summary)
            prediction_frames.append(predictions)

        confidence_tables.append(_confidence_accuracy_table(mapped_votes, mapping_type))
        margin_bins.append(_margin_bin_table(subject_votes, mapping_type))

        high_conf_aggregates: dict[str, pd.DataFrame] = {}
        for filter_name, allowed_confidences in available_confidence_filters().items():
            filtered_subject_votes = aggregate_subject_votes(
                votes_with_truth,
                mapping_name=mapping_type,
                allowed_confidences=allowed_confidences,
            )
            filtered_subject_votes["confidence_filter"] = filter_name
            subject_vote_tables.append(filtered_subject_votes.assign(table_type=filter_name))
            high_conf_aggregates[filter_name] = filtered_subject_votes

            summary, predictions = _evaluate_subject_table(
                subject_df=filtered_subject_votes,
                prediction=filtered_subject_votes["majority_vote_prediction"],
                method_name=f"High-Confidence Majority Vote ({filter_name})",
                mapping_type=mapping_type,
                threshold=np.nan,
                notes=f"Only votes in the '{filter_name}' confidence band are used. Ties are skipped.",
                subset_group="high_confidence_subset",
                method_family="High-Confidence Majority Vote",
                track_score=filtered_subject_votes["track_votes"],
                cascade_score=filtered_subject_votes["cascade_votes"],
            )
            summaries.append(summary)
            prediction_frames.append(predictions)

            _append_threshold_family(
                summaries=summaries,
                prediction_frames=prediction_frames,
                subject_votes=filtered_subject_votes,
                mapping_type=mapping_type,
                method_name=f"High-Confidence Track Ratio ({filter_name})",
                method_family="High-Confidence Track Ratio",
                notes=f"Only votes in the '{filter_name}' confidence band are used.",
                subset_group="high_confidence_subset",
            )

        reducer_votes, reducer_reliability = _attach_reducer_style_weights(mapped_votes)
        reducer_quality_votes = reducer_votes[reducer_votes["reducer_keep_vote"]].copy()
        if not reducer_quality_votes.empty:
            reducer_subject_votes = aggregate_subject_votes(
                reducer_quality_votes,
                mapping_name=mapping_type,
                weight_column="reducer_weight",
                weighted_tie_break="cascade",
            )
            reducer_probability = _normalize_probability(
                reducer_subject_votes["weighted_track_score"].clip(lower=0),
                reducer_subject_votes["weighted_cascade_score"].clip(lower=0),
            )
            reducer_summary, reducer_predictions = _evaluate_subject_table(
                subject_df=reducer_subject_votes,
                prediction=reducer_subject_votes["weighted_prediction"],
                method_name="Reducer-Style Weighted Vote",
                mapping_type=mapping_type,
                threshold=np.nan,
                notes=(
                    "Adopts the reducer-style heuristic from the external script: keep only users with at least 20 percent "
                    "same-dataset binary accuracy, weight votes by accuracy squared, drop votes at or below 6 seconds when "
                    "timing is available, and boost longer-than-10-second votes by a factor of 1.2."
                ),
                subset_group="filtered_dataset",
                method_family="Reducer-Style Weighted Vote",
                track_score=reducer_probability,
                cascade_score=1 - reducer_probability,
            )
            summaries.append(reducer_summary)
            prediction_frames.append(reducer_predictions)

        weighted_votes, reliability_table = _attach_global_reliability_weights(mapped_votes)
        reliability_table = reliability_table.merge(behavior_stats, on="user_identifier", how="left")
        reliability_table = reliability_table.merge(experience_stats, on="user_identifier", how="left")
        if not reducer_reliability.empty:
            reliability_table = reliability_table.merge(
                reducer_reliability,
                on="user_identifier",
                how="left",
            )
        n_answer_classes = int(mapped_votes.loc[mapped_votes["counted_vote"], "binary_vote"].dropna().nunique())
        reliability_table = _attach_christy_genuine_user_flags(
            reliability_table,
            n_answer_classes=n_answer_classes,
        )
        reliability_table["mapping_type"] = mapping_type
        reliability_tables.append(reliability_table)
        christy_user_tables.append(reliability_table.copy())

        loo_votes = _attach_leave_one_subject_out_weights(mapped_votes)
        loo_votes = _attach_leave_one_subject_out_confidence_weights(loo_votes)

        for zscore_threshold in PERSONAL_DURATION_ZSCORE_THRESHOLDS:
            gold_votes_global = _prepare_christy_votes(weighted_votes, reliability_table, max_abs_zscore=zscore_threshold)
            gold_votes_loo = _prepare_christy_votes(loo_votes, reliability_table, max_abs_zscore=zscore_threshold)

            gold_votes_global["gold_accuracy_confidence_weight"] = (
                gold_votes_global["accuracy"].fillna(0.0) * gold_votes_global["confidence_weight"].fillna(0.0)
            )
            gold_votes_global["gold_smoothed_confidence_weight"] = (
                gold_votes_global["smoothed_accuracy"].fillna(0.0) * gold_votes_global["confidence_weight"].fillna(0.0)
            )
            gold_votes_loo["gold_loo_smoothed_confidence_weight"] = (
                gold_votes_loo["loo_smoothed_accuracy"].fillna(0.0) * gold_votes_loo["confidence_weight"].fillna(0.0)
            )

            gold_subjects_for_literature = aggregate_subject_votes(
                gold_votes_global,
                mapping_name=mapping_type,
            )
            if not gold_subjects_for_literature.empty:
                literature_method_specs = [
                    (
                        "Gold Medal Dawid-Skene EM Vote",
                        "Gold Medal Literature Tests",
                        "Classical Dawid-Skene EM crowd model that jointly infers worker confusion matrices and subject labels from the filtered vote set.",
                        _run_dawid_skene_em,
                    ),
                    (
                        "Gold Medal One-Coin EM Vote",
                        "Gold Medal Literature Tests",
                        "One-coin EM crowd model that estimates a single accuracy parameter per worker and infers subject labels from the filtered vote set.",
                        _run_one_coin_em,
                    ),
                    (
                        "Gold Medal Raykar LOO Skill Vote",
                        "Gold Medal Literature Tests",
                        "Leave-one-subject-out worker-skill model using per-worker sensitivity and specificity, then combining votes as a smoothed log-odds crowd classifier.",
                        _run_raykar_skill_vote,
                    ),
                ]
                for method_stem, method_family, short_note, runner in literature_method_specs:
                    subject_probabilities, worker_diagnostics = runner(gold_votes_global)
                    if subject_probabilities.empty:
                        continue
                    if not worker_diagnostics.empty:
                        worker_diagnostics = worker_diagnostics.copy()
                        worker_diagnostics["mapping_type"] = mapping_type
                        worker_diagnostics["personal_duration_zscore_threshold"] = zscore_threshold
                        worker_diagnostics["literature_method"] = method_stem
                        gold_literature_tables.append(worker_diagnostics)

                    scored_subjects = gold_subjects_for_literature.merge(
                        subject_probabilities.loc[:, ["subject_id", "track_score", "cascade_score"]],
                        on="subject_id",
                        how="left",
                    )
                    if scored_subjects["track_score"].notna().sum() == 0:
                        continue
                    _append_score_threshold_family(
                        summaries=summaries,
                        prediction_frames=prediction_frames,
                        subject_df=scored_subjects,
                        mapping_type=mapping_type,
                        method_name=f"{method_stem} (user-z<={zscore_threshold:.1f})",
                        method_family=method_family,
                        notes=(
                            f"{short_note} This variant uses the same Gold Medal genuine-user gate: the minimum accuracy floor "
                            "is derived from the observed smoothed-accuracy distribution using a weighted Otsu split with a "
                            "chance-performance floor, the acceptable user-time band is derived from Tukey fences on log user "
                            "median durations, and each individual vote must also be within the threshold number of "
                            "personal-duration standard deviations from that user's own average."
                        ),
                        subset_group="filtered_dataset",
                        track_score=scored_subjects["track_score"],
                        cascade_score=scored_subjects["cascade_score"],
                    )

            gold_variant_specs = [
                (
                    gold_votes_global,
                    "accuracy",
                    f"Gold Medal Accuracy Vote (user-z<={zscore_threshold:.1f})",
                    "Gold Medal Tests",
                    "Weights each genuine user's vote by that user's observed accuracy.",
                ),
                (
                    gold_votes_global,
                    "smoothed_accuracy",
                    f"Gold Medal Smoothed Accuracy Vote (user-z<={zscore_threshold:.1f})",
                    "Gold Medal Tests",
                    "Weights each genuine user's vote by smoothed accuracy to stabilize small-sample users.",
                ),
                (
                    gold_votes_global,
                    "gold_accuracy_confidence_weight",
                    f"Gold Medal Accuracy x Confidence Vote (user-z<={zscore_threshold:.1f})",
                    "Gold Medal Tests",
                    "Weights each genuine user's vote by observed accuracy multiplied by self-reported confidence.",
                ),
                (
                    gold_votes_global,
                    "gold_smoothed_confidence_weight",
                    f"Gold Medal Smoothed Accuracy x Confidence Vote (user-z<={zscore_threshold:.1f})",
                    "Gold Medal Tests",
                    "Weights each genuine user's vote by smoothed accuracy multiplied by self-reported confidence.",
                ),
                (
                    gold_votes_loo,
                    "loo_smoothed_accuracy",
                    f"Gold Medal LOO Smoothed Accuracy Vote (user-z<={zscore_threshold:.1f})",
                    "Gold Medal Tests",
                    "Weights each genuine user's vote by leave-one-subject-out smoothed accuracy.",
                ),
                (
                    gold_votes_loo,
                    "gold_loo_smoothed_confidence_weight",
                    f"Gold Medal LOO Smoothed Accuracy x Confidence Vote (user-z<={zscore_threshold:.1f})",
                    "Gold Medal Tests",
                    "Weights each genuine user's vote by leave-one-subject-out smoothed accuracy multiplied by confidence.",
                ),
            ]

            for gold_votes_source, weight_column, method_name, method_family, short_note in gold_variant_specs:
                if gold_votes_source.empty:
                    continue
                gold_subjects = aggregate_subject_votes(
                    gold_votes_source,
                    mapping_name=mapping_type,
                    weight_column=weight_column,
                    weighted_tie_break="cascade",
                )
                if gold_subjects.empty:
                    continue
                gold_track_probability = _normalize_probability(
                    gold_subjects["weighted_track_score"].clip(lower=0),
                    gold_subjects["weighted_cascade_score"].clip(lower=0),
                )
                gold_notes = (
                    f"{short_note} Only 'genuine' users are retained: the minimum accuracy floor is derived "
                    "from the observed smoothed-accuracy distribution using a weighted Otsu split with a "
                    "chance-performance floor, the acceptable user-time band is derived from Tukey fences on "
                    "log user median durations, and each specific vote must also be within the threshold number "
                    "of personal-duration standard deviations from that user's own average."
                )
                _append_score_threshold_family(
                    summaries=summaries,
                    prediction_frames=prediction_frames,
                    subject_df=gold_subjects,
                    mapping_type=mapping_type,
                    method_name=method_name,
                    method_family=method_family,
                    notes=gold_notes,
                    subset_group="filtered_dataset",
                    track_score=gold_track_probability,
                    cascade_score=1 - gold_track_probability,
                )

        reliability_modes = {
            "accuracy": "accuracy",
            "centered_accuracy": "centered_accuracy",
            "logit_smoothed_accuracy": "logit_smoothed_accuracy",
        }
        for note_name, weight_column in reliability_modes.items():
            votes_with_weights = weighted_votes.copy()
            votes_with_weights["method_weight"] = votes_with_weights[weight_column].fillna(0.0)
            weighted_subjects = aggregate_subject_votes(
                votes_with_weights,
                mapping_name=mapping_type,
                weight_column="method_weight",
                weighted_tie_break="cascade",
            )
            track_probability = _normalize_probability(
                weighted_subjects["weighted_track_score"].clip(lower=0),
                weighted_subjects["weighted_cascade_score"].clip(lower=0),
            )
            summary, predictions = _evaluate_subject_table(
                subject_df=weighted_subjects,
                prediction=weighted_subjects["weighted_prediction"],
                method_name=f"User Reliability Weighting (Global, {note_name})",
                mapping_type=mapping_type,
                threshold=np.nan,
                notes=(
                    "Exploratory same-dataset user-reliability weighting. "
                    f"Weight mode: {note_name}."
                ),
                subset_group="full_dataset",
                method_family="User Reliability Weighting (Global)",
                track_score=track_probability,
                cascade_score=1 - track_probability,
            )
            summaries.append(summary)
            prediction_frames.append(predictions)

        loo_modes = {
            "accuracy": "loo_accuracy",
            "centered_accuracy": "loo_centered_accuracy",
            "logit_smoothed_accuracy": "loo_logit_smoothed_accuracy",
            "smoothed_accuracy": "loo_smoothed_accuracy",
        }
        loo_weighted_subjects_for_ensemble = None
        for note_name, weight_column in loo_modes.items():
            votes_with_weights = loo_votes.copy()
            votes_with_weights["method_weight"] = votes_with_weights[weight_column].fillna(0.0)
            weighted_subjects = aggregate_subject_votes(
                votes_with_weights,
                mapping_name=mapping_type,
                weight_column="method_weight",
                weighted_tie_break="cascade",
            )
            if weight_column == "loo_smoothed_accuracy":
                loo_weighted_subjects_for_ensemble = weighted_subjects.copy()
            track_probability = _normalize_probability(
                weighted_subjects["weighted_track_score"].clip(lower=0),
                weighted_subjects["weighted_cascade_score"].clip(lower=0),
            )
            summary, predictions = _evaluate_subject_table(
                subject_df=weighted_subjects,
                prediction=weighted_subjects["weighted_prediction"],
                method_name=f"User Reliability Weighting (LOO, {note_name})",
                mapping_type=mapping_type,
                threshold=np.nan,
                notes=(
                    "Leave-one-subject-out reliability weighting. "
                    f"Weight mode: {note_name}."
                ),
                subset_group="full_dataset",
                method_family="User Reliability Weighting (LOO)",
                track_score=track_probability,
                cascade_score=1 - track_probability,
            )
            summaries.append(summary)
            prediction_frames.append(predictions)

        loo_confidence_votes = loo_votes.copy()
        loo_confidence_votes["method_weight"] = loo_confidence_votes["loo_confidence_smoothed_accuracy"].fillna(0.5)
        loo_confidence_subjects = aggregate_subject_votes(
            loo_confidence_votes,
            mapping_name=mapping_type,
            weight_column="method_weight",
            weighted_tie_break="cascade",
        )
        loo_confidence_probability = _normalize_probability(
            loo_confidence_subjects["weighted_track_score"].clip(lower=0),
            loo_confidence_subjects["weighted_cascade_score"].clip(lower=0),
        )
        loo_confidence_summary, loo_confidence_predictions = _evaluate_subject_table(
            subject_df=loo_confidence_subjects,
            prediction=loo_confidence_subjects["weighted_prediction"],
            method_name="LOO Confidence-Calibrated Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes="Uses leave-one-subject-out empirical accuracy of each confidence band as the vote weight.",
            subset_group="full_dataset",
            method_family="LOO Confidence-Calibrated Vote",
            track_score=loo_confidence_probability,
            cascade_score=1 - loo_confidence_probability,
        )
        summaries.append(loo_confidence_summary)
        prediction_frames.append(loo_confidence_predictions)

        loo_reliability_conf_votes = loo_votes.copy()
        loo_reliability_conf_votes["method_weight"] = (
            loo_reliability_conf_votes["loo_smoothed_accuracy"].fillna(0.5)
            * loo_reliability_conf_votes["confidence_weight"].fillna(0.0)
        )
        loo_reliability_conf_subjects = aggregate_subject_votes(
            loo_reliability_conf_votes,
            mapping_name=mapping_type,
            weight_column="method_weight",
            weighted_tie_break="cascade",
        )
        loo_reliability_conf_probability = _normalize_probability(
            loo_reliability_conf_subjects["weighted_track_score"].clip(lower=0),
            loo_reliability_conf_subjects["weighted_cascade_score"].clip(lower=0),
        )
        loo_reliability_conf_summary, loo_reliability_conf_predictions = _evaluate_subject_table(
            subject_df=loo_reliability_conf_subjects,
            prediction=loo_reliability_conf_subjects["weighted_prediction"],
            method_name="LOO Reliability x Confidence Weighted Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes="Combines leave-one-subject-out user reliability with self-reported confidence on each vote.",
            subset_group="full_dataset",
            method_family="LOO Reliability x Confidence Weighted Vote",
            track_score=loo_reliability_conf_probability,
            cascade_score=1 - loo_reliability_conf_probability,
        )
        summaries.append(loo_reliability_conf_summary)
        prediction_frames.append(loo_reliability_conf_predictions)

        majority_probability = pd.Series(
            np.where(
                subject_votes["majority_vote_prediction"] == "Track",
                1.0,
                np.where(subject_votes["majority_vote_prediction"] == "Cascade", 0.0, 0.5),
            ),
            index=subject_votes.index,
        )
        high_conf_source = high_conf_aggregates.get("mostly_and_above", subject_votes)
        high_conf_scores = high_conf_source.loc[:, ["subject_id", "track_ratio"]].rename(
            columns={"track_ratio": "high_conf_track_ratio"}
        )
        ensemble = subject_votes.loc[:, ["subject_id", "true_label", "track_ratio"]].rename(
            columns={"track_ratio": "track_ratio_score"}
        )
        ensemble["total_votes"] = subject_votes["total_votes"].values
        ensemble["majority_score"] = majority_probability.values
        ensemble["confidence_weighted_score"] = confidence_probability.values
        if loo_weighted_subjects_for_ensemble is not None:
            loo_probability = _normalize_probability(
                loo_weighted_subjects_for_ensemble["weighted_track_score"].clip(lower=0),
                loo_weighted_subjects_for_ensemble["weighted_cascade_score"].clip(lower=0),
            )
            ensemble["reliability_score"] = loo_probability.values
        else:
            ensemble["reliability_score"] = np.nan

        ensemble = ensemble.merge(high_conf_scores, on="subject_id", how="left")
        ensemble["ensemble_track_score"] = ensemble[
            [
                "track_ratio_score",
                "majority_score",
                "confidence_weighted_score",
                "reliability_score",
                "high_conf_track_ratio",
            ]
        ].mean(axis=1, skipna=True)
        ensemble["ensemble_cascade_score"] = 1 - ensemble["ensemble_track_score"]

        for threshold in ENSEMBLE_THRESHOLDS:
            prediction = np.where(ensemble["ensemble_track_score"] >= threshold, "Track", "Cascade")
            prediction = pd.Series(np.where(ensemble["ensemble_track_score"].notna(), prediction, pd.NA), index=ensemble.index)
            summary, predictions = _evaluate_subject_table(
                subject_df=ensemble.rename(columns={"ensemble_track_score": "track_score"}),
                prediction=prediction,
                method_name="Ensemble Average",
                mapping_type=mapping_type,
                threshold=threshold,
                notes="Average of track-ratio, majority, confidence-weighted, high-confidence, and LOO reliability scores.",
                subset_group="full_dataset",
                method_family="Ensemble Average",
                track_score=ensemble["ensemble_track_score"],
                cascade_score=ensemble["ensemble_cascade_score"],
            )
            summaries.append(summary)
            prediction_frames.append(predictions)

    method_comparison = pd.DataFrame(summaries)
    subject_level_predictions = pd.concat(prediction_frames, ignore_index=True, sort=False)
    confidence_results = pd.concat(confidence_tables, ignore_index=True, sort=False)
    bin_results = pd.concat(margin_bins, ignore_index=True, sort=False)
    user_reliability_scores = pd.concat(reliability_tables, ignore_index=True, sort=False)
    threshold_results = method_comparison[method_comparison["threshold"].notna()].copy()
    subject_vote_table = pd.concat(subject_vote_tables, ignore_index=True, sort=False)

    return {
        "method_comparison": method_comparison,
        "subject_level_predictions": subject_level_predictions,
        "user_reliability_scores": user_reliability_scores,
        "threshold_results": threshold_results,
        "confidence_results": confidence_results,
        "bin_results": bin_results,
        "subject_vote_table": subject_vote_table,
        "behavior_flagged_votes": votes_with_truth,
        "christy_genuine_user_scores": pd.concat(christy_user_tables, ignore_index=True, sort=False),
        "gold_medal_literature_diagnostics": (
            pd.concat(gold_literature_tables, ignore_index=True, sort=False) if gold_literature_tables else pd.DataFrame()
        ),
    }


def run_summary_export_methods(summary_subject_votes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    summaries: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    margin_bins: list[pd.DataFrame] = []
    subject_vote_tables: list[pd.DataFrame] = []

    for mapping_type in ("strict", "broad"):
        subject_votes = summary_subject_votes.copy()
        subject_votes["mapping_type"] = mapping_type
        subject_vote_tables.append(subject_votes.assign(table_type="full_votes"))

        total_vote_sum = float(subject_votes["total_votes"].sum())
        global_track_prior = float(subject_votes["track_votes"].sum()) / total_vote_sum if total_vote_sum > 0 else 0.5

        vote_level_summary, vote_level_predictions = _summary_vote_level_baseline(subject_votes, mapping_type)
        summaries.append(vote_level_summary)
        prediction_frames.append(vote_level_predictions)

        majority_summary, majority_predictions = _evaluate_subject_table(
            subject_df=subject_votes,
            prediction=subject_votes["majority_vote_prediction"],
            method_name="Summary Export Majority Vote",
            mapping_type=mapping_type,
            threshold=np.nan,
            notes=(
                "Uses the per-video Track and Cascade counts already bundled in the summary export. "
                "This mode does not reconstruct individual user votes."
            ),
            subset_group="full_dataset",
            method_family="Summary Export Majority Vote",
            track_score=subject_votes["track_votes"],
            cascade_score=subject_votes["cascade_votes"],
        )
        majority_summary, majority_predictions = _annotate_variant(
            majority_summary,
            majority_predictions,
            minimum_total_votes_required=np.nan,
            minimum_vote_margin_required=np.nan,
            bayesian_prior_strength=np.nan,
            vote_gate_type="none",
            global_track_prior=global_track_prior,
        )
        summaries.append(majority_summary)
        prediction_frames.append(majority_predictions)

        threshold_notes = (
            "Sweeps thresholds over the pre-aggregated Track Ratio in the summary export. "
            "Raw per-user classifications are not required."
        )
        bayes_notes = "Bayesian smoothing applied directly to the per-video Track/Cascade counts in the summary export."

        subset_variants: list[tuple[pd.DataFrame, str, float | None, str]] = [
            (subject_votes, "full_dataset", None, "none"),
        ]
        for minimum_votes in SUMMARY_MIN_VOTE_THRESHOLDS:
            filtered_votes = subject_votes[subject_votes["total_votes"].ge(minimum_votes)].copy()
            if filtered_votes.empty:
                continue
            subset_variants.append((filtered_votes, f"min_votes_{minimum_votes}_plus", float(minimum_votes), "minimum_votes"))

            majority_subset_summary, majority_subset_predictions = _evaluate_subject_table(
                subject_df=filtered_votes,
                prediction=filtered_votes["majority_vote_prediction"],
                method_name=f"Summary Export Majority Vote (min votes >= {minimum_votes})",
                mapping_type=mapping_type,
                threshold=np.nan,
                notes=(
                    "Uses the per-video Track and Cascade counts already bundled in the summary export, "
                    f"restricted to videos with at least {minimum_votes} votes."
                ),
                subset_group=f"min_votes_{minimum_votes}_plus",
                method_family="Summary Export Majority Vote",
                track_score=filtered_votes["track_votes"],
                cascade_score=filtered_votes["cascade_votes"],
            )
            majority_subset_summary, majority_subset_predictions = _annotate_variant(
                majority_subset_summary,
                majority_subset_predictions,
                minimum_total_votes_required=float(minimum_votes),
                minimum_vote_margin_required=np.nan,
                bayesian_prior_strength=np.nan,
                vote_gate_type="minimum_votes",
                global_track_prior=global_track_prior,
            )
            summaries.append(majority_subset_summary)
            prediction_frames.append(majority_subset_predictions)

        for variant_votes, subset_group, minimum_votes, gate_type in subset_variants:
            threshold_start = len(summaries)
            _append_threshold_family(
                summaries=summaries,
                prediction_frames=prediction_frames,
                subject_votes=variant_votes,
                mapping_type=mapping_type,
                method_name=(
                    "Summary Export Track Ratio Threshold"
                    if minimum_votes is None
                    else f"Summary Export Track Ratio Threshold (min votes >= {int(minimum_votes)})"
                ),
                method_family="Summary Export Track Ratio Threshold",
                notes=threshold_notes if minimum_votes is None else f"{threshold_notes} Only videos with at least {int(minimum_votes)} votes are included.",
                subset_group=subset_group,
            )
            for index in range(threshold_start, len(summaries)):
                summaries[index]["minimum_total_votes_required"] = minimum_votes if minimum_votes is not None else np.nan
                summaries[index]["minimum_vote_margin_required"] = np.nan
                summaries[index]["bayesian_prior_strength"] = np.nan
                summaries[index]["vote_gate_type"] = gate_type
                summaries[index]["global_track_prior"] = global_track_prior
            for frame_index in range(threshold_start, len(prediction_frames)):
                prediction_frames[frame_index]["minimum_total_votes_required"] = minimum_votes if minimum_votes is not None else np.nan
                prediction_frames[frame_index]["minimum_vote_margin_required"] = np.nan
                prediction_frames[frame_index]["bayesian_prior_strength"] = np.nan
                prediction_frames[frame_index]["vote_gate_type"] = gate_type
                prediction_frames[frame_index]["global_track_prior"] = global_track_prior

            bayes_start = len(summaries)
            _append_bayesian_threshold_family(
                summaries=summaries,
                prediction_frames=prediction_frames,
                subject_votes=variant_votes,
                mapping_type=mapping_type,
                global_track_prior=global_track_prior,
            )
            for index in range(bayes_start, len(summaries)):
                method_name = str(summaries[index]["method_name"])
                prior_strength = np.nan
                if "prior=" in method_name:
                    try:
                        prior_strength = float(method_name.split("prior=")[1].split(")")[0])
                    except Exception:
                        prior_strength = np.nan
                suffix = "" if minimum_votes is None else f" (min votes >= {int(minimum_votes)})"
                summaries[index]["method_name"] = (
                    f"Summary Export Bayesian-Smoothed Track Ratio (prior={prior_strength:g}){suffix}"
                    if pd.notna(prior_strength)
                    else f"Summary Export Bayesian-Smoothed Track Ratio{suffix}"
                )
                summaries[index]["method_family"] = "Summary Export Bayesian-Smoothed Track Ratio"
                summaries[index]["notes"] = bayes_notes if minimum_votes is None else f"{bayes_notes} Only videos with at least {int(minimum_votes)} votes are included."
                summaries[index]["subset_group"] = subset_group
                summaries[index]["minimum_total_votes_required"] = minimum_votes if minimum_votes is not None else np.nan
                summaries[index]["minimum_vote_margin_required"] = np.nan
                summaries[index]["bayesian_prior_strength"] = prior_strength
                summaries[index]["vote_gate_type"] = gate_type
                summaries[index]["global_track_prior"] = global_track_prior
            for frame_index in range(bayes_start, len(prediction_frames)):
                method_name = str(prediction_frames[frame_index]["method_name"].iloc[0])
                prior_strength = np.nan
                if "prior=" in method_name:
                    try:
                        prior_strength = float(method_name.split("prior=")[1].split(")")[0])
                    except Exception:
                        prior_strength = np.nan
                suffix = "" if minimum_votes is None else f" (min votes >= {int(minimum_votes)})"
                prediction_frames[frame_index]["method_name"] = (
                    f"Summary Export Bayesian-Smoothed Track Ratio (prior={prior_strength:g}){suffix}"
                    if pd.notna(prior_strength)
                    else f"Summary Export Bayesian-Smoothed Track Ratio{suffix}"
                )
                prediction_frames[frame_index]["method_family"] = "Summary Export Bayesian-Smoothed Track Ratio"
                prediction_frames[frame_index]["notes"] = bayes_notes if minimum_votes is None else f"{bayes_notes} Only videos with at least {int(minimum_votes)} votes are included."
                prediction_frames[frame_index]["subset_group"] = subset_group
                prediction_frames[frame_index]["minimum_total_votes_required"] = minimum_votes if minimum_votes is not None else np.nan
                prediction_frames[frame_index]["minimum_vote_margin_required"] = np.nan
                prediction_frames[frame_index]["bayesian_prior_strength"] = prior_strength
                prediction_frames[frame_index]["vote_gate_type"] = gate_type
                prediction_frames[frame_index]["global_track_prior"] = global_track_prior

        for margin_threshold in SUMMARY_MARGIN_GATE_THRESHOLDS:
            gated_prediction = subject_votes["majority_vote_prediction"].where(subject_votes["vote_margin"] >= margin_threshold, pd.NA)
            gated_summary, gated_predictions = _evaluate_subject_table(
                subject_df=subject_votes,
                prediction=gated_prediction,
                method_name=f"Summary Export Margin-Gated Majority Vote (margin >= {margin_threshold:.2f})",
                mapping_type=mapping_type,
                threshold=margin_threshold,
                notes="Only classify videos whose Track/Cascade vote margin clears the selected threshold.",
                subset_group="margin_gated_subset",
                method_family="Summary Export Margin-Gated Majority Vote",
                track_score=subject_votes["track_votes"],
                cascade_score=subject_votes["cascade_votes"],
            )
            gated_summary, gated_predictions = _annotate_variant(
                gated_summary,
                gated_predictions,
                minimum_total_votes_required=np.nan,
                minimum_vote_margin_required=float(margin_threshold),
                bayesian_prior_strength=np.nan,
                vote_gate_type="minimum_margin",
                global_track_prior=global_track_prior,
            )
            summaries.append(gated_summary)
            prediction_frames.append(gated_predictions)

        margin_bins.append(_margin_bin_table(subject_votes, mapping_type))

    method_comparison = pd.DataFrame(summaries)
    subject_level_predictions = pd.concat(prediction_frames, ignore_index=True, sort=False) if prediction_frames else pd.DataFrame()
    confidence_results = pd.DataFrame(
        columns=["analysis_type", "mapping_type", "confidence_level", "votes_counted", "correct_votes", "accuracy"]
    )
    bin_results = pd.concat(margin_bins, ignore_index=True, sort=False) if margin_bins else pd.DataFrame()
    threshold_results = method_comparison[method_comparison["threshold"].notna()].copy() if not method_comparison.empty else pd.DataFrame()
    subject_vote_table = pd.concat(subject_vote_tables, ignore_index=True, sort=False) if subject_vote_tables else pd.DataFrame()

    return {
        "method_comparison": method_comparison,
        "subject_level_predictions": subject_level_predictions,
        "user_reliability_scores": pd.DataFrame(
            columns=["user_identifier", "total_votes", "correct_votes", "accuracy", "smoothed_accuracy"]
        ),
        "threshold_results": threshold_results,
        "confidence_results": confidence_results,
        "bin_results": bin_results,
        "subject_vote_table": subject_vote_table,
        "behavior_flagged_votes": summary_subject_votes.copy(),
        "christy_genuine_user_scores": pd.DataFrame(
            columns=["user_identifier", "genuine_user_score", "total_votes", "correct_votes"]
        ),
        "gold_medal_literature_diagnostics": pd.DataFrame(
            columns=["diagnostic_name", "diagnostic_value", "notes"]
        ),
    }


def _multiclass_prediction_frame(
    prediction_df: pd.DataFrame,
    prediction_column: str,
    method_name: str,
    notes: str,
    subset_group: str,
    count_unit: str = "subject",
    threshold: float | None = np.nan,
) -> pd.DataFrame:
    frame = prediction_df.loc[:, ["subject_id", "true_multiclass_label"]].copy()
    frame = frame.rename(columns={"true_multiclass_label": "true_label"})
    frame["prediction"] = prediction_df[prediction_column]
    frame["contributing_votes"] = pd.to_numeric(
        prediction_df.get("raw_total_votes", pd.Series(1.0, index=prediction_df.index)),
        errors="coerce",
    ).fillna(0.0)
    frame["method_name"] = method_name
    frame["method_family"] = "5-Class Multiclass"
    frame["mapping_type"] = "5_class"
    frame["threshold"] = threshold
    frame["notes"] = notes
    frame["subset_group"] = subset_group
    frame["count_unit"] = count_unit
    frame["counted"] = frame["prediction"].notna()
    return frame


def _multiclass_summary(frame: pd.DataFrame) -> dict[str, object]:
    metrics = compute_multiclass_metrics(
        frame["true_label"],
        frame["prediction"],
        labels=MULTICLASS_LABEL_ORDER,
        sample_weight=frame.get("contributing_votes"),
    )
    return {
        "method_name": frame["method_name"].iloc[0],
        "method_family": frame["method_family"].iloc[0],
        "mapping_type": frame["mapping_type"].iloc[0],
        "threshold": frame["threshold"].iloc[0],
        "subset_group": frame["subset_group"].iloc[0],
        "count_unit": frame["count_unit"].iloc[0],
        "matrix_count_basis": "video_votes" if frame["count_unit"].iloc[0] == "subject" else "votes",
        "notes": frame["notes"].iloc[0],
        **metrics,
    }


def run_multiclass_methods(votes_with_features: pd.DataFrame) -> dict[str, pd.DataFrame]:
    summaries: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []

    counted_votes = votes_with_features[
        votes_with_features["true_multiclass_label"].isin(MULTICLASS_LABEL_ORDER)
        & votes_with_features["normalized_answer"].isin(MULTICLASS_LABEL_ORDER)
    ].copy()
    if not counted_votes.empty:
        vote_level = counted_votes.loc[:, ["subject_id", "true_multiclass_label", "normalized_answer"]].copy()
        vote_level = vote_level.rename(columns={"true_multiclass_label": "true_label", "normalized_answer": "prediction"})
        vote_level["method_name"] = "Individual Vote Matrix (5-Class)"
        vote_level["method_family"] = "5-Class Multiclass"
        vote_level["mapping_type"] = "5_class"
        vote_level["threshold"] = np.nan
        vote_level["notes"] = "Each counted user vote is compared directly to the 5-class truth label."
        vote_level["subset_group"] = "full_dataset"
        vote_level["count_unit"] = "vote"
        vote_level["contributing_votes"] = 1.0
        vote_level["counted"] = True
        prediction_frames.append(vote_level)
        summaries.append(_multiclass_summary(vote_level))

    subject_votes = aggregate_subject_votes_multiclass(votes_with_features)
    if not subject_votes.empty:
        methods = [
            ("multiclass_majority_prediction", "Multiclass Majority Vote", "Plurality vote across the five user categories."),
            (
                "multiclass_confidence_weighted_prediction",
                "Multiclass Confidence-Weighted Vote",
                "Confidence-weighted plurality across the five user categories.",
            ),
        ]
        for column, method_name, notes in methods:
            frame = _multiclass_prediction_frame(subject_votes, column, method_name, notes, "full_dataset")
            prediction_frames.append(frame)
            summaries.append(_multiclass_summary(frame))

    behavior_votes = votes_with_features[votes_with_features["passes_behavior_filter"]].copy()
    behavior_subject_votes = aggregate_subject_votes_multiclass(behavior_votes)
    if not behavior_subject_votes.empty:
        methods = [
            (
                "multiclass_majority_prediction",
                "Behavior-Filtered Multiclass Majority Vote",
                "Five-class plurality vote after removing likely behavior outliers.",
            ),
            (
                "multiclass_confidence_weighted_prediction",
                "Behavior-Filtered Multiclass Confidence-Weighted Vote",
                "Five-class confidence-weighted plurality after removing likely behavior outliers.",
            ),
        ]
        for column, method_name, notes in methods:
            frame = _multiclass_prediction_frame(behavior_subject_votes, column, method_name, notes, "filtered_dataset")
            prediction_frames.append(frame)
            summaries.append(_multiclass_summary(frame))

    weighted_multiclass_specs = [
        ("experience_weight", "Experience-Weighted Multiclass Vote", "Five-class plurality weighted by user participation volume."),
        (
            "experience_confidence_weight",
            "Experience x Confidence Weighted Multiclass Vote",
            "Five-class plurality weighted by user participation and self-reported confidence.",
        ),
        ("soft_behavior_weight", "Soft Behavior-Weighted Multiclass Vote", "Five-class plurality with soft behavior penalties."),
    ]
    temp_votes = votes_with_features.copy()
    temp_votes["experience_confidence_weight"] = temp_votes["experience_weight"].fillna(1.0) * temp_votes["confidence_weight"].fillna(0.0)
    for weight_column, method_name, notes in weighted_multiclass_specs:
        weighted_subject_votes = aggregate_subject_votes_multiclass(temp_votes, weight_column=weight_column)
        if weighted_subject_votes.empty:
            continue
        frame = _multiclass_prediction_frame(
            weighted_subject_votes,
            "multiclass_weighted_prediction",
            method_name,
            notes,
            "full_dataset",
        )
        prediction_frames.append(frame)
        summaries.append(_multiclass_summary(frame))

    for filter_name, allowed_confidences in available_confidence_filters().items():
        filtered_subject_votes = aggregate_subject_votes_multiclass(
            votes_with_features,
            allowed_confidences=allowed_confidences,
        )
        if filtered_subject_votes.empty:
            continue
        methods = [
            (
                "multiclass_majority_prediction",
                f"High-Confidence Multiclass Majority Vote ({filter_name})",
                f"Five-class plurality using only votes in the '{filter_name}' confidence band.",
            ),
            (
                "multiclass_confidence_weighted_prediction",
                f"High-Confidence Multiclass Confidence-Weighted Vote ({filter_name})",
                f"Five-class confidence-weighted plurality using only votes in the '{filter_name}' confidence band.",
            ),
        ]
        for column, method_name, notes in methods:
            frame = _multiclass_prediction_frame(filtered_subject_votes, column, method_name, notes, "high_confidence_subset")
            prediction_frames.append(frame)
            summaries.append(_multiclass_summary(frame))

    multiclass_method_comparison = pd.DataFrame(summaries)
    multiclass_subject_level_predictions = pd.concat(prediction_frames, ignore_index=True, sort=False) if prediction_frames else pd.DataFrame()
    return {
        "multiclass_method_comparison": multiclass_method_comparison,
        "multiclass_subject_level_predictions": multiclass_subject_level_predictions,
    }

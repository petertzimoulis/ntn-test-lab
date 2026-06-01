from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

MULTICLASS_LABEL_ORDER = [
    "Cascade",
    "Through-Going Track",
    "Starting Track",
    "Stopping Track",
    "Skimming",
]


MAPPING_SCHEMES = {
    "strict": {
        "track": {"Through-Going Track", "Starting Track", "Stopping Track"},
        "cascade": {"Cascade"},
        "skimming": {"Skimming"},
    },
    "broad": {
        "track": {"Through-Going Track", "Starting Track", "Stopping Track", "Skimming"},
        "cascade": {"Cascade"},
        "skimming": {"Skimming"},
    },
    "separate_skimming": {
        "track": {"Through-Going Track", "Starting Track", "Stopping Track"},
        "cascade": {"Cascade"},
        "skimming": {"Skimming"},
    },
}


def available_confidence_filters() -> dict[str, set[str]]:
    return {
        "definitely_only": {"Definitely Confident"},
        "mostly_and_above": {"Definitely Confident", "Mostly Confident"},
        "somewhat_and_above": {
            "Definitely Confident",
            "Mostly Confident",
            "Kind of/Somewhat Confident",
        },
    }


def map_answer_to_binary(answer: str, mapping_name: str) -> str:
    mapping = MAPPING_SCHEMES[mapping_name]
    if answer in mapping["track"]:
        return "Track"
    if answer in mapping["cascade"]:
        return "Cascade"
    if mapping_name == "separate_skimming" and answer in mapping["skimming"]:
        return "Skimming"
    return "Ignored"


def predict_from_scores(track_score: float, cascade_score: float, tie_break: str = "skip") -> str | pd.NA:
    if pd.isna(track_score) or pd.isna(cascade_score):
        return pd.NA
    if track_score > cascade_score:
        return "Track"
    if cascade_score > track_score:
        return "Cascade"
    if tie_break == "track":
        return "Track"
    if tie_break == "cascade":
        return "Cascade"
    return pd.NA


def add_binary_vote_columns(votes_df: pd.DataFrame, mapping_name: str) -> pd.DataFrame:
    df = votes_df.copy()
    df["mapping_type"] = mapping_name
    df["binary_vote"] = df["normalized_answer"].apply(lambda value: map_answer_to_binary(value, mapping_name))
    df["counted_vote"] = df["binary_vote"].isin(["Track", "Cascade"])
    df["is_correct_vote"] = np.where(df["counted_vote"] & df["true_label"].notna(), df["binary_vote"] == df["true_label"], pd.NA)
    return df


def _apply_confidence_filter(votes_df: pd.DataFrame, allowed_confidences: Iterable[str] | None) -> pd.DataFrame:
    if allowed_confidences is None:
        return votes_df.copy()
    allowed = set(allowed_confidences)
    return votes_df[votes_df["confidence"].isin(allowed)].copy()


def aggregate_subject_votes(
    votes_df: pd.DataFrame,
    mapping_name: str,
    allowed_confidences: Iterable[str] | None = None,
    weight_column: str = "unit_weight",
    weighted_tie_break: str = "cascade",
) -> pd.DataFrame:
    filtered = _apply_confidence_filter(votes_df, allowed_confidences)
    working = add_binary_vote_columns(filtered, mapping_name)

    if weight_column not in working.columns:
        raise ValueError(f"Weight column '{weight_column}' was not found in the vote table.")

    grouped_records = []
    for subject_id, group in working.groupby("subject_id", dropna=True):
        counted = group[group["counted_vote"]].copy()

        track_like_counts = {
            "Through-Going Track": int((group["normalized_answer"] == "Through-Going Track").sum()),
            "Starting Track": int((group["normalized_answer"] == "Starting Track").sum()),
            "Stopping Track": int((group["normalized_answer"] == "Stopping Track").sum()),
            "Skimming": int((group["normalized_answer"] == "Skimming").sum()),
        }

        track_votes = int((counted["binary_vote"] == "Track").sum())
        cascade_votes = int((counted["binary_vote"] == "Cascade").sum())
        skimming_votes = int((group["normalized_answer"] == "Skimming").sum())
        ignored_votes = int((~group["counted_vote"]).sum())
        total_votes = track_votes + cascade_votes

        track_score = float(counted.loc[counted["binary_vote"] == "Track", weight_column].sum())
        cascade_score = float(counted.loc[counted["binary_vote"] == "Cascade", weight_column].sum())
        conf_track_score = float(
            counted.loc[counted["binary_vote"] == "Track", "confidence_weight"].sum()
        )
        conf_cascade_score = float(
            counted.loc[counted["binary_vote"] == "Cascade", "confidence_weight"].sum()
        )

        if total_votes > 0:
            track_ratio = track_votes / total_votes
            cascade_ratio = cascade_votes / total_votes
            vote_margin = abs(track_votes - cascade_votes) / total_votes
        else:
            track_ratio = np.nan
            cascade_ratio = np.nan
            vote_margin = np.nan

        track_like_total = sum(track_like_counts.values())
        if track_like_total > 0:
            subtype_array = np.array(list(track_like_counts.values()), dtype=float)
            subtype_probs = subtype_array[subtype_array > 0] / subtype_array.sum()
            track_subtype_entropy = float(-(subtype_probs * np.log2(subtype_probs)).sum())
            max_track_subtype_share = float(subtype_array.max() / subtype_array.sum())
            mean_track_confidence_weight = float(
                group.loc[group["normalized_answer"].isin(track_like_counts.keys()), "confidence_weight"].mean()
            )
        else:
            track_subtype_entropy = np.nan
            max_track_subtype_share = np.nan
            mean_track_confidence_weight = np.nan

        mean_confidence_weight = float(group["confidence_weight"].mean()) if len(group) else np.nan

        majority_prediction = predict_from_scores(track_votes, cascade_votes, tie_break="skip")
        weighted_prediction = predict_from_scores(
            track_score,
            cascade_score,
            tie_break=weighted_tie_break,
        )
        confidence_weighted_prediction = predict_from_scores(
            conf_track_score,
            conf_cascade_score,
            tie_break=weighted_tie_break,
        )

        true_labels = group["true_label"].dropna().unique().tolist()
        true_label = true_labels[0] if true_labels else pd.NA

        grouped_records.append(
            {
                "subject_id": subject_id,
                "true_label": true_label,
                "mapping_type": mapping_name,
                "raw_total_votes": int(len(group)),
                "track_votes": track_votes,
                "cascade_votes": cascade_votes,
                "skimming_votes": skimming_votes,
                "ignored_votes": ignored_votes,
                "total_votes": total_votes,
                "track_ratio": track_ratio,
                "cascade_ratio": cascade_ratio,
                "vote_margin": vote_margin,
                "majority_vote_prediction": majority_prediction,
                "weighted_track_score": track_score,
                "weighted_cascade_score": cascade_score,
                "weighted_prediction": weighted_prediction,
                "confidence_weighted_track_score": conf_track_score,
                "confidence_weighted_cascade_score": conf_cascade_score,
                "confidence_weighted_prediction": confidence_weighted_prediction,
                "through_going_track_votes": track_like_counts["Through-Going Track"],
                "starting_track_votes": track_like_counts["Starting Track"],
                "stopping_track_votes": track_like_counts["Stopping Track"],
                "track_like_total_votes": track_like_total,
                "track_subtype_entropy": track_subtype_entropy,
                "max_track_subtype_share": max_track_subtype_share,
                "mean_confidence_weight": mean_confidence_weight,
                "mean_track_confidence_weight": mean_track_confidence_weight,
            }
        )

    if not grouped_records:
        return pd.DataFrame(
            columns=[
                "subject_id",
                "true_label",
                "mapping_type",
                "raw_total_votes",
                "track_votes",
                "cascade_votes",
                "skimming_votes",
                "ignored_votes",
                "total_votes",
                "track_ratio",
                "cascade_ratio",
                "vote_margin",
                "majority_vote_prediction",
                "weighted_track_score",
                "weighted_cascade_score",
                "weighted_prediction",
                "confidence_weighted_track_score",
                "confidence_weighted_cascade_score",
                "confidence_weighted_prediction",
                "through_going_track_votes",
                "starting_track_votes",
                "stopping_track_votes",
                "track_like_total_votes",
                "track_subtype_entropy",
                "max_track_subtype_share",
                "mean_confidence_weight",
                "mean_track_confidence_weight",
            ]
        )

    return pd.DataFrame(grouped_records).sort_values("subject_id").reset_index(drop=True)


def summarize_skimming_truth(votes_df: pd.DataFrame) -> pd.DataFrame:
    skimming_votes = votes_df[
        (votes_df["normalized_answer"] == "Skimming") & votes_df["true_label"].notna()
    ].copy()
    if skimming_votes.empty:
        return pd.DataFrame(
            columns=[
                "vote_type",
                "true_label",
                "count",
                "fraction",
            ]
        )

    counts = skimming_votes["true_label"].value_counts().rename_axis("true_label").reset_index(name="count")
    counts["vote_type"] = "Skimming"
    counts["fraction"] = counts["count"] / counts["count"].sum()
    return counts.loc[:, ["vote_type", "true_label", "count", "fraction"]]


def aggregate_subject_votes_multiclass(
    votes_df: pd.DataFrame,
    allowed_confidences: Iterable[str] | None = None,
    weight_column: str = "unit_weight",
) -> pd.DataFrame:
    filtered = _apply_confidence_filter(votes_df, allowed_confidences)
    working = filtered[filtered["normalized_answer"].isin(MULTICLASS_LABEL_ORDER)].copy()

    if weight_column not in working.columns:
        raise ValueError(f"Weight column '{weight_column}' was not found in the vote table.")

    grouped_records = []
    for subject_id, group in working.groupby("subject_id", dropna=True):
        count_scores = {label: int((group["normalized_answer"] == label).sum()) for label in MULTICLASS_LABEL_ORDER}
        weight_scores = {
            label: float(group.loc[group["normalized_answer"] == label, weight_column].sum()) for label in MULTICLASS_LABEL_ORDER
        }
        confidence_scores = {
            label: float(group.loc[group["normalized_answer"] == label, "confidence_weight"].sum())
            for label in MULTICLASS_LABEL_ORDER
        }

        raw_total_votes = int(len(group))

        def _argmax_label(score_map: dict[str, float | int]) -> str | pd.NA:
            if not score_map:
                return pd.NA
            max_value = max(score_map.values())
            if max_value <= 0:
                return pd.NA
            winners = [label for label, value in score_map.items() if value == max_value]
            return winners[0] if len(winners) == 1 else pd.NA

        majority_prediction = _argmax_label(count_scores)
        weighted_prediction = _argmax_label(weight_scores)
        confidence_weighted_prediction = _argmax_label(confidence_scores)

        true_labels = group["true_multiclass_label"].dropna().unique().tolist()
        true_multiclass_label = true_labels[0] if true_labels else pd.NA

        row = {
            "subject_id": subject_id,
            "true_multiclass_label": true_multiclass_label,
            "raw_total_votes": raw_total_votes,
            "multiclass_majority_prediction": majority_prediction,
            "multiclass_weighted_prediction": weighted_prediction,
            "multiclass_confidence_weighted_prediction": confidence_weighted_prediction,
        }
        for label in MULTICLASS_LABEL_ORDER:
            slug = label.lower().replace(" ", "_").replace("-", "_")
            row[f"{slug}_votes"] = count_scores[label]
            row[f"{slug}_weighted_score"] = weight_scores[label]
            row[f"{slug}_confidence_weighted_score"] = confidence_scores[label]
        grouped_records.append(row)

    if not grouped_records:
        return pd.DataFrame(
            columns=[
                "subject_id",
                "true_multiclass_label",
                "raw_total_votes",
                "multiclass_majority_prediction",
                "multiclass_weighted_prediction",
                "multiclass_confidence_weighted_prediction",
            ]
        )

    return pd.DataFrame(grouped_records).sort_values("subject_id").reset_index(drop=True)

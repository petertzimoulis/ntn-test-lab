from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from .plots import slugify


TEST_COLUMNS = [
    "method_name",
    "method_family",
    "mapping_type",
    "threshold",
    "subset_group",
    "count_unit",
    "matrix_count_basis",
    "notes",
    "TP",
    "FP",
    "FN",
    "TN",
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "f1",
    "track_recall",
    "cascade_recall",
    "subjects_counted",
    "subjects_skipped",
    "classification_depth",
    "eligible_subjects",
    "raw_classification_cap_per_video",
]


@dataclass
class CatalogBundle:
    catalog: pd.DataFrame
    predictions: pd.DataFrame
    raw_tables: dict[str, pd.DataFrame]
    context_tables: dict[str, pd.DataFrame]


def build_catalog_files(summary_dir: Path) -> dict[str, Path]:
    return {
        "method_comparison": summary_dir / "method_comparison.csv",
        "threshold_results": summary_dir / "threshold_results.csv",
        "summary_matrix_selection": summary_dir / "summary_matrix_selection.csv",
        "gold_medal_summary": summary_dir / "gold_medal_summary_matrix_selection.csv",
        "gold_medal_literature_summary": summary_dir / "gold_medal_literature_summary_matrix_selection.csv",
        "classification_depth_summary": summary_dir / "classification_depth_summary_matrix_selection.csv",
        "classification_depth_results": summary_dir / "classification_depth_results.csv",
        "multiclass_method_comparison": summary_dir / "multiclass_method_comparison.csv",
        "recommended_test_shortlist": summary_dir / "recommended_test_shortlist.csv",
    }


def build_prediction_files(summary_dir: Path) -> dict[str, Path]:
    return {
        "subject_level_predictions": summary_dir / "subject_level_predictions.csv",
        "classification_depth_predictions": summary_dir / "classification_depth_predictions.csv",
        "meta_subject_level_predictions": summary_dir / "meta_subject_level_predictions.csv",
    }


def build_raw_table_files(summary_dir: Path, processed_dir: Path) -> dict[str, Path]:
    return {
        "method_comparison": summary_dir / "method_comparison.csv",
        "threshold_results": summary_dir / "threshold_results.csv",
        "recommended_test_shortlist": summary_dir / "recommended_test_shortlist.csv",
        "confidence_results": summary_dir / "confidence_results.csv",
        "summary_matrix_selection": summary_dir / "summary_matrix_selection.csv",
        "gold_medal_genuine_user_scores": summary_dir / "gold_medal_genuine_user_scores.csv",
        "gold_medal_literature_diagnostics": summary_dir / "gold_medal_literature_diagnostics.csv",
        "classification_depth_results": summary_dir / "classification_depth_results.csv",
        "subject_vote_table": processed_dir / "subject_vote_table.csv",
        "behavior_flagged_votes": processed_dir / "behavior_flagged_votes.csv",
        "votes_with_truth": processed_dir / "votes_with_truth.csv",
    }


def extract_user_z(value: str) -> float | None:
    if not isinstance(value, str):
        return None
    match = re.search(r"user-z<=([0-9.]+)", value)
    if not match:
        return None
    return float(match.group(1))


def normalize_columns(df: pd.DataFrame, source_name: str) -> pd.DataFrame:
    normalized = df.copy()
    for column in TEST_COLUMNS:
        if column not in normalized.columns:
            normalized[column] = np.nan
    if "f1" not in df.columns and "macro_f1" in df.columns:
        normalized["f1"] = normalized["macro_f1"]
    if "precision" not in df.columns and "macro_precision" in df.columns:
        normalized["precision"] = normalized["macro_precision"]
    if "recall" not in df.columns and "macro_recall" in df.columns:
        normalized["recall"] = normalized["macro_recall"]
    if "method_family" not in df.columns:
        normalized["method_family"] = source_name.replace("_", " ").title()
    if "coverage" not in normalized.columns:
        counted = pd.to_numeric(normalized["subjects_counted"], errors="coerce")
        skipped = pd.to_numeric(normalized["subjects_skipped"], errors="coerce")
        total = counted + skipped
        normalized["coverage"] = np.where(total > 0, counted / total, np.nan)
    return normalized


def build_row_key(row: pd.Series) -> str:
    threshold = "default" if pd.isna(row.get("threshold")) else f"{float(row['threshold']):.2f}"
    depth = "none" if pd.isna(row.get("classification_depth")) else str(int(float(row["classification_depth"])))
    return " | ".join(
        [
            str(row.get("method_name", "")),
            str(row.get("mapping_type", "")),
            str(row.get("subset_group", "")),
            str(row.get("count_unit", "")),
            threshold,
            depth,
        ]
    )


def build_variant_label(row: pd.Series) -> str:
    bits = [str(row.get("method_name", "Unknown"))]
    if pd.notna(row.get("mapping_type")):
        bits.append(f"map={row['mapping_type']}")
    if pd.notna(row.get("threshold")):
        bits.append(f"thr={float(row['threshold']):.2f}")
    if pd.notna(row.get("classification_depth")):
        bits.append(f"depth={int(float(row['classification_depth']))}")
    if pd.notna(row.get("user_z_threshold")):
        bits.append(f"z={float(row['user_z_threshold']):.1f}")
    if pd.notna(row.get("subset_group")):
        bits.append(str(row["subset_group"]).replace("_", " "))
    bits.append(f"src={row['source_table']}")
    return " | ".join(bits)


def build_confusion_index(confusion_dir: Path) -> dict[str, str]:
    index: dict[str, str] = {}
    for image_path in confusion_dir.rglob("*.png"):
        index.setdefault(image_path.name, str(image_path))
    return index


def expected_confusion_filename(row: pd.Series) -> str:
    threshold_text = "default" if pd.isna(row.get("threshold")) else f"thr_{float(row['threshold']):.2f}"
    suffix = "__5x5.png" if str(row.get("mapping_type")) == "5_class" else ".png"
    return (
        f"{slugify(str(row['method_name']))}__"
        f"{slugify(str(row.get('mapping_type', 'all')))}__"
        f"{slugify(str(row.get('subset_group', 'all')))}__"
        f"{slugify(threshold_text)}{suffix}"
    )


def read_csv_if_available(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except EmptyDataError:
        return None


def load_catalog(summary_dir: Path, processed_dir: Path, confusion_dir: Path) -> CatalogBundle:
    confusion_index = build_confusion_index(confusion_dir)
    catalog_files = build_catalog_files(summary_dir)
    prediction_files = build_prediction_files(summary_dir)
    raw_table_files = build_raw_table_files(summary_dir, processed_dir)

    catalog_frames: list[pd.DataFrame] = []
    for source_name, path in catalog_files.items():
        frame = read_csv_if_available(path)
        if frame is None:
            continue
        frame = normalize_columns(frame, source_name)
        frame["source_table"] = source_name
        frame["user_z_threshold"] = frame["method_name"].apply(extract_user_z)
        frame["comparison_key"] = frame.apply(build_row_key, axis=1)
        frame["variant_label"] = frame.apply(build_variant_label, axis=1)
        frame["confusion_matrix_path"] = frame.apply(
            lambda row: confusion_index.get(expected_confusion_filename(row), ""),
            axis=1,
        )
        catalog_frames.append(frame)

    if catalog_frames:
        catalog = pd.concat(catalog_frames, ignore_index=True, sort=False)
        catalog["catalog_row_id"] = np.arange(len(catalog))
        catalog["variant_handle"] = catalog["variant_label"] + " | id=" + catalog["catalog_row_id"].astype(str)
    else:
        catalog = pd.DataFrame(
            columns=TEST_COLUMNS
            + [
                "source_table",
                "comparison_key",
                "variant_label",
                "confusion_matrix_path",
                "catalog_row_id",
                "variant_handle",
                "coverage",
                "user_z_threshold",
            ]
        )

    prediction_frames: list[pd.DataFrame] = []
    for source_name, path in prediction_files.items():
        frame = read_csv_if_available(path)
        if frame is None:
            continue
        if "classification_depth" not in frame.columns:
            frame["classification_depth"] = np.nan
        frame["prediction_source"] = source_name
        frame["comparison_key"] = frame.apply(build_row_key, axis=1)
        frame["user_z_threshold"] = frame["method_name"].apply(extract_user_z)
        prediction_frames.append(frame)

    if prediction_frames:
        predictions = pd.concat(prediction_frames, ignore_index=True, sort=False)
    else:
        predictions = pd.DataFrame(
            columns=[
                "comparison_key",
                "method_name",
                "method_family",
                "mapping_type",
                "subset_group",
                "count_unit",
                "threshold",
                "classification_depth",
                "prediction",
                "notes",
                "user_z_threshold",
            ]
        )

    raw_tables: dict[str, pd.DataFrame] = {}
    for name, path in raw_table_files.items():
        frame = read_csv_if_available(path)
        if frame is not None:
            raw_tables[name] = frame

    subject_vote_table = raw_tables.get("subject_vote_table", pd.DataFrame()).copy()
    if not subject_vote_table.empty:
        vote_context = subject_vote_table[subject_vote_table["table_type"].eq("full_votes")].copy()
        keep_columns = [
            "subject_id",
            "mapping_type",
            "true_label",
            "track_ratio",
            "vote_margin",
            "raw_total_votes",
            "track_votes",
            "cascade_votes",
            "skimming_votes",
            "mean_confidence_weight",
            "majority_vote_prediction",
            "confidence_weighted_prediction",
        ]
        vote_context = vote_context[[column for column in keep_columns if column in vote_context.columns]]
    else:
        vote_context = pd.DataFrame()

    return CatalogBundle(
        catalog=catalog,
        predictions=predictions,
        raw_tables=raw_tables,
        context_tables={"vote_context": vote_context},
    )

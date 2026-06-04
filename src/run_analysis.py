from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .aggregate_votes import summarize_skimming_truth
from .classification_depth_analysis import (
    build_classification_depth_summary_rows,
    run_classification_depth_suite,
)
from .christy_summary import build_christy_summary_rows
from .dataset_workspaces import (
    DatasetWorkspace,
    built_in_dataset_workspaces,
    ensure_workspace_dirs,
    make_custom_workspace,
)
from .load_data import (
    choose_truth_labels,
    discover_input_files,
    has_preaggregated_vote_summary_table,
    load_input_mapping_config,
    load_input_tables,
    merge_votes_with_truth,
    prepare_preaggregated_vote_summary,
    select_analysis_scope,
)
from .matrix_selection import (
    build_gold_medal_literature_summary_rows,
    build_top_matrix_rows,
)
from .meta_analysis import run_meta_analysis
from .metrics import rank_methods
from .parse_annotations import prepare_classification_frame
from .plots import (
    plot_confidence_level_accuracy,
    plot_method_comparison,
    plot_threshold_curve,
    plot_track_ratio_distribution,
    plot_vote_margin_vs_accuracy,
    save_confusion_matrix,
    save_multiclass_confusion_matrix,
    slugify,
)
from .voting_methods import run_all_methods, run_multiclass_methods, run_summary_export_methods


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the neutrino crowdsourced-vote analysis.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="Project root containing data/, outputs/, and src/.",
    )
    parser.add_argument(
        "--dataset",
        choices=["2.0", "3.0"],
        default="2.0",
        help="Named dataset workspace to analyze when --raw-dir is not provided.",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=None,
        help="Optional custom raw-data folder. Overrides the named dataset selection.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Optional label for a custom --raw-dir workspace.",
    )
    parser.add_argument(
        "--workflow-id",
        type=int,
        default=None,
        help="Optional workflow ID override for mixed raw-classification exports.",
    )
    parser.add_argument(
        "--subject-set-id",
        type=int,
        default=None,
        help="Optional subject-set ID override for focusing on one slice of a larger subjects export.",
    )
    return parser


def ensure_output_directories(workspace: DatasetWorkspace) -> dict[str, Path]:
    ensure_workspace_dirs(workspace)
    directories = {
        "data_raw": workspace.raw_dir,
        "data_processed": workspace.processed_dir,
        "outputs_root": workspace.outputs_root,
        "confusion_matrices": workspace.outputs_root / "confusion_matrices",
        "classification_depth_matrices": workspace.outputs_root / "confusion_matrices" / "classification_depth_suite",
        "multiclass_confusion_matrices": workspace.outputs_root / "confusion_matrices" / "five_class_matrices",
        "summary_matrices": workspace.outputs_root / "confusion_matrices" / "summary_matrices",
        "top_10_matrices": workspace.outputs_root / "confusion_matrices" / "top_10_matrices",
        "summary_tables": workspace.outputs_root / "summary_tables",
        "figures": workspace.outputs_root / "figures",
    }
    for path in directories.values():
        path.mkdir(parents=True, exist_ok=True)
    return directories


def save_tables(results: dict[str, pd.DataFrame], directories: dict[str, Path]) -> None:
    results["method_comparison"].to_csv(
        directories["summary_tables"] / "method_comparison.csv",
        index=False,
    )
    results["subject_level_predictions"].to_csv(
        directories["summary_tables"] / "subject_level_predictions.csv",
        index=False,
    )
    results["user_reliability_scores"].to_csv(
        directories["summary_tables"] / "user_reliability_scores.csv",
        index=False,
    )
    results["threshold_results"].to_csv(
        directories["summary_tables"] / "threshold_results.csv",
        index=False,
    )
    results["confidence_results"].to_csv(
        directories["summary_tables"] / "confidence_results.csv",
        index=False,
    )
    results["bin_results"].to_csv(
        directories["summary_tables"] / "bin_results.csv",
        index=False,
    )
    results["subject_vote_table"].to_csv(
        directories["data_processed"] / "subject_vote_table.csv",
        index=False,
    )
    results["behavior_flagged_votes"].to_csv(
        directories["data_processed"] / "behavior_flagged_votes.csv",
        index=False,
    )
    if "meta_method_comparison" in results:
        results["meta_method_comparison"].to_csv(
            directories["summary_tables"] / "meta_method_comparison.csv",
            index=False,
        )
    if "meta_subject_level_predictions" in results:
        results["meta_subject_level_predictions"].to_csv(
            directories["summary_tables"] / "meta_subject_level_predictions.csv",
            index=False,
        )
    if "meta_selected_method_weights" in results:
        results["meta_selected_method_weights"].to_csv(
            directories["summary_tables"] / "meta_selected_method_weights.csv",
            index=False,
        )
    if "meta_consensus_threshold_results" in results:
        results["meta_consensus_threshold_results"].to_csv(
            directories["summary_tables"] / "meta_consensus_threshold_results.csv",
            index=False,
        )
    if "summary_matrix_rows" in results:
        results["summary_matrix_rows"].to_csv(
            directories["summary_tables"] / "summary_matrix_selection.csv",
            index=False,
        )
    if "coverage_first_ranked_methods" in results:
        results["coverage_first_ranked_methods"].to_csv(
            directories["summary_tables"] / "coverage_first_ranked_methods.csv",
            index=False,
        )
    if "coverage_first_top_10_to_50_selected_methods" in results:
        results["coverage_first_top_10_to_50_selected_methods"].to_csv(
            directories["summary_tables"] / "coverage_first_top_10_to_50_selected_methods.csv",
            index=False,
        )
    if "coverage_first_top_10_to_50_threshold_results" in results:
        results["coverage_first_top_10_to_50_threshold_results"].to_csv(
            directories["summary_tables"] / "coverage_first_top_10_to_50_threshold_results.csv",
            index=False,
        )
    if "coverage_first_top_10_to_50_predictions" in results:
        results["coverage_first_top_10_to_50_predictions"].to_csv(
            directories["summary_tables"] / "coverage_first_top_10_to_50_predictions.csv",
            index=False,
        )
    if "classification_depth_summary_rows" in results:
        results["classification_depth_summary_rows"].to_csv(
            directories["summary_tables"] / "classification_depth_summary_matrix_selection.csv",
            index=False,
        )
    if "christy_summary_rows" in results:
        results["christy_summary_rows"].to_csv(
            directories["summary_tables"] / "gold_medal_summary_matrix_selection.csv",
            index=False,
        )
    if "gold_medal_literature_summary_rows" in results:
        results["gold_medal_literature_summary_rows"].to_csv(
            directories["summary_tables"] / "gold_medal_literature_summary_matrix_selection.csv",
            index=False,
        )
    if "multiclass_method_comparison" in results:
        results["multiclass_method_comparison"].to_csv(
            directories["summary_tables"] / "multiclass_method_comparison.csv",
            index=False,
        )
    if "multiclass_subject_level_predictions" in results:
        results["multiclass_subject_level_predictions"].to_csv(
            directories["summary_tables"] / "multiclass_subject_level_predictions.csv",
            index=False,
        )
    if "classification_depth_results" in results:
        results["classification_depth_results"].to_csv(
            directories["summary_tables"] / "classification_depth_results.csv",
            index=False,
        )
    if "classification_depth_predictions" in results:
        results["classification_depth_predictions"].to_csv(
            directories["summary_tables"] / "classification_depth_predictions.csv",
            index=False,
        )
    if "classification_depth_coverage" in results:
        results["classification_depth_coverage"].to_csv(
            directories["summary_tables"] / "classification_depth_coverage.csv",
            index=False,
        )
    if "all_videos_test_matrix" in results:
        results["all_videos_test_matrix"].to_csv(
            directories["summary_tables"] / "all_videos_test_matrix.csv",
            index=False,
        )
    if "all_videos_test_matrix_columns" in results:
        results["all_videos_test_matrix_columns"].to_csv(
            directories["summary_tables"] / "all_videos_test_matrix_columns.csv",
            index=False,
        )
    if "christy_genuine_user_scores" in results:
        results["christy_genuine_user_scores"].to_csv(
            directories["summary_tables"] / "gold_medal_genuine_user_scores.csv",
            index=False,
        )
    if "gold_medal_literature_diagnostics" in results:
        results["gold_medal_literature_diagnostics"].to_csv(
            directories["summary_tables"] / "gold_medal_literature_diagnostics.csv",
            index=False,
        )
    if "top_matrix_rows" in results:
        results["top_matrix_rows"].to_csv(
            directories["summary_tables"] / "top_10_matrix_selection.csv",
            index=False,
        )


def save_processed_inputs(
    parsed_votes: pd.DataFrame,
    votes_with_truth: pd.DataFrame,
    truth_labels: pd.DataFrame,
    skimming_summary: pd.DataFrame,
    scope_info: dict[str, int | None],
    directories: dict[str, Path],
) -> None:
    parsed_votes.to_csv(directories["data_processed"] / "parsed_classifications.csv", index=False)
    votes_with_truth.to_csv(directories["data_processed"] / "votes_with_truth.csv", index=False)
    truth_labels.to_csv(directories["data_processed"] / "truth_labels.csv", index=False)
    skimming_summary.to_csv(directories["data_processed"] / "skimming_truth_summary.csv", index=False)
    pd.DataFrame([scope_info]).to_csv(directories["data_processed"] / "analysis_scope.csv", index=False)


def save_plots(results: dict[str, pd.DataFrame], directories: dict[str, Path]) -> None:
    for png_file in directories["confusion_matrices"].glob("*.png"):
        png_file.unlink(missing_ok=True)
    for png_file in directories["classification_depth_matrices"].glob("*.png"):
        png_file.unlink(missing_ok=True)
    for png_file in directories["multiclass_confusion_matrices"].glob("*.png"):
        png_file.unlink(missing_ok=True)
    for png_file in directories["summary_matrices"].glob("*.png"):
        png_file.unlink(missing_ok=True)
    for png_file in directories["top_10_matrices"].glob("*.png"):
        png_file.unlink(missing_ok=True)

    for _, row in results["method_comparison"].iterrows():
        if row["subjects_counted"] > 0:
            save_confusion_matrix(row, directories["confusion_matrices"])
    if "meta_method_comparison" in results:
        for _, row in results["meta_method_comparison"].iterrows():
            if row["subjects_counted"] > 0:
                save_confusion_matrix(row, directories["confusion_matrices"])
    if "summary_matrix_rows" in results:
        for _, row in results["summary_matrix_rows"].iterrows():
            if row["subjects_counted"] > 0:
                save_confusion_matrix(row, directories["summary_matrices"])
    if "top_matrix_rows" in results:
        for _, row in results["top_matrix_rows"].iterrows():
            if row["subjects_counted"] > 0:
                save_confusion_matrix(row, directories["top_10_matrices"])
    if "classification_depth_results" in results:
        for _, row in results["classification_depth_results"].iterrows():
            if row["subjects_counted"] > 0:
                save_confusion_matrix(row, directories["classification_depth_matrices"])
    if "multiclass_method_comparison" in results:
        for _, row in results["multiclass_method_comparison"].iterrows():
            if row["subjects_counted"] > 0:
                save_multiclass_confusion_matrix(row, directories["multiclass_confusion_matrices"])

    plot_method_comparison(
        results["method_comparison"],
        directories["figures"] / "method_comparison.png",
    )
    plot_threshold_curve(
        results["threshold_results"],
        directories["figures"] / "threshold_curve.png",
    )
    plot_confidence_level_accuracy(
        results["confidence_results"],
        directories["figures"] / "confidence_level_accuracy.png",
    )

    strict_subject_votes = results["subject_vote_table"]
    strict_subject_votes = strict_subject_votes[
        (strict_subject_votes["mapping_type"] == "strict")
        & (strict_subject_votes["table_type"] == "full_votes")
    ].copy()
    plot_track_ratio_distribution(
        strict_subject_votes,
        directories["figures"] / "track_ratio_distribution.png",
    )
    plot_vote_margin_vs_accuracy(
        results["bin_results"],
        directories["figures"] / "vote_margin_vs_accuracy.png",
    )


def _print_section(title: str, summary_df: pd.DataFrame) -> None:
    print(title)
    for rank, row in enumerate(summary_df.head(8).itertuples(), start=1):
        threshold_text = "" if pd.isna(row.threshold) else f" @ {row.threshold:.2f}"
        matrix_basis = getattr(row, "matrix_count_basis", "subjects")
        counted_label = "video-vote weight" if matrix_basis == "video_votes" else "counted items"
        print(
            f"{rank}. {row.method_name} [{row.mapping_type}]{threshold_text}: "
            f"{row.accuracy:.1%} accuracy, {row.subjects_counted}/{row.subjects_counted + row.subjects_skipped} {counted_label}"
        )
    print()


def _threshold_label(value: float | None) -> str:
    if pd.isna(value):
        return "default"
    return f"{float(value):.2f}"


def _classification_depth_window(raw_total_votes: int | float | None) -> str:
    if pd.isna(raw_total_votes):
        return ""
    votes = int(raw_total_votes)
    if votes <= 3:
        return "early_1_to_3"
    if 5 <= votes <= 8:
        return "mid_5_to_8"
    if votes >= 10:
        return "deep_10_plus"
    return "between_windows"


def build_all_videos_test_matrix(
    votes_with_truth: pd.DataFrame,
    subject_vote_table: pd.DataFrame,
    subject_level_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    votes = votes_with_truth.copy()
    if not votes.empty:
        sort_columns = [column for column in ["subject_id", "created_at", "classification_id"] if column in votes.columns]
        votes = votes.sort_values(sort_columns, na_position="last").copy()
    subject_metadata_rows: list[dict[str, object]] = []
    broad_votes = subject_vote_table[
        (subject_vote_table["mapping_type"] == "broad")
        & (subject_vote_table["table_type"] == "full_votes")
    ].copy()
    broad_vote_counts = broad_votes.set_index("subject_id")["raw_total_votes"].to_dict()

    if not votes.empty:
        for subject_id, group in votes.groupby("subject_id", sort=True):
            first = group.iloc[0]
            filename = pd.NA
            run = pd.NA
            event = pd.NA
            subject_data = first.get("subject_data")
            if isinstance(subject_data, str) and subject_data.strip():
                try:
                    parsed = json.loads(subject_data)
                    entry = parsed.get(str(int(subject_id))) or parsed.get(str(subject_id)) or {}
                    filename = entry.get("Filename", pd.NA)
                    run = entry.get("Run", pd.NA)
                    event = entry.get("Event", pd.NA)
                except (ValueError, TypeError, json.JSONDecodeError):
                    pass

            true_labels = group["true_label"].dropna().unique().tolist()
            true_label = true_labels[0] if true_labels else pd.NA
            raw_total_votes = broad_vote_counts.get(subject_id, pd.NA)
            subject_metadata_rows.append(
                {
                    "subject_id": subject_id,
                    "filename": filename,
                    "run": run,
                    "event": event,
                    "true_label": true_label,
                    "has_truth_label": pd.notna(true_label),
                    "raw_total_votes": raw_total_votes,
                    "classification_depth_window": _classification_depth_window(raw_total_votes),
                }
            )
    elif not broad_votes.empty:
        for row in broad_votes.itertuples():
            subject_metadata_rows.append(
                {
                    "subject_id": row.subject_id,
                    "filename": getattr(row, "Video", pd.NA),
                    "run": pd.NA,
                    "event": getattr(row, "Event_ID", pd.NA) if hasattr(row, "Event_ID") else pd.NA,
                    "true_label": getattr(row, "true_label", pd.NA),
                    "has_truth_label": pd.notna(getattr(row, "true_label", pd.NA)),
                    "raw_total_votes": getattr(row, "raw_total_votes", pd.NA),
                    "classification_depth_window": _classification_depth_window(getattr(row, "raw_total_votes", pd.NA)),
                }
            )

    metadata = pd.DataFrame(subject_metadata_rows).sort_values("subject_id").reset_index(drop=True)

    subject_predictions = subject_level_predictions[
        subject_level_predictions["count_unit"] == "subject"
    ].copy()
    subject_predictions["prediction_column"] = subject_predictions.apply(
        lambda row: (
            f"pred__{slugify(row['method_name'])}"
            f"__{slugify(str(row['mapping_type']))}"
            f"__{slugify(str(row['subset_group']))}"
            f"__thr_{slugify(_threshold_label(row['threshold']))}"
        ),
        axis=1,
    )
    column_map = (
        subject_predictions.loc[
            :,
            [
                "prediction_column",
                "method_name",
                "method_family",
                "mapping_type",
                "subset_group",
                "threshold",
                "notes",
            ],
        ]
        .drop_duplicates()
        .sort_values(["mapping_type", "subset_group", "method_name", "threshold"], na_position="last")
        .reset_index(drop=True)
    )
    prediction_matrix = (
        subject_predictions.pivot_table(
            index="subject_id",
            columns="prediction_column",
            values="prediction",
            aggfunc="first",
        )
        .reset_index()
    )
    prediction_matrix.columns.name = None
    all_videos_matrix = metadata.merge(prediction_matrix, on="subject_id", how="left")
    return all_videos_matrix, column_map


def print_ranked_summary(
    parsed_votes: pd.DataFrame,
    votes_with_truth: pd.DataFrame,
    method_comparison: pd.DataFrame,
    scope_info: dict[str, int | None],
    meta_method_comparison: pd.DataFrame | None = None,
) -> None:
    subject_count = votes_with_truth["subject_id"].nunique()
    matched_subject_count = votes_with_truth.loc[votes_with_truth["has_truth_label"], "subject_id"].nunique()

    print(f"Loaded {len(parsed_votes)} classifications across {subject_count} subjects.")
    if scope_info.get("workflow_id") is not None:
        print(f"Selected workflow_id={scope_info['workflow_id']}.")
    if scope_info.get("subject_set_id") is not None:
        print(f"Selected subject_set_id={scope_info['subject_set_id']}.")
    print(f"Matched truth labels for {matched_subject_count} subjects.")
    print()

    full_dataset = rank_methods(method_comparison[method_comparison["subset_group"] == "full_dataset"])
    filtered_dataset = rank_methods(method_comparison[method_comparison["subset_group"] == "filtered_dataset"])
    high_confidence = rank_methods(method_comparison[method_comparison["subset_group"] == "high_confidence_subset"])

    _print_section("Best full-dataset methods by accuracy:", full_dataset)
    _print_section("Best quality-filtered methods by accuracy:", filtered_dataset)
    _print_section("Best high-confidence subset methods by accuracy:", high_confidence)
    if meta_method_comparison is not None and not meta_method_comparison.empty:
        print("Meta confusion matrices:")
        for row in meta_method_comparison.itertuples():
            threshold_text = "" if pd.isna(row.threshold) else f" @ {row.threshold:.2f}"
            denominator = row.subjects_counted + row.subjects_skipped
            if getattr(row, "matrix_count_basis", "") == "video_votes":
                unit_label = "video-vote weight"
            else:
                unit_label = "predictions" if row.count_unit == "subject_prediction" else "subjects"
            print(
                f"- {row.method_name}{threshold_text}: {row.accuracy:.1%} accuracy, "
                f"{row.subjects_counted}/{denominator} {unit_label} counted"
            )
        print()


def resolve_workspace(
    project_root: Path,
    dataset_label: str,
    raw_dir: Path | None = None,
    dataset_name: str | None = None,
) -> DatasetWorkspace:
    if raw_dir is not None:
        return make_custom_workspace(project_root, raw_dir=raw_dir, dataset_name=dataset_name)

    built_ins = built_in_dataset_workspaces(project_root)
    key_map = {"2.0": "dataset_2_0", "3.0": "dataset_3_0"}
    return built_ins[key_map[dataset_label]]


def run_analysis_for_workspace(
    workspace: DatasetWorkspace,
    workflow_id: int | None = None,
    subject_set_id: int | None = None,
) -> dict[str, object]:
    directories = ensure_output_directories(workspace)

    mapping_config = load_input_mapping_config(directories["data_raw"])
    files = discover_input_files(directories["data_raw"])
    tables = load_input_tables(files)

    summary_table_mode = (
        tables.get("classifications") is not None
        and has_preaggregated_vote_summary_table(tables.get("classifications"))
        and "annotations" not in tables["classifications"].columns
    )

    if summary_table_mode:
        parsed_votes = pd.DataFrame(
            columns=[
                "classification_id",
                "subject_id",
                "subject_ids",
                "normalized_answer",
                "confidence",
                "created_at",
                "annotations",
                "metadata",
                "unit_weight",
            ]
        )
        summary_subject_votes = prepare_preaggregated_vote_summary(
            tables["classifications"],
            truth_df=tables["truth"],
            truth_label_column=mapping_config.truth_label_column,
            truth_subject_id_column=mapping_config.truth_subject_id_column,
            truth_track_value=mapping_config.truth_track_value,
            truth_cascade_value=mapping_config.truth_cascade_value,
            summary_track_votes_column=mapping_config.summary_track_votes_column,
            summary_cascade_votes_column=mapping_config.summary_cascade_votes_column,
            summary_track_ratio_column=mapping_config.summary_track_ratio_column,
        )
        truth_labels = summary_subject_votes.loc[
            :,
            [column for column in ["subject_id", "interaction_type", "true_label", "true_multiclass_label"] if column in summary_subject_votes.columns],
        ].drop_duplicates("subject_id")
        votes_with_truth = summary_subject_votes.copy()
        if "created_at" not in votes_with_truth.columns:
            votes_with_truth["created_at"] = pd.NaT
        if "classification_id" not in votes_with_truth.columns:
            votes_with_truth["classification_id"] = pd.NA
        if "normalized_answer" not in votes_with_truth.columns:
            votes_with_truth["normalized_answer"] = pd.NA
        if "subject_data" not in votes_with_truth.columns:
            votes_with_truth["subject_data"] = pd.NA
        skimming_summary = pd.DataFrame(columns=["vote_type", "true_label", "count", "fraction"])
        scope_info = {
            "workflow_id": None,
            "subject_set_id": None,
            "classification_rows": None,
            "subject_rows": int(len(summary_subject_votes)),
        }
        results = run_summary_export_methods(summary_subject_votes)
        results.update(
            run_meta_analysis(
                method_comparison=results["method_comparison"],
                subject_level_predictions=results["subject_level_predictions"],
                top_n=20,
            )
        )
        results["classification_depth_summary_rows"] = pd.DataFrame()
        results["christy_summary_rows"] = pd.DataFrame()
        results["gold_medal_literature_summary_rows"] = pd.DataFrame()
        all_videos_matrix, all_videos_column_map = build_all_videos_test_matrix(
            votes_with_truth=votes_with_truth,
            subject_vote_table=results["subject_vote_table"],
            subject_level_predictions=results["subject_level_predictions"],
        )
        results["all_videos_test_matrix"] = all_videos_matrix
        results["all_videos_test_matrix_columns"] = all_videos_column_map
        results["top_matrix_rows"] = build_top_matrix_rows(
            results["method_comparison"],
            results.get("meta_method_comparison", pd.DataFrame()),
            top_n=10,
        )
        save_processed_inputs(parsed_votes, votes_with_truth, truth_labels, skimming_summary, scope_info, directories)
        save_tables(results, directories)
        save_plots(results, directories)
        return {
            "parsed_votes": parsed_votes,
            "votes_with_truth": votes_with_truth,
            "truth_labels": truth_labels,
            "results": results,
            "scope_info": scope_info,
            "directories": directories,
            "workspace": workspace,
        }

    scoped_classifications, scoped_subjects, scope_info = select_analysis_scope(
        classifications_df=tables["classifications"],
        subjects_df=tables["subjects"],
        workflows_df=tables["workflows"],
        workflow_id=workflow_id,
        subject_set_id=subject_set_id,
    )

    parsed_votes = prepare_classification_frame(
        scoped_classifications,
        annotations_column=mapping_config.classification_annotations_column,
        subject_ids_column=mapping_config.classification_subject_ids_column,
    )
    truth_labels = choose_truth_labels(
        primary_truth_df=tables["truth"],
        parsed_votes_df=parsed_votes,
        subjects_df=scoped_subjects,
        prepared_subject_table_df=tables["prepared_subject_table"],
        truth_label_column=mapping_config.truth_label_column,
        truth_subject_id_column=mapping_config.truth_subject_id_column,
        truth_track_value=mapping_config.truth_track_value,
        truth_cascade_value=mapping_config.truth_cascade_value,
    )
    votes_with_truth = merge_votes_with_truth(parsed_votes, truth_labels)
    skimming_summary = summarize_skimming_truth(votes_with_truth)

    results = run_all_methods(votes_with_truth)
    results.update(run_multiclass_methods(results["behavior_flagged_votes"]))
    results.update(run_classification_depth_suite(results["behavior_flagged_votes"]))
    results.update(
        run_meta_analysis(
            method_comparison=results["method_comparison"],
            subject_level_predictions=results["subject_level_predictions"],
            top_n=20,
        )
    )
    depth_summary_rows = build_classification_depth_summary_rows(results["classification_depth_results"])
    results["classification_depth_summary_rows"] = depth_summary_rows
    christy_summary_rows = build_christy_summary_rows(results["method_comparison"])
    results["christy_summary_rows"] = christy_summary_rows
    gold_medal_literature_summary_rows = build_gold_medal_literature_summary_rows(results["method_comparison"])
    results["gold_medal_literature_summary_rows"] = gold_medal_literature_summary_rows
    all_videos_matrix, all_videos_column_map = build_all_videos_test_matrix(
        votes_with_truth=results["behavior_flagged_votes"],
        subject_vote_table=results["subject_vote_table"],
        subject_level_predictions=results["subject_level_predictions"],
    )
    results["all_videos_test_matrix"] = all_videos_matrix
    results["all_videos_test_matrix_columns"] = all_videos_column_map
    if "summary_matrix_rows" in results and not depth_summary_rows.empty:
        results["summary_matrix_rows"] = pd.concat(
            [results["summary_matrix_rows"], depth_summary_rows],
            ignore_index=True,
            sort=False,
        )
    if "summary_matrix_rows" in results and not christy_summary_rows.empty:
        results["summary_matrix_rows"] = pd.concat(
            [results["summary_matrix_rows"], christy_summary_rows],
            ignore_index=True,
            sort=False,
        )
    if "summary_matrix_rows" in results and not gold_medal_literature_summary_rows.empty:
        results["summary_matrix_rows"] = pd.concat(
            [results["summary_matrix_rows"], gold_medal_literature_summary_rows],
            ignore_index=True,
            sort=False,
        )
    results["top_matrix_rows"] = build_top_matrix_rows(
        results["method_comparison"],
        results.get("meta_method_comparison", pd.DataFrame()),
        results.get("summary_matrix_rows", pd.DataFrame()),
        results.get("classification_depth_results", pd.DataFrame()),
        top_n=10,
    )

    save_processed_inputs(parsed_votes, votes_with_truth, truth_labels, skimming_summary, scope_info, directories)
    save_tables(results, directories)
    save_plots(results, directories)

    return {
        "parsed_votes": parsed_votes,
        "votes_with_truth": votes_with_truth,
        "truth_labels": truth_labels,
        "results": results,
        "scope_info": scope_info,
        "directories": directories,
        "workspace": workspace,
    }


def main() -> None:
    args = build_arg_parser().parse_args()
    project_root = args.project_root.resolve()
    workspace = resolve_workspace(
        project_root=project_root,
        dataset_label=args.dataset,
        raw_dir=args.raw_dir,
        dataset_name=args.dataset_name,
    )
    analysis = run_analysis_for_workspace(
        workspace,
        workflow_id=args.workflow_id,
        subject_set_id=args.subject_set_id,
    )
    print_ranked_summary(
        analysis["parsed_votes"],
        analysis["votes_with_truth"],
        analysis["results"]["method_comparison"],
        analysis["scope_info"],
        meta_method_comparison=analysis["results"].get("meta_method_comparison"),
    )


if __name__ == "__main__":
    main()

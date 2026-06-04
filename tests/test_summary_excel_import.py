from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import src.run_analysis as run_analysis_module
from src.dataset_workspaces import make_custom_workspace
from src.load_data import (
    InputMappingConfig,
    discover_input_files,
    infer_import_type,
    prepare_preaggregated_vote_summary,
    save_input_mapping_config,
)


def _write_excel(path: Path, frame: pd.DataFrame, *, sheet_name: str = "Sheet1") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name=sheet_name, index=False)


def test_infer_import_type_detects_summary_excel_with_embedded_truth(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_excel(
        raw_dir / "video_votes.xlsx",
        pd.DataFrame(
            {
                "Subject ID": [101, 102],
                "Tracks": [7, 2],
                "Cascades": [3, 8],
                "Interaction Type": [1, 2],
            }
        ),
    )

    assert infer_import_type(raw_dir) == "per_video_summary"

    files = discover_input_files(raw_dir)
    assert files.classifications.name == "video_votes.xlsx"
    assert files.truth.name == "video_votes.xlsx"
    assert files.prepared_subject_table is not None
    assert files.prepared_subject_table.name == "video_votes.xlsx"


def test_infer_import_type_supports_separate_truth_file_summary_mode(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    _write_excel(
        raw_dir / "video_votes.xlsx",
        pd.DataFrame(
            {
                "Subject ID": [101, 102],
                "Track Vote Count": [7, 2],
                "Cascade Count": [3, 8],
            }
        ),
    )
    _write_excel(
        raw_dir / "truth.xlsx",
        pd.DataFrame(
            {
                "Subject ID": [101, 102],
                "Interaction Type": [1, 2],
            }
        ),
    )

    save_input_mapping_config(
        raw_dir,
        InputMappingConfig(
            import_type="per_video_summary",
            classifications="video_votes.xlsx",
            truth="truth.xlsx",
            prepared_subject_table="video_votes.xlsx",
            summary_track_votes_column="Track Vote Count",
            summary_cascade_votes_column="Cascade Count",
            truth_subject_id_column="Subject ID",
            truth_label_column="Interaction Type",
        ),
    )

    assert infer_import_type(raw_dir) == "per_video_summary"

    files = discover_input_files(raw_dir)
    assert files.classifications.name == "video_votes.xlsx"
    assert files.truth.name == "truth.xlsx"
    assert files.prepared_subject_table is not None
    assert files.prepared_subject_table.name == "video_votes.xlsx"


def test_prepare_preaggregated_vote_summary_computes_zero_vote_and_tie_fields() -> None:
    summary = prepare_preaggregated_vote_summary(
        pd.DataFrame(
            {
                "subject_id": [101, 102, 103, 104],
                "tracks": ["10", "", "5", "2"],
                "cascades": ["0", "0", "5", "3"],
                "interaction_type": [1, 2, 1, 2],
            }
        )
    )

    by_subject = summary.set_index("subject_id")
    assert by_subject.loc[101, "track_votes"] == pytest.approx(10.0)
    assert by_subject.loc[102, "total_votes"] == pytest.approx(0.0)
    assert pd.isna(by_subject.loc[102, "track_ratio"])
    assert pd.isna(by_subject.loc[102, "majority_vote_prediction"])
    assert by_subject.loc[103, "vote_margin"] == pytest.approx(0.0)
    assert pd.isna(by_subject.loc[103, "majority_vote_prediction"])
    assert by_subject.loc[104, "majority_vote_prediction"] == "Cascade"
    assert by_subject.loc[104, "vote_margin"] == pytest.approx(0.2)


def test_prepare_preaggregated_vote_summary_respects_manual_column_mapping() -> None:
    summary = prepare_preaggregated_vote_summary(
        pd.DataFrame(
            {
                "Video ID": [101, 102],
                "Track Vote Count": [9, 1],
                "Cascade Vote Count": [1, 9],
                "Truth Class": ["Track", "Cascade"],
                "Track Ratio Override": [0.95, "bad-data"],
            }
        ),
        truth_label_column="Truth Class",
        truth_subject_id_column="Video ID",
        summary_track_votes_column="Track Vote Count",
        summary_cascade_votes_column="Cascade Vote Count",
        summary_track_ratio_column="Track Ratio Override",
    )

    by_subject = summary.set_index("subject_id")
    assert by_subject.loc[101, "track_ratio"] == pytest.approx(0.95)
    assert by_subject.loc[102, "track_ratio"] == pytest.approx(0.1)
    assert by_subject.loc[101, "true_label"] == "Track"
    assert by_subject.loc[102, "true_label"] == "Cascade"


def test_prepare_preaggregated_vote_summary_uses_separate_truth_file() -> None:
    summary = prepare_preaggregated_vote_summary(
        pd.DataFrame(
            {
                "Subject ID": [101, 102],
                "Track Count": [6, 1],
                "Cascade Count": [2, 9],
            }
        ),
        truth_df=pd.DataFrame(
            {
                "Subject ID": [101, 102],
                "Interaction Type": [1, 2],
            }
        ),
    )

    by_subject = summary.set_index("subject_id")
    assert by_subject.loc[101, "true_label"] == "Track"
    assert by_subject.loc[102, "true_label"] == "Cascade"
    assert bool(by_subject.loc[101, "has_truth_label"])
    assert bool(by_subject.loc[102, "has_truth_label"])


def test_prepare_preaggregated_vote_summary_requires_track_and_cascade_columns() -> None:
    with pytest.raises(ValueError, match="Track and Cascade count columns"):
        prepare_preaggregated_vote_summary(
            pd.DataFrame(
                {
                    "subject_id": [101],
                    "interaction_type": [1],
                }
            )
        )


def test_prepare_preaggregated_vote_summary_requires_subject_id_column() -> None:
    with pytest.raises(ValueError, match="subject-id column"):
        prepare_preaggregated_vote_summary(
            pd.DataFrame(
                {
                    "tracks": [5],
                    "cascades": [4],
                    "interaction_type": [1],
                }
            )
        )


def test_run_analysis_for_workspace_summary_mode_supports_xlsx_and_variant_outputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw_dir = tmp_path / "project" / "raw"
    _write_excel(
        raw_dir / "video_votes.xlsx",
        pd.DataFrame(
            {
                "Subject ID": [101, 102, 103, 104, 105, 106],
                "Track Vote Count": [18, 15, 8, 5, 1, 0],
                "Cascade Count": [2, 5, 12, 15, 0, 1],
            }
        ),
    )
    _write_excel(
        raw_dir / "truth.xlsx",
        pd.DataFrame(
            {
                "Subject ID": [101, 102, 103, 104, 105, 106],
                "Interaction Type": [1, 1, 2, 2, 1, 2],
            }
        ),
    )
    save_input_mapping_config(
        raw_dir,
        InputMappingConfig(
            import_type="per_video_summary",
            classifications="video_votes.xlsx",
            truth="truth.xlsx",
            prepared_subject_table="video_votes.xlsx",
            summary_track_votes_column="Track Vote Count",
            summary_cascade_votes_column="Cascade Count",
            truth_subject_id_column="Subject ID",
            truth_label_column="Interaction Type",
        ),
    )

    monkeypatch.setattr(run_analysis_module, "save_plots", lambda *args, **kwargs: None)

    workspace = make_custom_workspace(tmp_path / "project", raw_dir, dataset_name="summary-xlsx-test")
    analysis = run_analysis_module.run_analysis_for_workspace(workspace)

    assert analysis["parsed_votes"].empty
    assert analysis["scope_info"]["classification_rows"] is None
    assert analysis["votes_with_truth"]["has_truth_label"].all()

    method_comparison = analysis["results"]["method_comparison"]
    summary_vote_rows = method_comparison[
        method_comparison["method_family"].eq("Summary Export Individual Vote Matrix")
    ].copy()
    assert not summary_vote_rows.empty
    assert set(summary_vote_rows["count_unit"].astype(str)) == {"vote"}
    assert {"none", "minimum_votes", "minimum_margin"}.issubset(
        set(method_comparison["vote_gate_type"].dropna().unique().tolist())
    )
    assert {3.0, 5.0, 8.0, 12.0, 20.0}.issubset(
        set(method_comparison["minimum_total_votes_required"].dropna().unique().tolist())
    )
    margin_thresholds = {
        round(float(value), 2)
        for value in method_comparison["minimum_vote_margin_required"].dropna().unique().tolist()
    }
    assert {0.05, 0.10, 0.15, 0.20, 0.30, 0.40}.issubset(margin_thresholds)

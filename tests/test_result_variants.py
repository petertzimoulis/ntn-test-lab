from __future__ import annotations

import pandas as pd
import pytest

from src.result_variants import build_live_threshold_rows, supports_live_threshold


def test_build_live_threshold_rows_collapses_threshold_sweep_for_track_ratio_family() -> None:
    catalog = pd.DataFrame(
        {
            "method_family": ["Track Ratio Threshold", "Track Ratio Threshold"],
            "method_name": ["Track Ratio Threshold", "Track Ratio Threshold"],
            "mapping_type": ["broad", "broad"],
            "subset_group": ["full_dataset", "full_dataset"],
            "count_unit": ["subject", "subject"],
            "threshold": [0.30, 0.50],
            "accuracy": [0.0, 0.0],
            "balanced_accuracy": [0.0, 0.0],
            "precision": [0.0, 0.0],
            "recall": [0.0, 0.0],
            "f1": [0.0, 0.0],
            "track_recall": [0.0, 0.0],
            "cascade_recall": [0.0, 0.0],
            "subjects_counted": [0, 0],
            "subjects_skipped": [0, 0],
            "coverage": [0.0, 0.0],
            "source_table": ["method_comparison", "method_comparison"],
        }
    )
    predictions = pd.DataFrame(
        {
            "subject_id": [1, 2, 1, 2],
            "true_label": ["Track", "Cascade", "Track", "Cascade"],
            "track_score": [0.6, 0.4, 0.6, 0.4],
            "cascade_score": [0.4, 0.6, 0.4, 0.6],
            "contributing_votes": [1.0, 1.0, 1.0, 1.0],
            "method_family": ["Track Ratio Threshold"] * 4,
            "method_name": ["Track Ratio Threshold"] * 4,
            "mapping_type": ["broad"] * 4,
            "subset_group": ["full_dataset"] * 4,
            "count_unit": ["subject"] * 4,
            "threshold": [0.30, 0.30, 0.50, 0.50],
        }
    )

    assert supports_live_threshold(catalog, predictions)

    live = build_live_threshold_rows(catalog, predictions, threshold=0.55)
    assert len(live) == 1
    row = live.iloc[0]
    assert row["threshold"] == pytest.approx(0.55)
    assert row["accuracy"] == pytest.approx(1.0)
    assert row["subjects_counted"] == 2
    assert "live thr=0.55" in str(row["method_name"])


def test_build_live_threshold_rows_updates_margin_gate_metadata() -> None:
    catalog = pd.DataFrame(
        {
            "method_family": [
                "Summary Export Margin-Gated Majority Vote",
                "Summary Export Margin-Gated Majority Vote",
            ],
            "method_name": [
                "Summary Export Margin-Gated Majority Vote (margin >= 0.05)",
                "Summary Export Margin-Gated Majority Vote (margin >= 0.10)",
            ],
            "mapping_type": ["broad", "broad"],
            "subset_group": ["margin_gated_subset", "margin_gated_subset"],
            "count_unit": ["subject", "subject"],
            "vote_gate_type": ["minimum_margin", "minimum_margin"],
            "minimum_vote_margin_required": [0.05, 0.10],
            "threshold": [0.05, 0.10],
            "accuracy": [0.0, 0.0],
            "balanced_accuracy": [0.0, 0.0],
            "precision": [0.0, 0.0],
            "recall": [0.0, 0.0],
            "f1": [0.0, 0.0],
            "track_recall": [0.0, 0.0],
            "cascade_recall": [0.0, 0.0],
            "subjects_counted": [0, 0],
            "subjects_skipped": [0, 0],
            "coverage": [0.0, 0.0],
            "source_table": ["method_comparison", "method_comparison"],
        }
    )
    predictions = pd.DataFrame(
        {
            "subject_id": [1, 2, 1, 2],
            "true_label": ["Track", "Cascade", "Track", "Cascade"],
            "track_score": [9.0, 5.0, 9.0, 5.0],
            "cascade_score": [1.0, 5.0, 1.0, 5.0],
            "contributing_votes": [10.0, 10.0, 10.0, 10.0],
            "method_family": ["Summary Export Margin-Gated Majority Vote"] * 4,
            "method_name": [
                "Summary Export Margin-Gated Majority Vote (margin >= 0.05)",
                "Summary Export Margin-Gated Majority Vote (margin >= 0.05)",
                "Summary Export Margin-Gated Majority Vote (margin >= 0.10)",
                "Summary Export Margin-Gated Majority Vote (margin >= 0.10)",
            ],
            "mapping_type": ["broad"] * 4,
            "subset_group": ["margin_gated_subset"] * 4,
            "count_unit": ["subject"] * 4,
            "vote_gate_type": ["minimum_margin"] * 4,
            "threshold": [0.05, 0.05, 0.10, 0.10],
        }
    )

    live = build_live_threshold_rows(catalog, predictions, threshold=0.60)
    assert len(live) == 1
    row = live.iloc[0]
    assert row["threshold"] == pytest.approx(0.60)
    assert row["minimum_vote_margin_required"] == pytest.approx(0.60)
    assert row["subjects_counted"] == 10
    assert row["subjects_skipped"] == 10

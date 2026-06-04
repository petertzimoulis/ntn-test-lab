from __future__ import annotations

import pandas as pd

from src.voting_methods import run_all_methods


def test_run_all_methods_includes_reducer_style_weighted_vote() -> None:
    votes = pd.DataFrame(
        {
            "classification_id": [1, 2, 3, 4],
            "subject_id": [101, 101, 102, 102],
            "user_identifier": ["steady_user", "noisy_user", "steady_user", "noisy_user"],
            "normalized_answer": [
                "Through-Going Track",
                "Cascade",
                "Cascade",
                "Through-Going Track",
            ],
            "confidence": ["Definitely Confident"] * 4,
            "confidence_weight": [1.0, 1.0, 1.0, 1.0],
            "classification_duration_seconds": [12.0, 12.0, 12.0, 4.0],
            "true_label": ["Track", "Track", "Cascade", "Cascade"],
            "unit_weight": [1.0, 1.0, 1.0, 1.0],
            "created_at": pd.to_datetime(["2026-01-01"] * 4, utc=True),
        }
    )

    results = run_all_methods(votes)
    method_rows = results["method_comparison"][
        results["method_comparison"]["method_family"].eq("Reducer-Style Weighted Vote")
    ].copy()

    assert not method_rows.empty
    assert set(method_rows["mapping_type"].astype(str)) == {"strict", "broad"}
    assert (method_rows["accuracy"] == 1.0).all()

    reliability = results["user_reliability_scores"]
    assert "reducer_accuracy_squared_weight" in reliability.columns
    assert "reducer_passes_accuracy_cut" in reliability.columns

    steady_user = reliability[reliability["user_identifier"].eq("steady_user")].iloc[0]
    noisy_user = reliability[reliability["user_identifier"].eq("noisy_user")].iloc[0]
    assert bool(steady_user["reducer_passes_accuracy_cut"])
    assert not bool(noisy_user["reducer_passes_accuracy_cut"])

from __future__ import annotations

import pandas as pd

from src.catalog_loader import CatalogBundle
from src.python_workbench import build_workbench_namespace, run_workbench_code


def _catalog_bundle() -> CatalogBundle:
    vote_context = pd.DataFrame(
        {
            "subject_id": [101, 102],
            "true_label": ["Track", "Cascade"],
            "track_votes": [9, 2],
            "cascade_votes": [1, 8],
            "track_ratio": [0.9, 0.2],
            "vote_margin": [0.8, 0.6],
        }
    )
    return CatalogBundle(
        catalog=pd.DataFrame({"method_family": ["Example"], "accuracy": [1.0]}),
        predictions=pd.DataFrame({"subject_id": [101], "track_score": [0.9], "cascade_score": [0.1]}),
        raw_tables={},
        context_tables={"vote_context": vote_context},
    )


def test_build_workbench_namespace_exposes_vote_shortcuts_and_source_helper() -> None:
    bundle = _catalog_bundle()
    graph_sources = {
        "Context: vote_context": bundle.context_tables["vote_context"].copy(),
        "Result Catalog": bundle.catalog.copy(),
    }

    namespace = build_workbench_namespace(
        graph_sources,
        bundle,
        "Context: vote_context",
        bundle.context_tables["vote_context"],
    )

    assert namespace["selected_source_name"] == "Context: vote_context"
    assert namespace["track_votes"].tolist() == [9, 2]
    assert namespace["cascade_votes"].tolist() == [1, 8]
    assert namespace["source"]("Result Catalog").equals(bundle.catalog)


def test_run_workbench_code_filters_rows_and_captures_stdout() -> None:
    bundle = _catalog_bundle()
    graph_sources = {"Context: vote_context": bundle.context_tables["vote_context"].copy()}
    namespace = build_workbench_namespace(
        graph_sources,
        bundle,
        "Context: vote_context",
        bundle.context_tables["vote_context"],
    )

    execution = run_workbench_code(
        'result = df.loc[track_votes > cascade_votes, ["subject_id", "track_votes", "cascade_votes"]]\n'
        "print(len(result))\n",
        namespace,
    )

    assert execution.error_text is None
    assert execution.stdout == "1"
    assert execution.preview_frame["subject_id"].tolist() == [101]
    assert "Returned DataFrame" in execution.result_summary


def test_run_workbench_code_uses_last_expression_for_preview() -> None:
    bundle = _catalog_bundle()
    graph_sources = {"Context: vote_context": bundle.context_tables["vote_context"].copy()}
    namespace = build_workbench_namespace(
        graph_sources,
        bundle,
        "Context: vote_context",
        bundle.context_tables["vote_context"],
    )

    execution = run_workbench_code('df[["subject_id", "track_ratio"]].head(1)', namespace)

    assert execution.error_text is None
    assert execution.preview_frame["subject_id"].tolist() == [101]
    assert "Returned DataFrame" in execution.result_summary

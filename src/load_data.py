from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .parse_annotations import parse_jsonish, parse_subject_id


@dataclass(frozen=True)
class InputFiles:
    classifications: Path
    truth: Path
    subjects: Path | None = None
    workflows: Path | None = None
    prepared_subject_table: Path | None = None


ROLE_NAMES = ("classifications", "subjects", "workflows", "truth")

SUBJECT_ID_CANDIDATES = [
    "subject_id",
    "subject ids",
    "subject_ids",
    "zooniverse_subject_id",
    "zooniverse subject id",
]

TRUTH_LABEL_CANDIDATES = [
    "interaction type",
    "interaction_type",
    "true label",
    "true_label",
]

JOIN_COLUMN_TOKENS = ("subject", "event", "run", "file", "name", "id", "image", "location", "sim", "metadata")
EXCLUDED_JOIN_TOKENS = ("interaction", "prediction", "confidence", "workflow", "classification", "annotation")
SUPPORTED_INPUT_SUFFIXES = (".csv", ".xlsx", ".xls")


def normalize_column_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized = {normalize_column_name(column): column for column in df.columns}
    for candidate in candidates:
        match = normalized.get(normalize_column_name(candidate))
        if match is not None:
            return match
    return None


def read_table_header(path: Path) -> set[str]:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, nrows=0)
    else:
        df = pd.read_csv(path, nrows=0)
    return {normalize_column_name(column) for column in df.columns}


def discover_candidate_input_paths(raw_dir: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in raw_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_INPUT_SUFFIXES
        ],
        key=lambda path: (len(path.relative_to(raw_dir).parts), str(path.relative_to(raw_dir)).lower()),
    )


def score_file_role(path: Path, headers: set[str], role: str) -> int:
    name = path.name.lower()
    score = 0

    if role == "classifications":
        if {"annotations", "subject_ids"}.issubset(headers):
            score += 100
        elif "annotations" in headers and any("subject" in header for header in headers):
            score += 80
        if "classification" in name:
            score += 20
    elif role == "subjects":
        if "metadata" in headers or "locations" in headers:
            score += 50
        if "subject_set_id" in headers:
            score += 25
        if "interaction_type" in headers:
            score += 30
        if "subjects" in name:
            score += 20
    elif role == "workflows":
        if "tasks" in headers or "display_name" in headers:
            score += 60
        if "workflow" in name:
            score += 20
    elif role == "truth":
        if "interaction_type" in headers:
            score += 150
        if {"tracks", "cascades", "interaction_type"}.issubset(headers):
            score += 40
        if {"interaction_type", "subject_id"}.issubset(headers):
            score += 35
        if "ntn_category" in headers:
            score += 90
        if "combined" in name or "sim" in name or "dnn" in name or "truth" in name:
            score += 20

    return score


def discover_prepared_subject_table(raw_dir: Path) -> Path | None:
    candidates = discover_candidate_input_paths(raw_dir)
    for path in candidates:
        try:
            headers = read_table_header(path)
        except Exception:
            continue
        if {"tracks", "cascades", "interaction_type"}.issubset(headers):
            return path
    return None


def discover_input_files(raw_dir: Path) -> InputFiles:
    candidate_paths = discover_candidate_input_paths(raw_dir)
    if not candidate_paths:
        raise FileNotFoundError(
            "No CSV/XLSX input files were found in "
            f"{raw_dir}. Put the project input files into this directory first."
        )

    best_matches: dict[str, tuple[int, Path]] = {}
    for path in candidate_paths:
        headers = read_table_header(path)
        for role in ROLE_NAMES:
            score = score_file_role(path, headers, role)
            if score <= 0:
                continue
            current = best_matches.get(role)
            if current is None or score > current[0]:
                best_matches[role] = (score, path)

    prepared_subject_table = discover_prepared_subject_table(raw_dir)
    if "truth" not in best_matches:
        if prepared_subject_table is not None:
            best_matches["truth"] = (1, prepared_subject_table)
    if "subjects" not in best_matches:
        if prepared_subject_table is not None:
            best_matches["subjects"] = (1, prepared_subject_table)

    missing_required = [role for role in ("classifications", "truth") if role not in best_matches]
    if missing_required:
        visible_candidates = ", ".join(str(path.relative_to(raw_dir)) for path in candidate_paths[:8])
        if len(candidate_paths) > 8:
            visible_candidates += ", ..."
        raise FileNotFoundError(
            "Could not identify the required input files in "
            f"{raw_dir}. Missing roles: {', '.join(missing_required)}. "
            f"Found files: {visible_candidates}. "
            "For 3.0-style imports, the minimum expected pair is a classifications export plus a truth/prepared subject table."
        )

    return InputFiles(
        classifications=best_matches["classifications"][1],
        truth=best_matches["truth"][1],
        subjects=best_matches.get("subjects", (0, None))[1],
        workflows=best_matches.get("workflows", (0, None))[1],
        prepared_subject_table=discover_prepared_subject_table(raw_dir),
    )


def load_table(path: Path | None) -> pd.DataFrame | None:
    if path is None:
        return None
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, low_memory=False)


def load_input_tables(files: InputFiles) -> dict[str, pd.DataFrame | None]:
    return {
        "classifications": load_table(files.classifications),
        "truth": load_table(files.truth),
        "subjects": load_table(files.subjects),
        "workflows": load_table(files.workflows),
        "prepared_subject_table": load_table(files.prepared_subject_table),
    }


def _flatten_nested_values(value: Any) -> list[Any]:
    if isinstance(value, dict):
        flattened: list[Any] = []
        for nested in value.values():
            flattened.extend(_flatten_nested_values(nested))
        return flattened
    if isinstance(value, list):
        flattened = []
        for nested in value:
            flattened.extend(_flatten_nested_values(nested))
        return flattened
    return [value]


def _expand_join_key_variants(value: Any) -> set[str]:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return set()

    text = str(value).strip().lower()
    if not text or text in {"nan", "none", "null"}:
        return set()

    variants = {text}

    if "/" in text or "\\" in text:
        basename = Path(text).name.lower()
        variants.add(basename)
        variants.add(Path(basename).stem)
    elif "." in text:
        variants.add(Path(text).stem)

    collapsed = re.sub(r"[^a-z0-9]+", "", text)
    if len(collapsed) >= 4:
        variants.add(collapsed)

    digits_only = re.sub(r"\D+", "", text)
    if len(digits_only) >= 4:
        variants.add(digits_only)

    cleaned = set()
    for variant in variants:
        candidate = variant.strip()
        if candidate and (len(candidate) >= 4 or candidate.isdigit()):
            cleaned.add(candidate)
    return cleaned


def _candidate_join_columns(df: pd.DataFrame) -> list[str]:
    candidates = []
    for column in df.columns:
        normalized = normalize_column_name(column)
        if any(token in normalized for token in EXCLUDED_JOIN_TOKENS):
            continue
        if any(token in normalized for token in JOIN_COLUMN_TOKENS):
            candidates.append(column)
    if candidates:
        return candidates
    return [column for column in df.columns if df[column].dtype == object]


def _collect_row_join_keys(row: pd.Series, candidate_columns: list[str]) -> set[str]:
    keys: set[str] = set()
    for column in candidate_columns:
        value = row.get(column)
        parsed = parse_jsonish(value) if isinstance(value, str) and value.strip().startswith(("{", "[")) else value
        for item in _flatten_nested_values(parsed):
            keys.update(_expand_join_key_variants(item))
    return keys


def build_subject_lookup(subjects_df: pd.DataFrame) -> dict[str, int]:
    subject_column = find_column(subjects_df, SUBJECT_ID_CANDIDATES)
    if subject_column is None:
        raise ValueError("Subjects CSV is missing a subject-id column needed to link subjects to truth labels.")

    candidate_columns = _candidate_join_columns(subjects_df)
    records: list[dict[str, Any]] = []

    for _, row in subjects_df.iterrows():
        subject_id = parse_subject_id(row.get(subject_column))
        if pd.isna(subject_id):
            continue
        join_keys = _collect_row_join_keys(row, candidate_columns)
        for join_key in join_keys:
            records.append({"join_key": join_key, "subject_id": int(subject_id)})

    if not records:
        return {}

    lookup_df = pd.DataFrame(records).drop_duplicates()
    unique_keys = lookup_df.groupby("join_key")["subject_id"].nunique()
    unique_lookup = lookup_df[lookup_df["join_key"].isin(unique_keys[unique_keys == 1].index)]
    return unique_lookup.drop_duplicates("join_key").set_index("join_key")["subject_id"].to_dict()


def prepare_subjects_table(subjects_df: pd.DataFrame) -> pd.DataFrame:
    subjects = subjects_df.copy()
    metadata_column = find_column(subjects, ["metadata"])
    if metadata_column is None:
        return subjects

    parsed_metadata = subjects[metadata_column].apply(parse_jsonish)
    subjects["Run"] = pd.to_numeric(
        parsed_metadata.apply(lambda item: item.get("Run") if isinstance(item, dict) else pd.NA),
        errors="coerce",
    )
    subjects["Event"] = pd.to_numeric(
        parsed_metadata.apply(lambda item: item.get("Event") if isinstance(item, dict) else pd.NA),
        errors="coerce",
    )
    subjects["Filename"] = parsed_metadata.apply(
        lambda item: item.get("Filename") if isinstance(item, dict) else pd.NA
    )
    return subjects


def infer_relevant_workflow_id(
    classifications_df: pd.DataFrame,
    workflows_df: pd.DataFrame | None = None,
) -> int | None:
    if "workflow_id" not in classifications_df.columns:
        return None

    counts = classifications_df["workflow_id"].dropna().astype(int).value_counts()
    if counts.empty:
        return None
    if len(counts) == 1:
        return int(counts.index[0])

    candidate_ids = counts.index.tolist()
    score_map: dict[int, float] = {workflow_id: 0.0 for workflow_id in candidate_ids}

    if "workflow_name" in classifications_df.columns:
        names = (
            classifications_df.loc[:, ["workflow_id", "workflow_name"]]
            .dropna()
            .drop_duplicates(subset=["workflow_id"], keep="first")
        )
        for row in names.itertuples():
            workflow_id = int(row.workflow_id)
            if workflow_id not in score_map:
                continue
            name = str(row.workflow_name).lower()
            if name == "classify simulated signals with icecube":
                score_map[workflow_id] += 100
            if "simulated signals with icecube" in name:
                score_map[workflow_id] += 35
            if "mar 14" in name or "2.0" in name:
                score_map[workflow_id] -= 50

    if workflows_df is not None and {"workflow_id", "display_name"}.issubset(workflows_df.columns):
        workflow_names = workflows_df.loc[:, ["workflow_id", "display_name"]].dropna().drop_duplicates()
        for row in workflow_names.itertuples():
            workflow_id = int(row.workflow_id)
            if workflow_id not in score_map:
                continue
            name = str(row.display_name).lower()
            if name == "classify simulated signals with icecube":
                score_map[workflow_id] += 100
            if "simulated signals with icecube" in name:
                score_map[workflow_id] += 35
            if "mar 14" in name or "2.0" in name:
                score_map[workflow_id] -= 50

    score_map[min(candidate_ids)] += 10
    return int(max(score_map, key=score_map.get))


def select_analysis_scope(
    classifications_df: pd.DataFrame,
    subjects_df: pd.DataFrame | None = None,
    workflows_df: pd.DataFrame | None = None,
    workflow_id: int | None = None,
    subject_set_id: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, int | None]]:
    filtered_classifications = classifications_df.copy()
    filtered_subjects = subjects_df.copy() if subjects_df is not None else None

    selected_workflow_id = workflow_id if workflow_id is not None else infer_relevant_workflow_id(
        filtered_classifications,
        workflows_df,
    )

    if selected_workflow_id is not None and "workflow_id" in filtered_classifications.columns:
        filtered_classifications = filtered_classifications[
            filtered_classifications["workflow_id"].astype("Int64") == int(selected_workflow_id)
        ].copy()

    if filtered_subjects is not None:
        filtered_subjects = prepare_subjects_table(filtered_subjects)
        if subject_set_id is not None and "subject_set_id" in filtered_subjects.columns:
            filtered_subjects = filtered_subjects[
                filtered_subjects["subject_set_id"].astype("Int64") == int(subject_set_id)
            ].copy()
        if "subject_ids" in filtered_classifications.columns and "subject_id" in filtered_subjects.columns:
            subject_ids = (
                filtered_classifications["subject_ids"]
                .apply(parse_subject_id)
                .dropna()
                .astype("Int64")
                .astype(int)
                .unique()
                .tolist()
            )
            filtered_subjects = filtered_subjects[filtered_subjects["subject_id"].isin(subject_ids)].copy()

    scope_info = {
        "workflow_id": int(selected_workflow_id) if selected_workflow_id is not None else None,
        "subject_set_id": int(subject_set_id) if subject_set_id is not None else None,
        "classification_rows": int(len(filtered_classifications)),
        "subject_rows": int(len(filtered_subjects)) if filtered_subjects is not None else None,
    }
    return filtered_classifications, filtered_subjects, scope_info


def _prepare_truth_from_interaction_type(
    truth_df: pd.DataFrame,
    subjects_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    truth = truth_df.copy()
    interaction_column = find_column(truth, TRUTH_LABEL_CANDIDATES)
    if interaction_column is None:
        raise ValueError(
            "Truth CSV is missing an 'Interaction Type' column. "
            "Expected a column like 'Interaction Type' or 'interaction_type'."
        )

    subject_column = find_column(truth, SUBJECT_ID_CANDIDATES)
    if subject_column is not None:
        truth["subject_id"] = truth[subject_column].apply(parse_subject_id).astype("Int64")
        truth["match_source"] = "direct_subject_id"
    elif subjects_df is not None:
        lookup = build_subject_lookup(subjects_df)
        candidate_columns = _candidate_join_columns(truth)
        matched_subject_ids: list[Any] = []
        match_sources: list[str] = []

        for _, row in truth.iterrows():
            join_keys = _collect_row_join_keys(row, candidate_columns)
            matched = {lookup[key] for key in join_keys if key in lookup}
            if len(matched) == 1:
                matched_subject_ids.append(next(iter(matched)))
                match_sources.append("subjects_crosswalk")
            else:
                matched_subject_ids.append(pd.NA)
                match_sources.append("unmatched")

        truth["subject_id"] = pd.Series(matched_subject_ids, dtype="Int64")
        truth["match_source"] = match_sources
    else:
        raise ValueError(
            "Truth CSV does not contain subject IDs directly, and no subjects CSV was available for crosswalking."
        )

    truth["interaction_type"] = pd.to_numeric(truth[interaction_column], errors="coerce").astype("Int64")
    truth["true_label"] = truth["interaction_type"].map({1: "Track", 2: "Cascade"})
    return truth


def _prepare_truth_from_ntn_category(
    truth_df: pd.DataFrame,
    subjects_df: pd.DataFrame | None,
) -> pd.DataFrame:
    if subjects_df is None:
        raise ValueError("A subjects CSV is required to crosswalk combined_sim_DNN_data rows to subject IDs.")

    truth = truth_df.copy()
    ntn_column = find_column(truth, ["ntn_category"])
    run_column = find_column(truth, ["run"])
    event_column = find_column(truth, ["event"])
    if ntn_column is None or run_column is None or event_column is None:
        raise ValueError("Combined truth data must include 'run', 'event', and 'ntn_category' columns.")

    truth["truth_run"] = pd.to_numeric(truth[run_column], errors="coerce")
    truth["truth_event"] = pd.to_numeric(truth[event_column], errors="coerce")
    truth["ntn_category"] = pd.to_numeric(truth[ntn_column], errors="coerce").astype("Int64")
    truth["true_multiclass_label"] = truth["ntn_category"].map(
        {
            0: "Skimming",
            1: "Cascade",
            2: "Through-Going Track",
            3: "Starting Track",
            4: "Stopping Track",
        }
    )
    truth["true_label"] = truth["ntn_category"].map(
        {
            1: "Cascade",
            2: "Track",
            3: "Track",
            4: "Track",
        }
    )
    truth["interaction_type"] = truth["true_label"].map({"Track": 1, "Cascade": 2}).astype("Int64")

    subjects = prepare_subjects_table(subjects_df)
    merged = subjects.merge(
        truth,
        left_on=["Run", "Event"],
        right_on=["truth_run", "truth_event"],
        how="left",
    )
    merged["match_source"] = "run_event_subjects_crosswalk"
    return merged


def prepare_truth_labels(truth_df: pd.DataFrame, subjects_df: pd.DataFrame | None = None) -> pd.DataFrame:
    if find_column(truth_df, TRUTH_LABEL_CANDIDATES) is not None:
        prepared = _prepare_truth_from_interaction_type(truth_df, subjects_df)
    elif find_column(truth_df, ["ntn_category"]) is not None:
        prepared = _prepare_truth_from_ntn_category(truth_df, subjects_df)
    else:
        raise ValueError(
            "Truth data was not recognized. Expected either an 'Interaction Type' column or an 'ntn_category' column."
        )

    usable = prepared[prepared["subject_id"].notna() & prepared["true_label"].notna()].copy()
    usable["subject_id"] = usable["subject_id"].astype("Int64")

    conflicts = usable.groupby("subject_id")["true_label"].nunique()
    conflicting_subjects = conflicts[conflicts > 1]
    if not conflicting_subjects.empty:
        raise ValueError(
            "Conflicting binary truth labels were found for one or more subject IDs: "
            f"{', '.join(map(str, conflicting_subjects.index.tolist()[:10]))}"
        )

    keep_columns = [
        column
        for column in ["subject_id", "interaction_type", "true_label", "true_multiclass_label", "match_source"]
        if column in usable.columns
    ]
    deduped = (
        usable.sort_values(["subject_id", "match_source"])
        .drop_duplicates(subset=["subject_id"], keep="first")
        .loc[:, keep_columns]
        .reset_index(drop=True)
    )

    if deduped.empty:
        raise ValueError("No subject truth labels could be matched. Check the subjects/truth file linkage columns.")

    return deduped


def merge_votes_with_truth(classifications_df: pd.DataFrame, truth_labels_df: pd.DataFrame) -> pd.DataFrame:
    merged = classifications_df.merge(truth_labels_df, on="subject_id", how="left")
    merged["has_truth_label"] = merged["true_label"].notna()
    return merged


def choose_truth_labels(
    primary_truth_df: pd.DataFrame,
    parsed_votes_df: pd.DataFrame,
    subjects_df: pd.DataFrame | None = None,
    prepared_subject_table_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    parsed_subject_ids = set(
        pd.to_numeric(parsed_votes_df.get("subject_id"), errors="coerce").dropna().astype(int).tolist()
    )

    candidates: list[tuple[int, int, int, str, pd.DataFrame]] = []
    candidate_sources = [
        ("primary_truth_table", primary_truth_df, subjects_df),
        ("prepared_subject_table", prepared_subject_table_df, None),
    ]

    for source_name, truth_df, helper_subjects in candidate_sources:
        if truth_df is None:
            continue
        try:
            truth_labels = prepare_truth_labels(truth_df, helper_subjects)
        except Exception:
            continue

        candidate_ids = set(pd.to_numeric(truth_labels["subject_id"], errors="coerce").dropna().astype(int).tolist())
        overlap = len(parsed_subject_ids & candidate_ids) if parsed_subject_ids else len(candidate_ids)
        has_direct_interaction_type = (
            find_column(truth_df, TRUTH_LABEL_CANDIDATES) is not None
            and find_column(truth_df, SUBJECT_ID_CANDIDATES) is not None
        )
        preference = 1 if has_direct_interaction_type else 0
        candidates.append((overlap, preference, len(truth_labels), source_name, truth_labels))

    if not candidates:
        raise ValueError("No usable truth-label source could be prepared from the discovered input files.")

    overlap, _, _, source_name, selected_truth = max(candidates, key=lambda item: (item[0], item[1], item[2]))
    selected_truth = selected_truth.copy()
    selected_truth["truth_source_name"] = source_name
    selected_truth["truth_source_overlap"] = overlap
    return selected_truth

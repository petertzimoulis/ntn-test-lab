from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .app_state import load_json_file, save_json_file
from .parse_annotations import parse_jsonish, parse_subject_id


@dataclass(frozen=True)
class InputFiles:
    classifications: Path
    truth: Path
    subjects: Path | None = None
    workflows: Path | None = None
    prepared_subject_table: Path | None = None


@dataclass(frozen=True)
class InputMappingConfig:
    import_type: str | None = None
    classifications: str | None = None
    truth: str | None = None
    subjects: str | None = None
    workflows: str | None = None
    prepared_subject_table: str | None = None
    classification_annotations_column: str | None = None
    classification_subject_ids_column: str | None = None
    truth_label_column: str | None = None
    truth_subject_id_column: str | None = None
    truth_track_value: str | None = None
    truth_cascade_value: str | None = None
    summary_track_votes_column: str | None = None
    summary_cascade_votes_column: str | None = None
    summary_track_ratio_column: str | None = None


@dataclass(frozen=True)
class InputCandidateInfo:
    relative_path: str
    columns: list[str]
    role_scores: dict[str, int]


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

TRACK_COUNT_CANDIDATES = [
    "tracks",
    "track_votes",
    "track vote count",
    "track count",
]

CASCADE_COUNT_CANDIDATES = [
    "cascades",
    "cascade_votes",
    "cascade vote count",
    "cascade count",
]

TRACK_RATIO_CANDIDATES = [
    "track ratio",
    "track_ratio",
]

JOIN_COLUMN_TOKENS = ("subject", "event", "run", "file", "name", "id", "image", "location", "sim", "metadata")
EXCLUDED_JOIN_TOKENS = ("interaction", "prediction", "confidence", "workflow", "classification", "annotation")
SUPPORTED_INPUT_SUFFIXES = (".csv", ".xlsx", ".xls")


def input_mapping_config_path(raw_dir: Path) -> Path:
    return raw_dir.parent / "input_mapping.json"


def load_input_mapping_config(raw_dir: Path) -> InputMappingConfig:
    payload = load_json_file(input_mapping_config_path(raw_dir), {})
    if not isinstance(payload, dict):
        return InputMappingConfig()
    return InputMappingConfig(
        import_type=str(payload.get("import_type") or "") or None,
        classifications=str(payload.get("classifications") or "") or None,
        truth=str(payload.get("truth") or "") or None,
        subjects=str(payload.get("subjects") or "") or None,
        workflows=str(payload.get("workflows") or "") or None,
        prepared_subject_table=str(payload.get("prepared_subject_table") or "") or None,
        classification_annotations_column=str(payload.get("classification_annotations_column") or "") or None,
        classification_subject_ids_column=str(payload.get("classification_subject_ids_column") or "") or None,
        truth_label_column=str(payload.get("truth_label_column") or "") or None,
        truth_subject_id_column=str(payload.get("truth_subject_id_column") or "") or None,
        truth_track_value=str(payload.get("truth_track_value") or "") or None,
        truth_cascade_value=str(payload.get("truth_cascade_value") or "") or None,
        summary_track_votes_column=str(payload.get("summary_track_votes_column") or "") or None,
        summary_cascade_votes_column=str(payload.get("summary_cascade_votes_column") or "") or None,
        summary_track_ratio_column=str(payload.get("summary_track_ratio_column") or "") or None,
    )


def save_input_mapping_config(raw_dir: Path, config: InputMappingConfig) -> None:
    save_json_file(
        input_mapping_config_path(raw_dir),
        {
            "import_type": config.import_type or "",
            "classifications": config.classifications or "",
            "truth": config.truth or "",
            "subjects": config.subjects or "",
            "workflows": config.workflows or "",
            "prepared_subject_table": config.prepared_subject_table or "",
            "classification_annotations_column": config.classification_annotations_column or "",
            "classification_subject_ids_column": config.classification_subject_ids_column or "",
            "truth_label_column": config.truth_label_column or "",
            "truth_subject_id_column": config.truth_subject_id_column or "",
            "truth_track_value": config.truth_track_value or "",
            "truth_cascade_value": config.truth_cascade_value or "",
            "summary_track_votes_column": config.summary_track_votes_column or "",
            "summary_cascade_votes_column": config.summary_cascade_votes_column or "",
            "summary_track_ratio_column": config.summary_track_ratio_column or "",
        },
    )


def normalize_column_name(name: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


NORMALIZED_TRACK_COUNT_CANDIDATES = {normalize_column_name(candidate) for candidate in TRACK_COUNT_CANDIDATES}
NORMALIZED_CASCADE_COUNT_CANDIDATES = {normalize_column_name(candidate) for candidate in CASCADE_COUNT_CANDIDATES}
NORMALIZED_TRUTH_LABEL_CANDIDATES = {normalize_column_name(candidate) for candidate in TRUTH_LABEL_CANDIDATES}


def find_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized = {normalize_column_name(column): column for column in df.columns}
    for candidate in candidates:
        match = normalized.get(normalize_column_name(candidate))
        if match is not None:
            return match
    return None


def _headers_contain_any(headers: set[str], normalized_candidates: set[str]) -> bool:
    return any(candidate in headers for candidate in normalized_candidates)


def read_table_header(path: Path) -> set[str]:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, nrows=0)
    else:
        df = pd.read_csv(path, nrows=0)
    return {normalize_column_name(column) for column in df.columns}


def read_table_columns(path: Path) -> list[str]:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, nrows=0)
    else:
        df = pd.read_csv(path, nrows=0)
    return [str(column) for column in df.columns]


def discover_candidate_input_paths(raw_dir: Path) -> list[Path]:
    return sorted(
        [
            path
            for path in raw_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_INPUT_SUFFIXES
        ],
        key=lambda path: (len(path.relative_to(raw_dir).parts), str(path.relative_to(raw_dir)).lower()),
    )


def list_input_candidates(raw_dir: Path) -> list[InputCandidateInfo]:
    candidates: list[InputCandidateInfo] = []
    for path in discover_candidate_input_paths(raw_dir):
        try:
            columns = read_table_columns(path)
            headers = {normalize_column_name(column) for column in columns}
        except Exception:
            continue
        candidates.append(
            InputCandidateInfo(
                relative_path=str(path.relative_to(raw_dir)),
                columns=columns,
                role_scores={role: score_file_role(path, headers, role) for role in ROLE_NAMES},
            )
        )
    return candidates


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
        if _headers_contain_any(headers, NORMALIZED_TRUTH_LABEL_CANDIDATES):
            score += 150
        if has_preaggregated_vote_summary_headers(headers) and _headers_contain_any(headers, NORMALIZED_TRUTH_LABEL_CANDIDATES):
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
        if has_preaggregated_vote_summary_headers(headers):
            return path
    return None


def has_preaggregated_vote_summary_headers(headers: set[str]) -> bool:
    return _headers_contain_any(headers, NORMALIZED_TRACK_COUNT_CANDIDATES) and _headers_contain_any(
        headers,
        NORMALIZED_CASCADE_COUNT_CANDIDATES,
    )


def has_preaggregated_vote_summary_table(table: pd.DataFrame | None) -> bool:
    if table is None or table.empty:
        return False
    headers = {normalize_column_name(column) for column in table.columns}
    return has_preaggregated_vote_summary_headers(headers)


def infer_import_type(raw_dir: Path, mapping_config: InputMappingConfig | None = None) -> str:
    config = mapping_config or load_input_mapping_config(raw_dir)
    if config.import_type in {"per_user_votes", "per_video_summary"}:
        return str(config.import_type)
    prepared_subject_table = discover_prepared_subject_table(raw_dir)
    if prepared_subject_table is not None:
        headers = read_table_header(prepared_subject_table)
        if has_preaggregated_vote_summary_headers(headers):
            configured_classifications = config.classifications or ""
            if not configured_classifications or configured_classifications == str(prepared_subject_table.relative_to(raw_dir)):
                return "per_video_summary"
    return "per_user_votes"


def discover_input_files(raw_dir: Path) -> InputFiles:
    candidate_paths = discover_candidate_input_paths(raw_dir)
    if not candidate_paths:
        raise FileNotFoundError(
            "No CSV/XLSX input files were found in "
            f"{raw_dir}. Put the project input files into this directory first."
        )

    mapping_config = load_input_mapping_config(raw_dir)
    configured_paths: dict[str, Path] = {}
    import_type = infer_import_type(raw_dir, mapping_config)
    for role in ("classifications", "truth", "subjects", "workflows", "prepared_subject_table"):
        configured_relative = getattr(mapping_config, role, None)
        if not configured_relative:
            continue
        configured_path = raw_dir / configured_relative
        if configured_path.exists():
            configured_paths[role] = configured_path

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

    for role, configured_path in configured_paths.items():
        if role == "prepared_subject_table":
            prepared_subject_table = configured_path
            continue
        best_matches[role] = (1000, configured_path)
    if "truth" not in best_matches and prepared_subject_table is not None:
        best_matches["truth"] = (1, prepared_subject_table)
    if "subjects" not in best_matches and prepared_subject_table is not None:
        best_matches["subjects"] = (1, prepared_subject_table)

    summary_vote_ready = prepared_subject_table is not None and has_preaggregated_vote_summary_headers(
        read_table_header(prepared_subject_table)
    )
    if "classifications" not in best_matches and summary_vote_ready and prepared_subject_table is not None:
        best_matches["classifications"] = (1, prepared_subject_table)

    required_roles = ("classifications", "truth")
    if import_type == "per_video_summary" and summary_vote_ready:
        required_roles = ("truth",)
    missing_required = [role for role in required_roles if role not in best_matches]
    if missing_required:
        visible_candidates = ", ".join(str(path.relative_to(raw_dir)) for path in candidate_paths[:8])
        if len(candidate_paths) > 8:
            visible_candidates += ", ..."
        prepared_hint = ""
        if "classifications" in missing_required and prepared_subject_table is not None:
            prepared_hint = (
                " The file "
                f"'{prepared_subject_table.name}' looks like a prepared subject/truth table "
                "(for example it has Tracks/Cascades/Interaction Type), not the raw classifications export. "
                "You still need the classifications file with vote-level data, usually including columns like "
                "'annotations' and a subject-id field."
            )
        raise FileNotFoundError(
            "Could not identify the required input files in "
            f"{raw_dir}. Missing roles: {', '.join(missing_required)}. "
            f"Found files: {visible_candidates}. "
            "For 3.0-style imports, the minimum expected pair is a classifications export plus a truth/prepared subject table."
            f"{prepared_hint}"
        )

    return InputFiles(
        classifications=best_matches["classifications"][1],
        truth=best_matches["truth"][1],
        subjects=best_matches.get("subjects", (0, None))[1],
        workflows=best_matches.get("workflows", (0, None))[1],
        prepared_subject_table=configured_paths.get("prepared_subject_table") or discover_prepared_subject_table(raw_dir),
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
    truth_label_column: str | None = None,
    truth_subject_id_column: str | None = None,
    truth_track_value: str | None = None,
    truth_cascade_value: str | None = None,
) -> pd.DataFrame:
    truth = truth_df.copy()
    interaction_column = truth_label_column if truth_label_column in truth.columns else find_column(truth, TRUTH_LABEL_CANDIDATES)
    if interaction_column is None:
        raise ValueError(
            "Truth CSV is missing an 'Interaction Type' column. "
            "Expected a column like 'Interaction Type' or 'interaction_type'."
        )

    subject_column = truth_subject_id_column if truth_subject_id_column in truth.columns else find_column(truth, SUBJECT_ID_CANDIDATES)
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

    raw_labels = truth[interaction_column]

    custom_map: dict[str, str] = {}
    if truth_track_value:
        custom_map[normalize_column_name(truth_track_value)] = "Track"
    if truth_cascade_value:
        custom_map[normalize_column_name(truth_cascade_value)] = "Cascade"

    def map_truth_label(value: Any) -> str | None:
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        text = str(value).strip()
        if not text:
            return None
        normalized = normalize_column_name(text)
        if normalized in custom_map:
            return custom_map[normalized]
        numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.notna(numeric):
            number = int(numeric)
            if number == 1:
                return "Track"
            if number == 2:
                return "Cascade"
        if "track" in normalized:
            return "Track"
        if "cascade" in normalized:
            return "Cascade"
        return None

    truth["true_label"] = raw_labels.apply(map_truth_label)
    truth["interaction_type"] = truth["true_label"].map({"Track": 1, "Cascade": 2}).astype("Int64")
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


def prepare_truth_labels(
    truth_df: pd.DataFrame,
    subjects_df: pd.DataFrame | None = None,
    truth_label_column: str | None = None,
    truth_subject_id_column: str | None = None,
    truth_track_value: str | None = None,
    truth_cascade_value: str | None = None,
) -> pd.DataFrame:
    if (truth_label_column and truth_label_column in truth_df.columns) or find_column(truth_df, TRUTH_LABEL_CANDIDATES) is not None:
        prepared = _prepare_truth_from_interaction_type(
            truth_df,
            subjects_df,
            truth_label_column=truth_label_column,
            truth_subject_id_column=truth_subject_id_column,
            truth_track_value=truth_track_value,
            truth_cascade_value=truth_cascade_value,
        )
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


def prepare_preaggregated_vote_summary(
    summary_df: pd.DataFrame,
    truth_df: pd.DataFrame | None = None,
    truth_label_column: str | None = None,
    truth_subject_id_column: str | None = None,
    truth_track_value: str | None = None,
    truth_cascade_value: str | None = None,
    summary_track_votes_column: str | None = None,
    summary_cascade_votes_column: str | None = None,
    summary_track_ratio_column: str | None = None,
) -> pd.DataFrame:
    track_column = (
        summary_track_votes_column
        if summary_track_votes_column in summary_df.columns
        else find_column(summary_df, TRACK_COUNT_CANDIDATES)
    )
    cascade_column = (
        summary_cascade_votes_column
        if summary_cascade_votes_column in summary_df.columns
        else find_column(summary_df, CASCADE_COUNT_CANDIDATES)
    )
    if track_column is None or cascade_column is None:
        raise ValueError("Summary vote export needs Track and Cascade count columns.")

    ratio_column = (
        summary_track_ratio_column
        if summary_track_ratio_column in summary_df.columns
        else find_column(summary_df, TRACK_RATIO_CANDIDATES)
    )
    subject_column = truth_subject_id_column if truth_subject_id_column in summary_df.columns else find_column(summary_df, SUBJECT_ID_CANDIDATES)
    if subject_column is None:
        raise ValueError("Summary vote export needs a subject-id column.")

    summary = summary_df.copy()
    summary["subject_id"] = summary[subject_column].apply(parse_subject_id).astype("Int64")
    summary["track_votes"] = pd.to_numeric(summary[track_column], errors="coerce").fillna(0.0)
    summary["cascade_votes"] = pd.to_numeric(summary[cascade_column], errors="coerce").fillna(0.0)
    summary["total_votes"] = summary["track_votes"] + summary["cascade_votes"]
    computed_track_ratio = summary["track_votes"] / summary["total_votes"].replace({0: pd.NA})
    if ratio_column is not None:
        summary["track_ratio"] = pd.to_numeric(summary[ratio_column], errors="coerce").fillna(computed_track_ratio)
    else:
        summary["track_ratio"] = computed_track_ratio
    summary["cascade_ratio"] = 1 - summary["track_ratio"]
    summary["vote_margin"] = (
        (summary["track_votes"] - summary["cascade_votes"]).abs()
        / summary["total_votes"].replace({0: pd.NA})
    )
    summary["majority_vote_prediction"] = pd.Series(
        [
            "Track" if track > cascade else "Cascade" if cascade > track else pd.NA
            for track, cascade in zip(summary["track_votes"], summary["cascade_votes"], strict=False)
        ],
        index=summary.index,
        dtype=object,
    )
    summary["weighted_track_score"] = summary["track_votes"]
    summary["weighted_cascade_score"] = summary["cascade_votes"]
    summary["weighted_prediction"] = summary["majority_vote_prediction"]
    summary["confidence_weighted_track_score"] = summary["track_votes"]
    summary["confidence_weighted_cascade_score"] = summary["cascade_votes"]
    summary["confidence_weighted_prediction"] = summary["majority_vote_prediction"]
    summary["raw_total_votes"] = summary["total_votes"].astype(int)
    summary["skimming_votes"] = 0
    summary["ignored_votes"] = 0
    summary["through_going_track_votes"] = summary["track_votes"].astype(int)
    summary["starting_track_votes"] = 0
    summary["stopping_track_votes"] = 0
    summary["track_like_total_votes"] = summary["track_votes"].astype(int)
    summary["track_subtype_entropy"] = pd.NA
    summary["max_track_subtype_share"] = pd.NA
    summary["mean_confidence_weight"] = pd.NA
    summary["mean_track_confidence_weight"] = pd.NA

    prepared_truth: pd.DataFrame | None = None
    truth_sources: list[pd.DataFrame] = []
    if truth_df is not None:
        truth_sources.append(truth_df)
    if truth_df is None or truth_df is not summary_df:
        truth_sources.append(summary_df)

    last_truth_error: Exception | None = None
    for truth_source in truth_sources:
        try:
            prepared_truth = prepare_truth_labels(
                truth_source,
                truth_label_column=truth_label_column,
                truth_subject_id_column=truth_subject_id_column,
                truth_track_value=truth_track_value,
                truth_cascade_value=truth_cascade_value,
            )
            break
        except Exception as exc:
            last_truth_error = exc

    if prepared_truth is None:
        if last_truth_error is not None:
            raise last_truth_error
        raise ValueError("No usable truth-label source could be prepared for the summary vote export.")

    truth_columns = [
        column
        for column in ["subject_id", "true_label", "interaction_type", "true_multiclass_label"]
        if column in prepared_truth.columns
    ]
    truth_lookup = prepared_truth.loc[:, truth_columns].drop_duplicates("subject_id")
    summary = summary.merge(truth_lookup, on="subject_id", how="left")
    summary["has_truth_label"] = summary["true_label"].notna()
    return summary


def choose_truth_labels(
    primary_truth_df: pd.DataFrame,
    parsed_votes_df: pd.DataFrame,
    subjects_df: pd.DataFrame | None = None,
    prepared_subject_table_df: pd.DataFrame | None = None,
    truth_label_column: str | None = None,
    truth_subject_id_column: str | None = None,
    truth_track_value: str | None = None,
    truth_cascade_value: str | None = None,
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
            use_label_override = truth_label_column if source_name == "primary_truth_table" else None
            use_subject_override = truth_subject_id_column if source_name == "primary_truth_table" else None
            truth_labels = prepare_truth_labels(
                truth_df,
                helper_subjects,
                truth_label_column=use_label_override,
                truth_subject_id_column=use_subject_override,
                truth_track_value=truth_track_value if source_name == "primary_truth_table" else None,
                truth_cascade_value=truth_cascade_value if source_name == "primary_truth_table" else None,
            )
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

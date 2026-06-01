from __future__ import annotations

import ast
import json
from typing import Any

import numpy as np
import pandas as pd

CONFIDENCE_WEIGHTS = {
    "Definitely Confident": 1.00,
    "Mostly Confident": 0.75,
    "Kind of/Somewhat Confident": 0.50,
    "Not Really Confident": 0.25,
    "Not at all Confident": 0.10,
}

ANSWER_ALIASES = {
    "cascade": "Cascade",
    "through-going track": "Through-Going Track",
    "through going track": "Through-Going Track",
    "throughgoing track": "Through-Going Track",
    "starting track": "Starting Track",
    "stopping track": "Stopping Track",
    "skimming": "Skimming",
}

CONFIDENCE_ALIASES = {
    "definitely confident": "Definitely Confident",
    "mostly confident": "Mostly Confident",
    "kind of/somewhat confident": "Kind of/Somewhat Confident",
    "kind of somewhat confident": "Kind of/Somewhat Confident",
    "somewhat confident": "Kind of/Somewhat Confident",
    "kind of confident": "Kind of/Somewhat Confident",
    "not really confident": "Not Really Confident",
    "not at all confident": "Not at all Confident",
}


def parse_jsonish(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, (dict, list)):
        return value

    text = str(value).strip()
    if not text:
        return None

    for parser in (json.loads, ast.literal_eval):
        try:
            return parser(text)
        except (ValueError, SyntaxError, TypeError, json.JSONDecodeError):
            continue

    return None


def parse_subject_id(value: Any) -> pd.Int64Dtype | int | pd.NA:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return pd.NA
    if isinstance(value, (int, float)) and not pd.isna(value):
        return int(value)

    parsed = parse_jsonish(value)
    if isinstance(parsed, list) and parsed:
        return parse_subject_id(parsed[0])
    if isinstance(parsed, dict):
        for item in parsed.values():
            candidate = parse_subject_id(item)
            if not pd.isna(candidate):
                return candidate

    text = str(value).strip()
    if not text:
        return pd.NA
    if "," in text:
        text = text.split(",", 1)[0].strip()
    digits = "".join(ch for ch in text if ch.isdigit())
    if digits:
        return int(digits)
    return pd.NA


def extract_task_value(annotations: Any, task_id: str) -> Any:
    parsed = parse_jsonish(annotations)
    if not isinstance(parsed, list):
        return None

    for item in parsed:
        if not isinstance(item, dict):
            continue
        if item.get("task") == task_id:
            return item.get("value")
    return None


def extract_optional_comment(annotations: Any) -> str | None:
    parsed = parse_jsonish(annotations)
    if not isinstance(parsed, list):
        return None

    for item in parsed:
        if not isinstance(item, dict):
            continue
        label = str(item.get("task_label", "")).lower()
        if "comment" in label or "why" in label or "note" in label:
            value = item.get("value")
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


def normalize_answer(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Unknown/Other"
    text = str(value).strip()
    if not text:
        return "Unknown/Other"
    normalized = ANSWER_ALIASES.get(text.lower())
    return normalized if normalized is not None else "Unknown/Other"


def normalize_confidence(value: Any) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Not at all Confident"
    text = str(value).strip()
    if not text:
        return "Not at all Confident"
    normalized = CONFIDENCE_ALIASES.get(text.lower())
    return normalized if normalized is not None else "Not at all Confident"


def build_user_identifier(row: pd.Series) -> str:
    user_id = row.get("user_id")
    if pd.notna(user_id):
        return f"user_id:{int(user_id)}"

    user_name = row.get("user_name")
    if isinstance(user_name, str) and user_name.strip():
        return f"user_name:{user_name.strip()}"

    user_ip = row.get("user_ip")
    if isinstance(user_ip, str) and user_ip.strip():
        return f"user_ip:{user_ip.strip()}"

    return f"classification:{row.get('classification_id', 'unknown')}"


def parse_metadata_timing(metadata: Any) -> dict[str, Any]:
    parsed = parse_jsonish(metadata)
    if not isinstance(parsed, dict):
        return {
            "metadata_started_at": pd.NaT,
            "metadata_finished_at": pd.NaT,
            "selected_at": pd.NaT,
            "session_duration_seconds": np.nan,
            "classification_duration_seconds": np.nan,
        }

    started_at = pd.to_datetime(parsed.get("started_at"), errors="coerce", utc=True)
    finished_at = pd.to_datetime(parsed.get("finished_at"), errors="coerce", utc=True)
    selection_state = parsed.get("subject_selection_state", {})
    selected_at = pd.to_datetime(selection_state.get("selected_at"), errors="coerce", utc=True)

    session_duration_seconds = np.nan
    if pd.notna(started_at) and pd.notna(finished_at):
        session_seconds = (finished_at - started_at).total_seconds()
        if session_seconds >= 0:
            session_duration_seconds = session_seconds

    classification_duration_seconds = np.nan
    if pd.notna(selected_at) and pd.notna(finished_at):
        classification_seconds = (finished_at - selected_at).total_seconds()
        if classification_seconds >= 0:
            classification_duration_seconds = classification_seconds
    elif pd.notna(started_at) and pd.notna(finished_at):
        classification_seconds = (finished_at - started_at).total_seconds()
        if classification_seconds >= 0:
            classification_duration_seconds = classification_seconds

    return {
        "metadata_started_at": started_at,
        "metadata_finished_at": finished_at,
        "selected_at": selected_at,
        "session_duration_seconds": session_duration_seconds,
        "classification_duration_seconds": classification_duration_seconds,
    }


def prepare_classification_frame(classifications_df: pd.DataFrame) -> pd.DataFrame:
    df = classifications_df.copy()

    if "annotations" not in df.columns:
        raise ValueError("Raw classifications CSV is missing the required 'annotations' column.")
    if "subject_ids" not in df.columns:
        raise ValueError("Raw classifications CSV is missing the required 'subject_ids' column.")

    df["subject_id"] = df["subject_ids"].apply(parse_subject_id).astype("Int64")
    df["answer_raw"] = df["annotations"].apply(lambda value: extract_task_value(value, "T0"))
    df["confidence_raw"] = df["annotations"].apply(lambda value: extract_task_value(value, "T1"))
    df["comment"] = df["annotations"].apply(extract_optional_comment)
    df["normalized_answer"] = df["answer_raw"].apply(normalize_answer)
    df["confidence"] = df["confidence_raw"].apply(normalize_confidence)
    df["confidence_weight"] = df["confidence"].map(CONFIDENCE_WEIGHTS).astype(float)
    df["user_identifier"] = df.apply(build_user_identifier, axis=1)
    df["created_at"] = pd.to_datetime(df.get("created_at"), errors="coerce", utc=True)
    timing_df = df.get("metadata", pd.Series(index=df.index, dtype=object)).apply(parse_metadata_timing).apply(pd.Series)
    df = pd.concat([df, timing_df], axis=1)
    df["unit_weight"] = 1.0

    keep_columns = [
        "classification_id",
        "subject_id",
        "subject_ids",
        "user_identifier",
        "user_id",
        "user_name",
        "user_ip",
        "workflow_id",
        "workflow_name",
        "workflow_version",
        "created_at",
        "metadata_started_at",
        "metadata_finished_at",
        "selected_at",
        "session_duration_seconds",
        "classification_duration_seconds",
        "answer_raw",
        "confidence_raw",
        "normalized_answer",
        "confidence",
        "confidence_weight",
        "comment",
        "annotations",
        "metadata",
        "subject_data",
        "unit_weight",
    ]
    existing_columns = [column for column in keep_columns if column in df.columns]
    return df[existing_columns].copy()

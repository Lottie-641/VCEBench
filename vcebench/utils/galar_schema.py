"""Schema helpers for official Galar data.

The source of truth is the official raw CSV headers and official
`splits_publication/` task files. This module keeps:
- safe column-name normalization (format-only; no semantic merging)
- official label groups used by downstream task adapters
- manifest validation helpers used by builders/datasets
"""

from __future__ import annotations

import re
from typing import Dict, List, Mapping, Sequence

BASE_MANIFEST_COLUMNS: List[str] = [
    "study_id",
    "frame_idx",
    "frame_name",
    "frame_path",
    "source_label_csv",
    "source_index",
]

DERIVED_COLUMNS: List[str] = [
    "has_any_pathology",
    "section_class",
    "view_class",
    "is_clean_negative",
]

SPLIT_META_COLUMNS: List[str] = [
    "task_name",
    "task_type",
    "split_id",
    "subset",
    "official_path",
    "source_split_csv",
]

# Official labels observed in publication task files.
PATHOLOGY_LABELS: List[str] = [
    "active_bleeding",
    "angiectasia",
    "blood",
    "erosion",
    "erythema",
    "ulcer",
    "polyp",
]

PATHOLOGY_FINE_MVP_LABELS: List[str] = [
    "blood",
    "active_bleeding",
    "angiectasia",
    "erosion",
    "erythema",
    "polyp",
    "ulcer",
]

SECTION_LABELS: List[str] = [
    "mouth",
    "esophagus",
    "stomach",
    "small_intestine",
    "colon",
]

LANDMARK_LABELS: List[str] = [
    "ampulla_of_vater",
    "ileocecal_valve",
    "pylorus",
    "z_line",
]

TECHNICAL_MULTICLASS_LABELS: List[str] = [
    "good_view",
    "reduced_view",
    "no_view",
]

TECHNICAL_MULTILABEL_LABELS: List[str] = [
    "dirt",
    "bubbles",
]

# Publication task folder name -> target label columns (normalized).
OFFICIAL_TASK_TO_LABELS: Dict[str, List[str]] = {
    "active_bleeding": ["active_bleeding"],
    "angiectasia": ["angiectasia"],
    "blood": ["blood"],
    "erosion": ["erosion"],
    "erythema": ["erythema"],
    "ulcer": ["ulcer"],
    "polyp": ["polyp"],
    "ampulla_of_vater": ["ampulla_of_vater"],
    "ileocecal_valve": ["ileocecal_valve"],
    "pylorus": ["pylorus"],
    "z_line": ["z_line"],
    "section": list(SECTION_LABELS),
    "technical_multiclass": list(TECHNICAL_MULTICLASS_LABELS),
    "technical_multilabel": list(TECHNICAL_MULTILABEL_LABELS),
}

# Publication task-level target type.
OFFICIAL_TASK_TO_TYPE: Dict[str, str] = {
    "active_bleeding": "binary",
    "angiectasia": "binary",
    "blood": "binary",
    "erosion": "binary",
    "erythema": "binary",
    "ulcer": "binary",
    "polyp": "binary",
    "ampulla_of_vater": "binary",
    "ileocecal_valve": "binary",
    "pylorus": "binary",
    "z_line": "binary",
    "section": "multiclass",
    "technical_multiclass": "multiclass",
    "technical_multilabel": "multilabel",
}

# Train-time task layer. This extends official tasks with internal tasks used
# for benchmarking (e.g., anomaly_binary) without changing official mappings.
TRAIN_TASK_TO_LABELS: Dict[str, List[str]] = {
    # Official trainable tasks.
    "active_bleeding": ["active_bleeding"],
    "angiectasia": ["angiectasia"],
    "blood": ["blood"],
    "erosion": ["erosion"],
    "erythema": ["erythema"],
    "ulcer": ["ulcer"],
    "polyp": ["polyp"],
    "ampulla_of_vater": ["ampulla_of_vater"],
    "ileocecal_valve": ["ileocecal_valve"],
    "pylorus": ["pylorus"],
    "z_line": ["z_line"],
    "section": list(SECTION_LABELS),
    "technical_multiclass": list(TECHNICAL_MULTICLASS_LABELS),
    "technical_multilabel": list(TECHNICAL_MULTILABEL_LABELS),
    # Internal trainable extensions.
    "anomaly_binary": ["anomaly_binary"],
    "corrected_anomaly_binary": ["corrected_anomaly"],
    "pathology_multilabel": list(PATHOLOGY_LABELS),
    "pathology_fine_mvp": list(PATHOLOGY_FINE_MVP_LABELS),
    "pathology_coarse_mvp": ["y_blood_related", "y_nonblood"],
}

TRAIN_TASK_TO_TYPE: Dict[str, str] = {
    "active_bleeding": "binary",
    "angiectasia": "binary",
    "blood": "binary",
    "erosion": "binary",
    "erythema": "binary",
    "ulcer": "binary",
    "polyp": "binary",
    "ampulla_of_vater": "binary",
    "ileocecal_valve": "binary",
    "pylorus": "binary",
    "z_line": "binary",
    "section": "multiclass",
    "technical_multiclass": "multiclass",
    "technical_multilabel": "multilabel",
    "anomaly_binary": "binary",
    "corrected_anomaly_binary": "binary",
    "pathology_multilabel": "multilabel",
    "pathology_fine_mvp": "multilabel",
    "pathology_coarse_mvp": "multilabel",
}

# Optional backward-compatible aliases (normalized names).
TRAIN_TASK_ALIASES: Dict[str, str] = {
    "corrected_anomaly": "corrected_anomaly_binary",
    "section_multiclass": "section",
}


def normalize_label_name(name: str) -> str:
    """Normalize labels/column names to snake_case without semantic remapping."""
    value = str(name).strip().lower()
    value = value.replace("%", " pct ")
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value).strip("_")
    return value


def normalize_study_id(study_id: str) -> str:
    """Normalize study id for matching while preserving semantic identity."""
    return normalize_label_name(str(study_id).strip())


def extract_frame_number_from_name(file_name: str) -> int | None:
    """Extract the trailing numeric frame id from a file name.

    Example: `frame_000100.PNG` -> `100`.
    """
    stem = str(file_name).strip().split("/")[-1].split("\\")[-1]
    matches = re.findall(r"(\d+)", stem)
    if not matches:
        return None
    try:
        return int(matches[-1])
    except ValueError:
        return None


def get_label_groups() -> Dict[str, List[str]]:
    """Return official label groups in stable order."""
    return {
        "pathology": list(PATHOLOGY_LABELS),
        "section": list(SECTION_LABELS),
        "landmark": list(LANDMARK_LABELS),
        "technical_multiclass": list(TECHNICAL_MULTICLASS_LABELS),
        "technical_multilabel": list(TECHNICAL_MULTILABEL_LABELS),
    }


def get_all_labels() -> List[str]:
    """Return union of official labels in stable order."""
    labels: List[str] = []
    for group in (
        PATHOLOGY_LABELS,
        SECTION_LABELS,
        LANDMARK_LABELS,
        TECHNICAL_MULTICLASS_LABELS,
        TECHNICAL_MULTILABEL_LABELS,
    ):
        for name in group:
            if name not in labels:
                labels.append(name)
    return labels


def validate_label_group_definitions() -> None:
    """Validate hardcoded group definitions for internal consistency."""
    groups = get_label_groups()

    for group_name, labels in groups.items():
        if not labels:
            raise ValueError(f"Label group '{group_name}' must not be empty.")
        normalized = [normalize_label_name(x) for x in labels]
        if len(normalized) != len(set(normalized)):
            raise ValueError(f"Label group '{group_name}' has duplicate labels: {labels}")

    if not groups["pathology"]:
        raise ValueError("Pathology label group must not be empty.")


def resolve_pathology_columns(columns: Sequence[str]) -> List[str]:
    """Return available pathology columns from a column list."""
    col_set = {normalize_label_name(c) for c in columns}
    return [c for c in PATHOLOGY_LABELS if c in col_set]


def validate_manifest_columns(
    columns: Sequence[str],
    *,
    require_base: bool = True,
    require_pathology: bool = False,
) -> None:
    """Validate core Galar manifest columns.

    Validation is intentionally permissive for optional groups (section/technical)
    because official raw CSVs may omit some groups.
    """
    validate_label_group_definitions()
    col_set = {normalize_label_name(c) for c in columns}

    if require_base:
        required = ["study_id", "frame_idx", "frame_path"]
        missing = [c for c in required if c not in col_set]
        if missing:
            raise ValueError(f"Manifest missing required base columns: {missing}")

    if require_pathology:
        pathology_cols = resolve_pathology_columns(col_set)
        if not pathology_cols and "has_any_pathology" not in col_set:
            raise ValueError(
                "Manifest must include at least one pathology label column or "
                "'has_any_pathology'."
            )


def get_task_label_names(task_name: str) -> List[str]:
    """Return output label names for train-time task names."""
    schema = get_train_task_schema(task_name)
    return list(schema["target_columns"])


def get_official_task_schema(task_name: str) -> Mapping[str, object]:
    """Return schema for one official publication task folder name."""
    task = normalize_label_name(task_name)
    if task not in OFFICIAL_TASK_TO_LABELS:
        known = ", ".join(sorted(OFFICIAL_TASK_TO_LABELS))
        raise ValueError(f"Unknown official task '{task_name}'. Known: {known}")

    labels = OFFICIAL_TASK_TO_LABELS[task]
    return {
        "task_name": task,
        "task_type": OFFICIAL_TASK_TO_TYPE[task],
        "target_columns": list(labels),
        "num_outputs": 1 if OFFICIAL_TASK_TO_TYPE[task] == "binary" else len(labels),
    }


def get_official_task_schemas() -> Dict[str, Mapping[str, object]]:
    """Return all official task schemas keyed by normalized task name."""
    return {k: get_official_task_schema(k) for k in sorted(OFFICIAL_TASK_TO_LABELS)}


def normalize_train_task_name(task_name: str) -> str:
    """Normalize train-time task name and resolve optional aliases."""
    normalized = normalize_label_name(task_name)
    return TRAIN_TASK_ALIASES.get(normalized, normalized)


def get_train_task_schema(task_name: str) -> Mapping[str, object]:
    """Return schema for one train-time task name.

    This includes all official tasks plus additional internal tasks:
    - anomaly_binary
    - corrected_anomaly_binary
    - pathology_multilabel
    - pathology_fine_mvp
    - pathology_coarse_mvp
    """
    task = normalize_train_task_name(task_name)
    if task not in TRAIN_TASK_TO_LABELS:
        known = ", ".join(sorted(TRAIN_TASK_TO_LABELS))
        raise ValueError(f"Unknown train task '{task_name}'. Known: {known}")

    labels = TRAIN_TASK_TO_LABELS[task]
    task_type = TRAIN_TASK_TO_TYPE[task]
    return {
        "task_name": task,
        "task_type": task_type,
        "target_columns": list(labels),
        "num_outputs": 1 if task_type == "binary" else len(labels),
    }


def get_train_task_schemas() -> Dict[str, Mapping[str, object]]:
    """Return all train-time task schemas keyed by canonical train task names."""
    return {k: get_train_task_schema(k) for k in sorted(TRAIN_TASK_TO_LABELS)}


def get_split_task_schema(
    task_name: str,
    *,
    allow_train_task_fallback: bool = True,
) -> Mapping[str, object]:
    """Return schema for split-folder task names.

    Priority:
    1) official publication task schema
    2) train-time task schema fallback (optional), for local split variants
       such as anomaly_binary/pathology_multilabel directories.
    """
    task = normalize_label_name(task_name)
    if task in OFFICIAL_TASK_TO_LABELS:
        schema = dict(get_official_task_schema(task))
        schema["schema_source"] = "official"
        return schema

    if allow_train_task_fallback:
        train_task = normalize_train_task_name(task)
        if train_task in TRAIN_TASK_TO_LABELS:
            schema = dict(get_train_task_schema(train_task))
            schema["schema_source"] = "train_fallback"
            return schema

    known_official = ", ".join(sorted(OFFICIAL_TASK_TO_LABELS))
    if allow_train_task_fallback:
        known_train = ", ".join(sorted(TRAIN_TASK_TO_LABELS))
        raise ValueError(
            f"Unknown split task '{task_name}'. "
            f"Known official tasks: {known_official}. "
            f"Known train-time tasks: {known_train}."
        )
    raise ValueError(
        f"Unknown split task '{task_name}'. Known official tasks: {known_official}."
    )

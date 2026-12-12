"""Task adapters mapping full Galar labels to task-specific targets."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from vcebench.utils.galar_schema import get_label_groups, get_task_label_names, get_train_task_schema


def _as_float(value: object, *, column_name: str, strict: bool = True) -> float:
    if value is None:
        if strict:
            raise ValueError(f"Column '{column_name}' is missing/null.")
        return 0.0

    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
        if strict and not np.isfinite(out):
            raise ValueError(f"Column '{column_name}' contains non-finite value: {value!r}")
        return out

    text = str(value).strip().lower()
    if text in {"", "nan", "none", "null"}:
        if strict:
            raise ValueError(f"Column '{column_name}' is empty/null.")
        return 0.0
    if text in {"1", "true", "yes", "y", "positive", "pos"}:
        return 1.0
    if text in {"0", "false", "no", "n", "negative", "neg"}:
        return 0.0

    try:
        return float(text)
    except ValueError:
        if strict:
            raise ValueError(f"Column '{column_name}' contains non-numeric value: {value!r}")
        return 0.0


def _require_columns(row: Dict, columns: List[str], *, context: str) -> None:
    if not columns:
        raise ValueError(f"Label column list is empty for context='{context}'.")
    missing = [name for name in columns if name not in row]
    if missing:
        raise ValueError(f"Missing required columns for {context}: {missing}")


def _multilabel_from_columns(row: Dict, columns: List[str], *, context: str) -> np.ndarray:
    _require_columns(row=row, columns=columns, context=context)
    values = np.asarray(
        [_as_float(row.get(name), column_name=name, strict=True) for name in columns],
        dtype=np.float32,
    )
    return (values > 0).astype(np.float32)


def _multiclass_from_columns(row: Dict, columns: List[str], fallback_key: str, *, context: str) -> int:
    _require_columns(row=row, columns=columns, context=context)
    values = np.asarray(
        [_as_float(row.get(name), column_name=name, strict=True) for name in columns],
        dtype=np.float32,
    )

    if values.size > 0 and float(values.max()) > 0:
        return int(np.argmax(values))

    fallback_value = str(row.get(fallback_key, "")).strip().lower()
    if not fallback_value:
        raise ValueError(
            f"Cannot derive multiclass target for {context}: no positive one-hot and empty '{fallback_key}'."
        )

    names = [name.lower() for name in columns]
    if fallback_value in names:
        return int(names.index(fallback_value))
    raise ValueError(
        f"Fallback value '{fallback_value}' from '{fallback_key}' not in {names}"
    )


def build_anomaly_binary_target(row: Dict) -> np.ndarray:
    """Return anomaly target: positive if any pathology label is positive."""
    if "anomaly_binary" in row:
        label = int(_as_float(row.get("anomaly_binary"), column_name="anomaly_binary", strict=True) > 0)
        return np.asarray([float(label)], dtype=np.float32)

    if "has_any_pathology" in row:
        label = int(_as_float(row.get("has_any_pathology"), column_name="has_any_pathology", strict=True) > 0)
        return np.asarray([float(label)], dtype=np.float32)

    pathology_cols = get_label_groups()["pathology"]
    _require_columns(row=row, columns=pathology_cols, context="anomaly_binary")
    values = np.asarray(
        [_as_float(row.get(name), column_name=name, strict=True) for name in pathology_cols],
        dtype=np.float32,
    )
    label = int(np.any(values > 0))
    return np.asarray([float(label)], dtype=np.float32)


def build_pathology_multilabel_target(row: Dict) -> np.ndarray:
    """Return pathology multilabel target vector."""
    pathology_cols = get_label_groups()["pathology"]
    return _multilabel_from_columns(row=row, columns=pathology_cols, context="pathology_multilabel")


def build_pathology_coarse_mvp_target(row: Dict) -> np.ndarray:
    """Return MVP coarse pathology target: [blood_related, nonblood]."""
    return _multilabel_from_columns(
        row=row,
        columns=["y_blood_related", "y_nonblood"],
        context="pathology_coarse_mvp",
    )


def build_section_multiclass_target(row: Dict) -> int:
    """Return section multiclass class index."""
    section_cols = get_label_groups()["section"]
    return _multiclass_from_columns(
        row=row,
        columns=section_cols,
        fallback_key="section_class",
        context="section_multiclass",
    )


def build_technical_multiclass_target(row: Dict) -> int:
    """Return technical multiclass class index."""
    tech_cols = get_label_groups()["technical_multiclass"]
    return _multiclass_from_columns(
        row=row,
        columns=tech_cols,
        fallback_key="view_class",
        context="technical_multiclass",
    )


def build_technical_multilabel_target(row: Dict) -> np.ndarray:
    """Return technical multilabel target vector."""
    tech_cols = get_label_groups()["technical_multilabel"]
    return _multilabel_from_columns(row=row, columns=tech_cols, context="technical_multilabel")


def build_named_binary_target(row: Dict, task_label_name: str) -> np.ndarray:
    """Return one-dimensional binary target for a specific task label column."""
    label = str(task_label_name).strip()
    if not label:
        raise ValueError("task_label_name must not be empty")
    if label not in row:
        raise ValueError(f"Missing required binary target column: '{label}'")
    value = _as_float(row.get(label), column_name=label, strict=True)
    return np.asarray([float(value > 0)], dtype=np.float32)


def get_task_spec(task_name: str) -> Dict:
    """Return task metadata for dataset/model/loss dispatch."""
    schema = dict(get_train_task_schema(task_name))
    task = str(schema["task_name"])
    task_type = str(schema["task_type"])
    labels = get_task_label_names(task)
    spec = {
        "task_name": task,
        "task_type": task_type,
        "num_outputs": int(schema["num_outputs"]),
        "label_names": labels,
    }
    if task_type in {"binary", "multilabel"}:
        spec["loss_type"] = "bce"
        spec["default_threshold"] = 0.5
    elif task_type == "multiclass":
        spec["loss_type"] = "ce"
    else:
        known_types = {"binary", "multiclass", "multilabel"}
        raise ValueError(f"Unsupported task_type='{task_type}', expected one of {sorted(known_types)}")
    return spec

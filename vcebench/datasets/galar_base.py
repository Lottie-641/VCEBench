"""Common base dataset for Galar frame/clip tasks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from torch.utils.data import Dataset

from vcebench.datasets.galar_tasks import (
    build_anomaly_binary_target,
    build_named_binary_target,
    build_pathology_coarse_mvp_target,
    build_pathology_multilabel_target,
    build_section_multiclass_target,
    build_technical_multiclass_target,
    build_technical_multilabel_target,
    get_task_spec,
)
from vcebench.utils.galar_tar_io import (
    build_galar_tar_member_path,
    resolve_galar_tar_path,
)
from vcebench.utils.galar_schema import (
    BASE_MANIFEST_COLUMNS,
    DERIVED_COLUMNS,
    SPLIT_META_COLUMNS,
    get_all_labels,
    get_label_groups,
    normalize_label_name,
    resolve_pathology_columns,
    validate_manifest_columns,
)


class GalarBaseDataset(Dataset):
    """Base dataset that keeps full label vector + task target + metadata."""

    def __init__(
        self,
        manifest_csv,
        task_name,
        transform=None,
        filter_mode=None,
        return_full_label_vec=True,
    ) -> None:
        if isinstance(manifest_csv, pd.DataFrame):
            self._manifest_df_input = manifest_csv.copy()
            self.manifest_csv = None
            self.manifest_source = "<in-memory-dataframe>"
        else:
            self._manifest_df_input = None
            self.manifest_csv = Path(manifest_csv).resolve()
            self.manifest_source = str(self.manifest_csv)
        self.task_name = str(task_name)
        self.transform = transform
        self.filter_mode = filter_mode
        self.return_full_label_vec = bool(return_full_label_vec)

        self.task_spec = get_task_spec(self.task_name)
        self.df = self.filter_rows(self.load_manifest())
        self.df = self.df.reset_index(drop=True)

        if self.df.empty:
            raise ValueError(f"Dataset is empty after filtering: {self.manifest_source}")

        self._validate_task_columns(self.df)
        self.full_label_names = self._resolve_full_label_names(self.df)

    def _normalize_manifest_df(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        normalized_cols = [normalize_label_name(c) for c in out.columns]
        if len(normalized_cols) != len(set(normalized_cols)):
            dup = sorted({c for c in normalized_cols if normalized_cols.count(c) > 1})
            raise ValueError(f"Manifest contains duplicate columns after normalization: {dup}")
        if list(out.columns) != normalized_cols:
            out = out.rename(columns=dict(zip(out.columns, normalized_cols)))

        if "study_id" not in out.columns and "video_id" in out.columns:
            out = out.rename(columns={"video_id": "study_id"})

        if "frame_path" not in out.columns and "frame_name" in out.columns:
            if "tar_path" in out.columns:
                out["frame_path"] = [
                    build_galar_tar_member_path(tar_path, frame_name)
                    for tar_path, frame_name in zip(out["tar_path"].tolist(), out["frame_name"].tolist())
                ]
            elif "tar_file" in out.columns:
                dataset_root = self._infer_dataset_root_from_manifest()
                if dataset_root is not None:
                    out["tar_path"] = [
                        resolve_galar_tar_path(dataset_root, tar_file).resolve().as_posix()
                        for tar_file in out["tar_file"].tolist()
                    ]
                    out["frame_path"] = [
                        build_galar_tar_member_path(tar_path, frame_name)
                        for tar_path, frame_name in zip(out["tar_path"].tolist(), out["frame_name"].tolist())
                    ]
                else:
                    out["frame_path"] = [
                        build_galar_tar_member_path(tar_file, frame_name)
                        for tar_file, frame_name in zip(out["tar_file"].tolist(), out["frame_name"].tolist())
                    ]

        return out

    def _infer_dataset_root_from_manifest(self) -> Path | None:
        if self.manifest_csv is None:
            return None

        for parent in [self.manifest_csv.parent, *self.manifest_csv.parents]:
            if (parent / "raw_data").is_dir():
                return parent
        return None

    def load_manifest(self) -> pd.DataFrame:
        """Load manifest CSV into DataFrame and validate minimal schema."""
        if self._manifest_df_input is not None:
            df = self._manifest_df_input.copy()
        else:
            if self.manifest_csv is None or not self.manifest_csv.exists():
                raise FileNotFoundError(f"manifest_csv not found: {self.manifest_csv}")
            df = pd.read_csv(self.manifest_csv)
        if df.empty:
            raise ValueError(f"manifest_csv is empty: {self.manifest_source}")

        df = self._normalize_manifest_df(df)

        if "study_id" in df.columns:
            df["study_id"] = df["study_id"].astype(str)

        if "frame_idx" in df.columns:
            df["frame_idx"] = pd.to_numeric(df["frame_idx"], errors="coerce")
            if df["frame_idx"].isna().any():
                raise ValueError("Manifest contains non-numeric frame_idx values.")
            df["frame_idx"] = df["frame_idx"].astype(int)

        require_pathology = self.task_spec["task_name"] in {"anomaly_binary", "pathology_multilabel"}
        validate_manifest_columns(df.columns, require_base=True, require_pathology=require_pathology)
        return df

    def filter_rows(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply optional filtering policy while keeping API stable."""
        mode = None if self.filter_mode is None else str(self.filter_mode).strip().lower()
        if not mode:
            return df

        if mode == "clean_negative":
            if "is_clean_negative" not in df.columns:
                raise ValueError("filter_mode='clean_negative' requires column is_clean_negative")
            return df[df["is_clean_negative"].astype(int) == 1]

        if mode == "pathology_positive":
            if "has_any_pathology" in df.columns:
                return df[df["has_any_pathology"].astype(int) == 1]

            pathology_cols = resolve_pathology_columns(df.columns)
            if not pathology_cols:
                raise ValueError(
                    "filter_mode='pathology_positive' requires has_any_pathology or pathology columns."
                )
            pos_mask = (df[pathology_cols].to_numpy(dtype=float).max(axis=1) > 0)
            return df[pos_mask]

        raise ValueError(f"Unsupported filter_mode='{self.filter_mode}'")

    def _validate_task_columns(self, df: pd.DataFrame) -> None:
        """Validate required columns for the selected task before training/eval."""
        task = self.task_spec["task_name"]
        task_type = self.task_spec["task_type"]
        cols = set(df.columns)
        groups = get_label_groups()

        if task == "anomaly_binary":
            if "has_any_pathology" in cols:
                return
            pathology_cols = [c for c in groups["pathology"] if c in cols]
            if not pathology_cols:
                raise ValueError(
                    "Manifest must contain has_any_pathology or at least one pathology label column "
                    "for anomaly_binary task."
                )
            return

        if task == "pathology_multilabel":
            missing = [c for c in groups["pathology"] if c not in cols]
            if missing:
                raise ValueError(
                    "Manifest is missing pathology columns required for pathology_multilabel: "
                    f"{missing}"
                )
            return

        if task == "pathology_coarse_mvp":
            missing = [c for c in ["y_blood_related", "y_nonblood"] if c not in cols]
            if missing:
                raise ValueError(
                    "Manifest is missing coarse pathology columns required for pathology_coarse_mvp: "
                    f"{missing}"
                )
            return

        if task == "section":
            missing = [c for c in groups["section"] if c not in cols]
            if missing:
                raise ValueError(
                    "Manifest is missing section columns required for section task: "
                    f"{missing}"
                )
            return

        if task == "technical_multiclass":
            missing = [c for c in groups["technical_multiclass"] if c not in cols]
            if missing:
                raise ValueError(
                    "Manifest is missing technical multiclass columns required for technical_multiclass: "
                    f"{missing}"
                )
            return

        if task == "technical_multilabel":
            missing = [c for c in groups["technical_multilabel"] if c not in cols]
            if missing:
                raise ValueError(
                    "Manifest is missing technical multilabel columns required for technical_multilabel: "
                    f"{missing}"
                )
            return

        if task_type == "binary":
            if task not in cols:
                raise ValueError(
                    f"Manifest is missing binary target column '{task}' required for task '{task}'."
                )
            return

    def _resolve_full_label_names(self, df: pd.DataFrame) -> List[str]:
        canonical = [name for name in get_all_labels() if name in df.columns]

        excluded = set(BASE_MANIFEST_COLUMNS + DERIVED_COLUMNS + SPLIT_META_COLUMNS)
        excluded.update(
            {
                "anchor_idx",
                "start_idx",
                "end_idx",
                "clip_len",
                "temporal_stride",
                "anchor_stride",
                "sample_mode",
                "center_frame_path",
                "path",
                "pool",
                "y_blood_related",
                "y_nonblood",
                "y_abnormal_any",
                "source_label_csv",
                "source_split_csv",
                "official_path",
                "study_id_from_split",
                "frame_name_from_split",
                "join_study_id",
            }
        )

        extras = [
            c
            for c in df.columns
            if c not in excluded and c not in canonical and pd.api.types.is_numeric_dtype(df[c])
        ]
        return [*canonical, *extras]

    def build_full_label_vec(self, row) -> np.ndarray:
        """Build full-label vector from canonical and extra numeric columns."""
        values = [float(row.get(name, 0.0)) for name in self.full_label_names]
        return np.asarray(values, dtype=np.float32)

    def build_task_target(self, row):
        """Build task-specific target from one row dict-like object."""
        task = self.task_spec["task_name"]
        row_dict = dict(row)

        if task == "anomaly_binary":
            return build_anomaly_binary_target(row_dict)
        if task == "pathology_multilabel":
            return build_pathology_multilabel_target(row_dict)
        if task == "pathology_coarse_mvp":
            return build_pathology_coarse_mvp_target(row_dict)
        if task == "section":
            return build_section_multiclass_target(row_dict)
        if task == "technical_multiclass":
            return build_technical_multiclass_target(row_dict)
        if task == "technical_multilabel":
            return build_technical_multilabel_target(row_dict)

        if self.task_spec["task_type"] == "binary":
            return build_named_binary_target(row_dict, task_label_name=task)

        raise ValueError(f"Unsupported task_name='{task}'")

    def build_meta(self, row) -> Dict[str, Any]:
        """Build sample metadata dictionary."""
        data = dict(row)
        meta = {
            "study_id": str(data.get("study_id", "")),
            "frame_idx": int(data.get("frame_idx", -1)),
            "frame_name": str(data.get("frame_name", "")),
            "frame_path": str(data.get("frame_path", "")),
        }

        for key in ("task_name", "split_id", "subset", "path", "official_path", "tar_file", "tar_path", "pool"):
            if key in data:
                meta[key] = data[key]

        for key in ("anchor_idx", "start_idx", "end_idx", "center_frame_path"):
            if key in data:
                meta[key] = data[key]

        for key in (
            "blood",
            "active_bleeding",
            "angiectasia",
            "erosion",
            "erythema",
            "polyp",
            "ulcer",
            "y_blood_related",
            "y_nonblood",
            "y_abnormal_any",
        ):
            if key in data:
                meta[key] = data[key]

        for key in DERIVED_COLUMNS:
            if key in data:
                meta[key] = data[key]

        return meta

    def __len__(self) -> int:
        return int(len(self.df))

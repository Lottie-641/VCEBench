"""Shared runtime-data path helpers for benchmark prepare/train/eval scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd
from vcebench.utils.galar_schema import normalize_label_name


def resolve_galar_runtime_dir(
    *,
    modality: str,
    task_name: str,
    split_id: str,
    runtime_dir: Optional[Path] = None,
    runtime_root: Optional[Path] = None,
) -> Path:
    """Resolve canonical runtime directory for prepared Galar data."""
    if runtime_dir is not None:
        return Path(runtime_dir).resolve()

    task = normalize_label_name(str(task_name).strip())
    sid = str(split_id).strip()
    if sid.isdigit():
        sid = f"split_{sid}"
    sid = sid.lower()
    base = Path(runtime_root) if runtime_root is not None else Path("manifests/runtime/galar")
    return (base / str(modality).strip().lower() / task / sid).resolve()


def _require_paths(paths: Iterable[Path], *, hint: str = "") -> None:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        extra = f" Hint: {hint}" if hint else ""
        raise FileNotFoundError(f"Missing required runtime files: {missing}.{extra}")


def galar_2d_runtime_paths(runtime_dir: Path) -> Dict[str, Path]:
    base = Path(runtime_dir).resolve()
    return {
        "train_csv": base / "train.csv",
        "val_csv": base / "val.csv",
        "test_csv": base / "test.csv",
        "train_ann": base / "train.txt",
        "val_ann": base / "val.txt",
        "test_ann": base / "test.txt",
        "meta": base / "meta.json",
    }


def galar_3d_runtime_paths(runtime_dir: Path) -> Dict[str, Path]:
    base = Path(runtime_dir).resolve()
    return {
        "train_frame_csv": base / "train_frame.csv",
        "val_frame_csv": base / "val_frame.csv",
        "test_frame_csv": base / "test_frame.csv",
        "train_clip_csv": base / "train_clip.csv",
        "val_clip_csv": base / "val_clip.csv",
        "test_clip_csv": base / "test_clip.csv",
        "meta": base / "meta.json",
    }


def load_prepared_galar_2d_subset(
    runtime_dir: Path,
    subset: str,
    *,
    require_ann: bool = True,
) -> Tuple[Optional[Path], Path, pd.DataFrame]:
    subset_key = str(subset).strip().lower()
    if subset_key not in {"train", "val", "test"}:
        raise ValueError(f"subset must be one of train/val/test, got: {subset}")

    paths = galar_2d_runtime_paths(runtime_dir)
    ann_path = paths[f"{subset_key}_ann"]
    csv_path = paths[f"{subset_key}_csv"]
    required = [csv_path]
    if bool(require_ann):
        required.append(ann_path)
    _require_paths(
        required,
        hint=(
            "Prepared Galar runtime manifests are legacy artifacts. "
            f"Expected files under {Path(runtime_dir).resolve()}."
        ),
    )
    df = pd.read_csv(csv_path)
    if df.empty:
        raise RuntimeError(f"Prepared runtime split is empty: {csv_path}")
    ann_out: Optional[Path] = ann_path.resolve() if ann_path.exists() else None
    return ann_out, csv_path.resolve(), df


def load_prepared_galar_3d_info(runtime_dir: Path) -> Dict[str, Dict[str, object]]:
    paths = galar_3d_runtime_paths(runtime_dir)
    required = [
        paths["train_frame_csv"],
        paths["val_frame_csv"],
        paths["test_frame_csv"],
        paths["train_clip_csv"],
        paths["val_clip_csv"],
        paths["test_clip_csv"],
    ]
    _require_paths(
        required,
        hint=(
            "Prepared Galar runtime manifests are legacy artifacts. "
            f"Expected files under {Path(runtime_dir).resolve()}."
        ),
    )

    out: Dict[str, Dict[str, object]] = {}
    for subset in ("train", "val", "test"):
        frame_csv = paths[f"{subset}_frame_csv"]
        clip_csv = paths[f"{subset}_clip_csv"]
        clip_df = pd.read_csv(clip_csv)
        out[subset] = {
            "frame_csv": frame_csv.resolve(),
            "clip_csv": clip_csv.resolve(),
            "num_rows": int(len(clip_df)),
            "num_studies": int(clip_df["study_id"].nunique()) if "study_id" in clip_df.columns else -1,
        }
    return out


def require_prepared_runtime_dir(runtime_dir: Path, *, dataset: str, modality: str) -> Path:
    path = Path(runtime_dir).resolve()
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared runtime directory not found: {path}. "
            f"Run prepare script for dataset={dataset} modality={modality} first."
        )
    return path

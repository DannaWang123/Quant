from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


INDEX_COLUMNS = ["row_id", "time_id", "asset_id"]
TARGET_COLUMN = "target"
WEIGHT_COLUMN = "weight"
MISSING_COUNT_COLUMN = "missing_count"
ALL_FEATURES_MISSING_COLUMN = "all_features_missing"


def load_manifest_files(data_root: str | Path, split: str) -> list[Path]:
    data_root = Path(data_root)
    manifest_path = data_root / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = manifest.get("files", {}).get(split, [])
        if files:
            return [data_root / str(file) for file in files]
    return sorted((data_root / split).glob("*.parquet"))


def infer_feature_columns(path: str | Path) -> list[str]:
    schema = pq.ParquetFile(path).schema_arrow
    return [name for name in schema.names if str(name).startswith("feature_")]


def model_feature_columns(raw_feature_columns: list[str]) -> list[str]:
    return [*raw_feature_columns, MISSING_COUNT_COLUMN, ALL_FEATURES_MISSING_COLUMN]


def feature_matrix_with_missing_indicators(frame: pd.DataFrame, raw_feature_columns: list[str]) -> np.ndarray:
    raw = frame.loc[:, raw_feature_columns].to_numpy(dtype=np.float32, copy=True)
    missing_count = np.isnan(raw).sum(axis=1).astype(np.float32, copy=False)
    all_features_missing = (missing_count == len(raw_feature_columns)).astype(np.float32, copy=False)
    return np.column_stack((raw, missing_count, all_features_missing)).astype(np.float32, copy=False)


def partition_indices(value: str) -> list[int]:
    indices: list[int] = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            start = int(left)
            stop = int(right)
            if stop < start:
                raise ValueError(f"invalid partition range: {part}")
            indices.extend(range(start, stop + 1))
        else:
            indices.append(int(part))
    return indices


def select_partitions(files: list[Path], spec: str) -> list[Path]:
    selected = []
    for idx in partition_indices(spec):
        if idx < 0 or idx >= len(files):
            raise IndexError(f"partition index {idx} out of range for {len(files)} files")
        selected.append(files[idx])
    if not selected:
        raise ValueError("no partitions selected")
    return selected


def read_parquet_limited(
    paths: Iterable[str | Path],
    columns: list[str],
    *,
    max_rows: int | None = None,
    batch_size: int = 65536,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    remaining = max_rows
    for path in paths:
        parquet_file = pq.ParquetFile(path)
        for batch in parquet_file.iter_batches(columns=columns, batch_size=batch_size):
            if remaining is not None and remaining <= 0:
                break
            table = pa.Table.from_batches([batch])
            frame = table.to_pandas(split_blocks=True, self_destruct=True)
            if remaining is not None and len(frame) > remaining:
                frame = frame.iloc[:remaining].copy()
            frames.append(frame)
            if remaining is not None:
                remaining -= len(frame)
        if remaining is not None and remaining <= 0:
            break
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


def finite_float_array(values: object, *, dtype: np.dtype = np.float32) -> np.ndarray:
    array = np.asarray(values, dtype=dtype)
    if array.ndim != 1:
        array = array.reshape(-1)
    invalid = ~np.isfinite(array)
    if invalid.any():
        array = array.copy()
        array[invalid] = 0.0
    return array


def weighted_zero_mean_r2(y_true: np.ndarray, y_pred: np.ndarray, weight: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    denominator = np.sum(weight * y_true * y_true)
    if not np.isfinite(denominator) or denominator <= 0:
        return 0.0
    numerator = np.sum(weight * (y_true - y_pred) ** 2)
    if not np.isfinite(numerator):
        return 0.0
    return float(1.0 - numerator / denominator)


def clean_prediction(values: object, *, lower: float | None = None, upper: float | None = None) -> np.ndarray:
    prediction = finite_float_array(values, dtype=np.float64)
    if lower is not None or upper is not None:
        lo = -np.inf if lower is None else float(lower)
        hi = np.inf if upper is None else float(upper)
        prediction = np.clip(prediction, lo, hi)
    invalid = ~np.isfinite(prediction)
    if invalid.any():
        prediction = prediction.copy()
        prediction[invalid] = 0.0
    return prediction.astype(np.float64, copy=False)


def time_bucket_scores(
    time_id: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    weight: np.ndarray,
    *,
    n_buckets: int = 10,
) -> list[dict[str, float | int]]:
    time_id = np.asarray(time_id)
    unique_times = np.unique(time_id)
    if len(unique_times) == 0:
        return []
    buckets = np.array_split(unique_times, min(n_buckets, len(unique_times)))
    scores: list[dict[str, float | int]] = []
    for bucket in buckets:
        if len(bucket) == 0:
            continue
        mask = (time_id >= bucket[0]) & (time_id <= bucket[-1])
        scores.append(
            {
                "time_id_min": int(bucket[0]),
                "time_id_max": int(bucket[-1]),
                "rows": int(mask.sum()),
                "score": weighted_zero_mean_r2(y_true[mask], y_pred[mask], weight[mask]),
            }
        )
    return scores


def write_json(path: str | Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: str | Path) -> object:
    return json.loads(Path(path).read_text(encoding="utf-8"))

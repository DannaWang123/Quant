from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from utils import (
    TARGET_COLUMN,
    WEIGHT_COLUMN,
    clean_prediction,
    feature_matrix_with_missing_indicators,
    infer_feature_columns,
    load_manifest_files,
    model_feature_columns,
    read_parquet_limited,
    select_partitions,
    time_bucket_scores,
    weighted_zero_mean_r2,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the XGBoost baseline strategy.")  # 创建命令行参数解析器，并说明脚本用途

    parser.add_argument("--release-root", default="public_release_20260630/data")  # 官方数据目录
    parser.add_argument("--model-dir", default="xgb_strategy/model")  # 模型输出目录
    parser.add_argument("--feature-list", default=None)  # 可选 JSON 白名单；未传入时使用全部 feature_* 因子
    parser.add_argument("--train-partitions", default="0-6")  
    parser.add_argument("--valid-partitions", default="7-8")  
    parser.add_argument("--max-train-rows", type=int, default=None)  # None 表示读取所选训练分区的全部行
    parser.add_argument("--max-valid-rows", type=int, default=None)  
    parser.add_argument("--use-external-memory", action="store_true")  # 启用 XGBoost 外存模式
    parser.add_argument("--batch-size", type=int, default=65536)  # 分批读取 parquet 的批大小；越大越快但更占内存
    parser.add_argument("--cache-prefix", default="xgb_strategy/model/cache/xgb_cache")  # 存放 XGBoost 中间缓存
    parser.add_argument("--num-boost-round", type=int, default=3000)  # 最多训练多少棵树
    parser.add_argument("--early-stopping-rounds", type=int, default=100)  # 验证集早停
    parser.add_argument("--max-depth", type=int, default=6)  # 每棵树最大深度
    parser.add_argument("--learning-rate", type=float, default=0.03)  # 学习率越小训练更稳
    parser.add_argument("--subsample", type=float, default=0.8)  # 每轮训练采样多少比例的样本，用于降低过拟合
    parser.add_argument("--colsample-bytree", type=float, default=0.8)  # 每棵树采样多少比例的特征，用于降低过拟合
    parser.add_argument("--min-child-weight", type=float, default=50.0)  # 叶子节点最小样本权重和；越大模型越保守
    parser.add_argument("--reg-alpha", type=float, default=0.0)  # L1 正则强度，用于稀疏化和抑制过拟合
    parser.add_argument("--reg-lambda", type=float, default=5.0)  # L2 正则强度，用于抑制过拟合
    parser.add_argument("--nthread", type=int, default=4)  # XGBoost 使用的 CPU 线程数
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])  # 训练设备cpu/gpu
    parser.add_argument("--max-bin", type=int, default=256)  # hist 算法的分箱数量；越大越精细但更占内存
    parser.add_argument("--seed", type=int, default=20260711)  # 随机种子，保证实验尽量可复现

    parser.add_argument("--verbose-eval", type=int, default=50)  # XGBoost 每隔多少轮在终端打印一次评估指标
    parser.add_argument("--progress-log", default=None)  # 进度日志文件路径；None 时默认写到 model-dir/training_progress.jsonl
    parser.add_argument("--progress-interval-seconds", type=float, default=30.0)  # 读取数据时，每隔多少秒至少输出一次进度
    parser.add_argument("--progress-interval-batches", type=int, default=50)  # 读取数据时，每隔多少个 batch 输出一次进度
    parser.add_argument("--progress-interval-rounds", type=int, default=10)  # 训练时，每隔多少轮输出一次自定义进度
    parser.add_argument("--checkpoint-interval-rounds", type=int, default=0)  # 每隔多少轮保存一次 checkpoint；0 表示关闭
    parser.add_argument("--checkpoint-dir", default=None)  # checkpoint 输出目录；None 时默认使用 model-dir/checkpoints

    parser.add_argument("--skip-train-prediction", action="store_true")  # 跳过训练集预测和 train_score 计算，节省全量训练后的时间
    parser.add_argument("--disable-prediction-clip", action="store_true")  # 关闭预测值裁剪
    parser.add_argument("--clip-lower-quantile", type=float, default=0.005)  # 预测裁剪下分位数，默认裁掉最低 0.5% 极端值
    parser.add_argument("--clip-upper-quantile", type=float, default=0.995)  # 预测裁剪上分位数，默认裁掉最高 0.5% 极端值

    return parser.parse_args()  # 解析命令行参数并返回 Namespace 对象

def emit_progress(log_path: str | Path | None, event: str, **fields: object) -> None:
    payload = {
        "event": event,
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        **fields,
    }
    line = json.dumps(payload, ensure_ascii=False)
    print(line, flush=True)
    if log_path:
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")


def parquet_row_count(paths: list[Path], max_rows: int | None = None) -> int:
    total = 0
    for path in paths:
        total += pq.ParquetFile(path).metadata.num_rows
        if max_rows is not None and total >= max_rows:
            return int(max_rows)
    return int(total)


def progress_percent(done: int, total: int | None) -> float | None:
    if total is None or total <= 0:
        return None
    return round(min(100.0, 100.0 * done / total), 4)


def require_xgboost():
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise SystemExit("xgboost is not installed. Install it before running train.py.") from exc
    return xgb


def load_feature_list(path: str | Path | None, available_columns: list[str]) -> list[str]:
    if path is None:
        return available_columns
    feature_path = Path(path)
    if not feature_path.exists():
        raise FileNotFoundError(f"feature list not found: {feature_path}")
    with feature_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list) or not all(isinstance(item, str) for item in payload):
        raise ValueError("--feature-list must point to a JSON array of feature column names")
    seen: set[str] = set()
    selected: list[str] = []
    for column in payload:
        if column in seen:
            continue
        seen.add(column)
        selected.append(column)
    available = set(available_columns)
    invalid = [column for column in selected if column not in available]
    if invalid:
        raise ValueError(f"--feature-list contains columns not present in train schema: {invalid[:10]}")
    if not selected:
        raise ValueError("--feature-list resolved to an empty feature set")
    return selected


def target_array(frame) -> np.ndarray:
    return np.nan_to_num(frame[TARGET_COLUMN].to_numpy(dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)


def weight_array(frame) -> np.ndarray:
    weight = np.nan_to_num(frame[WEIGHT_COLUMN].to_numpy(dtype=np.float32, copy=True), nan=0.0, posinf=0.0, neginf=0.0)
    return np.maximum(weight, 0.0)


def predict_with_best_iteration(xgb, booster, dmatrix):
    best_iteration = getattr(booster, "best_iteration", None)
    if best_iteration is not None and isinstance(best_iteration, int) and best_iteration >= 0:
        return booster.predict(dmatrix, iteration_range=(0, best_iteration + 1))
    return booster.predict(dmatrix)


class ParquetDataIter:
    def __init__(
        self,
        xgb,
        paths: list[Path],
        raw_feature_columns: list[str],
        model_feature_columns_: list[str],
        *,
        max_rows: int | None,
        batch_size: int,
        cache_prefix: str,
        split_name: str,
        progress_log: str | Path | None,
        progress_interval_seconds: float,
        progress_interval_batches: int,
    ):
        self.xgb = xgb
        self.paths = paths
        self.raw_feature_columns = raw_feature_columns
        self.model_feature_columns = model_feature_columns_
        self.max_rows = max_rows
        self.batch_size = batch_size
        self.columns = [WEIGHT_COLUMN, TARGET_COLUMN, *raw_feature_columns]
        self.split_name = split_name
        self.progress_log = progress_log
        self.progress_interval_seconds = progress_interval_seconds
        self.progress_interval_batches = max(1, progress_interval_batches)
        self.total_rows = parquet_row_count(paths, max_rows=max_rows)
        Path(cache_prefix).parent.mkdir(parents=True, exist_ok=True)
        self._file_index = 0
        self._batch_iter = None
        self._rows_read = 0
        self._batches_read = 0
        self._last_progress_time = 0.0
        self._reset_count = 0

    def reset(self) -> None:
        self._file_index = 0
        self._batch_iter = None
        self._rows_read = 0
        self._batches_read = 0
        self._last_progress_time = time.perf_counter()
        self._reset_count += 1
        emit_progress(
            self.progress_log,
            "external_matrix_reset",
            split=self.split_name,
            reset_count=self._reset_count,
            total_rows=self.total_rows,
        )

    def next(self, input_data) -> bool:
        if self.max_rows is not None and self._rows_read >= self.max_rows:
            emit_progress(
                self.progress_log,
                "external_matrix_done",
                split=self.split_name,
                rows_read=self._rows_read,
                total_rows=self.total_rows,
                percent=progress_percent(self._rows_read, self.total_rows),
            )
            return False

        while True:
            if self._batch_iter is None:
                if self._file_index >= len(self.paths):
                    emit_progress(
                        self.progress_log,
                        "external_matrix_done",
                        split=self.split_name,
                        rows_read=self._rows_read,
                        total_rows=self.total_rows,
                        percent=progress_percent(self._rows_read, self.total_rows),
                    )
                    return False
                path = self.paths[self._file_index]
                parquet_file = pq.ParquetFile(path)
                self._batch_iter = parquet_file.iter_batches(columns=self.columns, batch_size=self.batch_size)
                self._file_index += 1
                emit_progress(
                    self.progress_log,
                    "external_matrix_file_start",
                    split=self.split_name,
                    file=path.name,
                    file_index=self._file_index,
                    file_count=len(self.paths),
                    file_rows=int(parquet_file.metadata.num_rows),
                    rows_read=self._rows_read,
                    total_rows=self.total_rows,
                    percent=progress_percent(self._rows_read, self.total_rows),
                )

            try:
                batch = next(self._batch_iter)
            except StopIteration:
                self._batch_iter = None
                continue

            table = pa.Table.from_batches([batch])
            frame = table.to_pandas(split_blocks=True, self_destruct=True)
            if self.max_rows is not None:
                remaining = self.max_rows - self._rows_read
                if len(frame) > remaining:
                    frame = frame.iloc[:remaining].copy()
            self._rows_read += len(frame)
            x = feature_matrix_with_missing_indicators(frame, self.raw_feature_columns)
            y = target_array(frame)
            w = weight_array(frame)
            input_data(data=x, label=y, weight=w, feature_names=self.model_feature_columns)
            self._batches_read += 1
            now = time.perf_counter()
            if (
                self._batches_read == 1
                or self._batches_read % self.progress_interval_batches == 0
                or now - self._last_progress_time >= self.progress_interval_seconds
            ):
                emit_progress(
                    self.progress_log,
                    "external_matrix_batch",
                    split=self.split_name,
                    batches_read=self._batches_read,
                    rows_read=self._rows_read,
                    total_rows=self.total_rows,
                    percent=progress_percent(self._rows_read, self.total_rows),
                )
                self._last_progress_time = now
            return True


def make_external_matrix(
    xgb,
    paths: list[Path],
    raw_feature_columns: list[str],
    model_feature_columns_: list[str],
    *,
    max_rows: int | None,
    batch_size: int,
    cache_prefix: str,
    nthread: int,
    max_bin: int,
    split_name: str,
    progress_log: str | Path | None,
    progress_interval_seconds: float,
    progress_interval_batches: int,
    ref=None,
):
    class _Iter(xgb.DataIter):
        def __init__(self):
            super().__init__(cache_prefix=cache_prefix, on_host=True)
            self.impl = ParquetDataIter(
                xgb,
                paths,
                raw_feature_columns,
                model_feature_columns_,
                max_rows=max_rows,
                batch_size=batch_size,
                cache_prefix=cache_prefix,
                split_name=split_name,
                progress_log=progress_log,
                progress_interval_seconds=progress_interval_seconds,
                progress_interval_batches=progress_interval_batches,
            )

        def reset(self) -> None:
            self.impl.reset()

        def next(self, input_data) -> bool:
            return self.impl.next(input_data)

    return xgb.ExtMemQuantileDMatrix(_Iter(), missing=np.nan, nthread=nthread, max_bin=max_bin, ref=ref)


def read_label_frame(
    paths: list[Path],
    *,
    max_rows: int | None,
    batch_size: int,
    split_name: str,
    progress_log: str | Path | None,
    progress_interval_seconds: float,
    progress_interval_batches: int,
) -> pd.DataFrame:
    columns = ["time_id", WEIGHT_COLUMN, TARGET_COLUMN]
    frames: list[pd.DataFrame] = []
    remaining = max_rows
    total_rows = parquet_row_count(paths, max_rows=max_rows)
    rows_read = 0
    batches_read = 0
    last_progress_time = time.perf_counter()
    emit_progress(progress_log, "label_read_start", split=split_name, total_rows=total_rows)
    for file_index, path in enumerate(paths, start=1):
        parquet_file = pq.ParquetFile(path)
        emit_progress(
            progress_log,
            "label_read_file_start",
            split=split_name,
            file=path.name,
            file_index=file_index,
            file_count=len(paths),
            file_rows=int(parquet_file.metadata.num_rows),
            rows_read=rows_read,
            total_rows=total_rows,
            percent=progress_percent(rows_read, total_rows),
        )
        for batch in parquet_file.iter_batches(columns=columns, batch_size=batch_size):
            if remaining is not None and remaining <= 0:
                break
            table = pa.Table.from_batches([batch])
            frame = table.to_pandas(split_blocks=True, self_destruct=True)
            if remaining is not None and len(frame) > remaining:
                frame = frame.iloc[:remaining].copy()
            frames.append(frame)
            rows_read += len(frame)
            batches_read += 1
            if remaining is not None:
                remaining -= len(frame)
            now = time.perf_counter()
            if (
                batches_read == 1
                or batches_read % max(1, progress_interval_batches) == 0
                or now - last_progress_time >= progress_interval_seconds
            ):
                emit_progress(
                    progress_log,
                    "label_read_batch",
                    split=split_name,
                    batches_read=batches_read,
                    rows_read=rows_read,
                    total_rows=total_rows,
                    percent=progress_percent(rows_read, total_rows),
                )
                last_progress_time = now
        if remaining is not None and remaining <= 0:
            break
    emit_progress(
        progress_log,
        "label_read_done",
        split=split_name,
        rows_read=rows_read,
        total_rows=total_rows,
        percent=progress_percent(rows_read, total_rows),
    )
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


def latest_eval_value(evals_log: dict, dataset: str, metric: str) -> float | None:
    try:
        values = evals_log[dataset][metric]
    except KeyError:
        return None
    if not values:
        return None
    return float(values[-1])


def make_training_progress_callback(
    xgb,
    *,
    progress_log: str | Path | None,
    total_rounds: int,
    interval_rounds: int,
    checkpoint_interval_rounds: int,
    checkpoint_dir: str | Path | None,
    run_start: float,
):
    class _TrainingProgressCallback(xgb.callback.TrainingCallback):
        def after_iteration(self, model, epoch: int, evals_log: dict) -> bool:
            round_index = epoch + 1
            checkpoint_path = None
            if checkpoint_interval_rounds > 0 and round_index % checkpoint_interval_rounds == 0:
                if checkpoint_dir is None:
                    raise ValueError("checkpoint_dir must be set when checkpointing is enabled")
                path = Path(checkpoint_dir) / f"checkpoint_round_{round_index:04d}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                model.save_model(path)
                checkpoint_path = str(path)

            should_log = (
                round_index == 1
                or round_index == total_rounds
                or (interval_rounds > 0 and round_index % interval_rounds == 0)
                or checkpoint_path is not None
            )
            if should_log:
                emit_progress(
                    progress_log,
                    "train_round",
                    round=round_index,
                    total_rounds=total_rounds,
                    percent=progress_percent(round_index, total_rounds),
                    train_rmse=latest_eval_value(evals_log, "train", "rmse"),
                    valid_rmse=latest_eval_value(evals_log, "valid", "rmse"),
                    checkpoint_path=checkpoint_path,
                    elapsed_seconds=round(time.perf_counter() - run_start, 3),
                )
            return False

    return _TrainingProgressCallback()


def main() -> None:
    args = parse_args()
    if args.nthread <= 0:
        raise ValueError("--nthread must be positive")
    if args.num_boost_round <= 0:
        raise ValueError("--num-boost-round must be positive")
    if args.max_bin <= 1:
        raise ValueError("--max-bin must be greater than 1")

    xgb = require_xgboost()
    run_start = time.perf_counter()
    release_root = Path(args.release_root)
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    progress_log = args.progress_log or str(model_dir / "training_progress.jsonl")
    checkpoint_dir = args.checkpoint_dir or str(model_dir / "checkpoints")
    emit_progress(
        progress_log,
        "run_start",
        argv=sys.argv,
        model_dir=str(model_dir),
        release_root=str(release_root),
    )

    train_files_all = load_manifest_files(release_root, "train")
    if not train_files_all:
        raise ValueError(f"no train parquet files found under {release_root}")
    train_files = select_partitions(train_files_all, args.train_partitions)
    valid_files = select_partitions(train_files_all, args.valid_partitions)

    all_raw_feature_columns = infer_feature_columns(train_files_all[0])
    if not all_raw_feature_columns:
        raise ValueError("no feature_* columns found")
    raw_feature_columns = load_feature_list(args.feature_list, all_raw_feature_columns)
    feature_columns = model_feature_columns(raw_feature_columns)
    read_columns = ["time_id", WEIGHT_COLUMN, TARGET_COLUMN, *raw_feature_columns]

    emit_progress(
        progress_log,
        "load_data_start",
        train_files=[path.name for path in train_files],
        valid_files=[path.name for path in valid_files],
        feature_list=args.feature_list,
        available_raw_feature_count=len(all_raw_feature_columns),
        raw_feature_count=len(raw_feature_columns),
        feature_count=len(feature_columns),
        max_train_rows=args.max_train_rows,
        max_valid_rows=args.max_valid_rows,
        train_expected_rows=parquet_row_count(train_files, args.max_train_rows),
        valid_expected_rows=parquet_row_count(valid_files, args.max_valid_rows),
    )
    if args.use_external_memory:
        emit_progress(progress_log, "external_matrix_create_start", split="train")
        dtrain = make_external_matrix(
            xgb,
            train_files,
            raw_feature_columns,
            feature_columns,
            max_rows=args.max_train_rows,
            batch_size=args.batch_size,
            cache_prefix=f"{args.cache_prefix}_train",
            nthread=args.nthread,
            max_bin=args.max_bin,
            split_name="train",
            progress_log=progress_log,
            progress_interval_seconds=args.progress_interval_seconds,
            progress_interval_batches=args.progress_interval_batches,
        )
        emit_progress(progress_log, "external_matrix_create_done", split="train")
        emit_progress(progress_log, "external_matrix_create_start", split="valid")
        dvalid = make_external_matrix(
            xgb,
            valid_files,
            raw_feature_columns,
            feature_columns,
            max_rows=args.max_valid_rows,
            batch_size=args.batch_size,
            cache_prefix=f"{args.cache_prefix}_valid",
            nthread=args.nthread,
            max_bin=args.max_bin,
            split_name="valid",
            progress_log=progress_log,
            progress_interval_seconds=args.progress_interval_seconds,
            progress_interval_batches=args.progress_interval_batches,
            ref=dtrain,
        )
        emit_progress(progress_log, "external_matrix_create_done", split="valid")
        train_label_frame = read_label_frame(
            train_files,
            max_rows=args.max_train_rows,
            batch_size=args.batch_size,
            split_name="train",
            progress_log=progress_log,
            progress_interval_seconds=args.progress_interval_seconds,
            progress_interval_batches=args.progress_interval_batches,
        )
        valid_label_frame = read_label_frame(
            valid_files,
            max_rows=args.max_valid_rows,
            batch_size=args.batch_size,
            split_name="valid",
            progress_log=progress_log,
            progress_interval_seconds=args.progress_interval_seconds,
            progress_interval_batches=args.progress_interval_batches,
        )
        if train_label_frame.empty or valid_label_frame.empty:
            raise ValueError("train and valid frames must both be non-empty")
        y_train = target_array(train_label_frame)
        w_train = weight_array(train_label_frame)
        y_valid = target_array(valid_label_frame)
        w_valid = weight_array(valid_label_frame)
        train_rows = len(train_label_frame)
        valid_rows = len(valid_label_frame)
        train_time_id_min = int(train_label_frame["time_id"].min())
        train_time_id_max = int(train_label_frame["time_id"].max())
        valid_time_id_min = int(valid_label_frame["time_id"].min())
        valid_time_id_max = int(valid_label_frame["time_id"].max())
        valid_time_id = valid_label_frame["time_id"].to_numpy()
    else:
        emit_progress(progress_log, "memory_read_start", split="train")
        train_frame = read_parquet_limited(train_files, read_columns, max_rows=args.max_train_rows, batch_size=args.batch_size)
        emit_progress(progress_log, "memory_read_done", split="train", rows=len(train_frame))
        emit_progress(progress_log, "memory_read_start", split="valid")
        valid_frame = read_parquet_limited(valid_files, read_columns, max_rows=args.max_valid_rows, batch_size=args.batch_size)
        emit_progress(progress_log, "memory_read_done", split="valid", rows=len(valid_frame))
        if train_frame.empty or valid_frame.empty:
            raise ValueError("train and valid frames must both be non-empty")

        emit_progress(progress_log, "dmatrix_create_start", split="train")
        x_train = feature_matrix_with_missing_indicators(train_frame, raw_feature_columns)
        y_train = target_array(train_frame)
        w_train = weight_array(train_frame)
        emit_progress(progress_log, "dmatrix_create_start", split="valid")
        x_valid = feature_matrix_with_missing_indicators(valid_frame, raw_feature_columns)
        y_valid = target_array(valid_frame)
        w_valid = weight_array(valid_frame)
        dtrain = xgb.DMatrix(x_train, label=y_train, weight=w_train, feature_names=feature_columns, missing=np.nan, nthread=args.nthread)
        dvalid = xgb.DMatrix(x_valid, label=y_valid, weight=w_valid, feature_names=feature_columns, missing=np.nan, nthread=args.nthread)
        emit_progress(progress_log, "dmatrix_create_done", train_rows=len(train_frame), valid_rows=len(valid_frame))
        train_rows = len(train_frame)
        valid_rows = len(valid_frame)
        train_time_id_min = int(train_frame["time_id"].min())
        train_time_id_max = int(train_frame["time_id"].max())
        valid_time_id_min = int(valid_frame["time_id"].min())
        valid_time_id_max = int(valid_frame["time_id"].max())
        valid_time_id = valid_frame["time_id"].to_numpy()
    params = {
        "objective": "reg:squarederror",
        "tree_method": "hist",
        "device": args.device,
        "eval_metric": "rmse",
        "max_bin": args.max_bin,
        "max_depth": args.max_depth,
        "learning_rate": args.learning_rate,
        "subsample": args.subsample,
        "colsample_bytree": args.colsample_bytree,
        "min_child_weight": args.min_child_weight,
        "reg_alpha": args.reg_alpha,
        "reg_lambda": args.reg_lambda,
        "nthread": args.nthread,
        "seed": args.seed,
    }

    emit_progress(progress_log, "train_start", params=params, num_boost_round=args.num_boost_round)
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=args.num_boost_round,
        evals=[(dtrain, "train"), (dvalid, "valid")],
        early_stopping_rounds=args.early_stopping_rounds,
        verbose_eval=args.verbose_eval,
        callbacks=[
            make_training_progress_callback(
                xgb,
                progress_log=progress_log,
                total_rounds=args.num_boost_round,
                interval_rounds=args.progress_interval_rounds,
                checkpoint_interval_rounds=args.checkpoint_interval_rounds,
                checkpoint_dir=checkpoint_dir,
                run_start=run_start,
            )
        ],
    )
    booster.set_param({"nthread": args.nthread})
    emit_progress(
        progress_log,
        "train_done",
        best_iteration=None if getattr(booster, "best_iteration", None) is None else int(booster.best_iteration),
        best_score=None if getattr(booster, "best_score", None) is None else float(booster.best_score),
        elapsed_seconds=round(time.perf_counter() - run_start, 3),
    )

    emit_progress(progress_log, "predict_start", split="valid")
    raw_valid_pred = predict_with_best_iteration(xgb, booster, dvalid)
    emit_progress(progress_log, "predict_done", split="valid", rows=len(y_valid))
    raw_train_pred = None if args.skip_train_prediction else predict_with_best_iteration(xgb, booster, dtrain)
    if args.skip_train_prediction:
        emit_progress(progress_log, "predict_skipped", split="train")
    else:
        emit_progress(progress_log, "predict_done", split="train", rows=len(y_train))
    clip_lower = None
    clip_upper = None
    if not args.disable_prediction_clip:
        clip_source = raw_valid_pred if raw_train_pred is None else raw_train_pred
        clip_lower = float(np.nanquantile(clip_source, args.clip_lower_quantile))
        clip_upper = float(np.nanquantile(clip_source, args.clip_upper_quantile))

    if args.skip_train_prediction:
        train_score = None
        train_prediction_finite_ratio = None
    else:
        train_pred = clean_prediction(raw_train_pred, lower=clip_lower, upper=clip_upper)
        train_score = weighted_zero_mean_r2(y_train, train_pred, w_train)
        train_prediction_finite_ratio = float(np.isfinite(train_pred).mean())
    valid_pred = clean_prediction(raw_valid_pred, lower=clip_lower, upper=clip_upper)
    valid_score = weighted_zero_mean_r2(y_valid, valid_pred, w_valid)
    emit_progress(
        progress_log,
        "score_done",
        train_score=train_score,
        valid_score=valid_score,
        prediction_clip_lower=clip_lower,
        prediction_clip_upper=clip_upper,
    )

    model_path = model_dir / "model.json"
    emit_progress(progress_log, "save_start", model_path=str(model_path))
    booster.save_model(model_path)
    write_json(model_dir / "feature_columns.json", feature_columns)

    best_iteration = getattr(booster, "best_iteration", None)
    metrics = {
        "strategy": "xgb_strategy_v1",
        "model_path": str(model_path),
        "feature_list": args.feature_list,
        "available_raw_feature_count": len(all_raw_feature_columns),
        "raw_feature_count": len(raw_feature_columns),
        "feature_count": len(feature_columns),
        "missing_feature_indicators": [
            "missing_count",
            "all_features_missing",
        ],
        "train_partitions": args.train_partitions,
        "valid_partitions": args.valid_partitions,
        "train_files": [path.name for path in train_files],
        "valid_files": [path.name for path in valid_files],
        "use_external_memory": bool(args.use_external_memory),
        "batch_size": int(args.batch_size),
        "train_rows": int(train_rows),
        "valid_rows": int(valid_rows),
        "train_time_id_min": train_time_id_min,
        "train_time_id_max": train_time_id_max,
        "valid_time_id_min": valid_time_id_min,
        "valid_time_id_max": valid_time_id_max,
        "params": params,
        "inference_nthread": 4,
        "num_boost_round": int(args.num_boost_round),
        "early_stopping_rounds": int(args.early_stopping_rounds),
        "checkpoint_interval_rounds": int(args.checkpoint_interval_rounds),
        "checkpoint_dir": checkpoint_dir if args.checkpoint_interval_rounds > 0 else None,
        "best_iteration": None if best_iteration is None else int(best_iteration),
        "best_score": None if getattr(booster, "best_score", None) is None else float(booster.best_score),
        "prediction_clip_enabled": not args.disable_prediction_clip,
        "prediction_clip_source": "valid" if args.skip_train_prediction else "train",
        "prediction_clip_lower": clip_lower,
        "prediction_clip_upper": clip_upper,
        "skip_train_prediction": bool(args.skip_train_prediction),
        "train_score": train_score,
        "valid_score": valid_score,
        "valid_time_bucket_scores": time_bucket_scores(
            valid_time_id,
            y_valid,
            valid_pred,
            w_valid,
        ),
        "train_prediction_finite_ratio": train_prediction_finite_ratio,
        "valid_prediction_finite_ratio": float(np.isfinite(valid_pred).mean()),
        "elapsed_seconds": float(time.perf_counter() - run_start),
    }
    write_json(model_dir / "metrics.json", metrics)
    emit_progress(
        progress_log,
        "save_done",
        train_score=train_score,
        valid_score=valid_score,
        model_dir=str(model_dir),
        metrics_path=str(model_dir / "metrics.json"),
        elapsed_seconds=round(time.perf_counter() - run_start, 3),
    )


if __name__ == "__main__":
    main()

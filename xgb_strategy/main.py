from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import xgboost as xgb

try:
    from utils import (
        ALL_FEATURES_MISSING_COLUMN,
        MISSING_COUNT_COLUMN,
        clean_prediction,
        feature_matrix_with_missing_indicators,
    )
except ImportError:
    from xgb_strategy.utils import (
        ALL_FEATURES_MISSING_COLUMN,
        MISSING_COUNT_COLUMN,
        clean_prediction,
        feature_matrix_with_missing_indicators,
    )


class Model:
    def __init__(self):
        root = Path(__file__).resolve().parent
        model_dir = root / "model"
        feature_path = model_dir / "feature_columns.json"
        metrics_path = model_dir / "metrics.json"
        model_path = model_dir / "model.json"

        self.feature_columns = json.loads(feature_path.read_text(encoding="utf-8"))
        self.raw_feature_columns = [
            column for column in self.feature_columns if str(column).startswith("feature_")
        ]
        self.uses_missing_indicators = (
            MISSING_COUNT_COLUMN in self.feature_columns
            and ALL_FEATURES_MISSING_COLUMN in self.feature_columns
        )
        self.metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        self.clip_lower = self.metrics.get("prediction_clip_lower")
        self.clip_upper = self.metrics.get("prediction_clip_upper")
        params = self.metrics.get("params", {})
        self.nthread = min(4, max(1, int(self.metrics.get("inference_nthread", params.get("nthread", 4)))))

        self.booster = xgb.Booster()
        self.booster.load_model(model_path)
        self.booster.set_param({"nthread": self.nthread})
        self.best_iteration = self.metrics.get("best_iteration")

    def predict(self, test):
        missing = [column for column in self.raw_feature_columns if column not in test.columns]
        if missing:
            raise ValueError(f"missing feature columns: {missing[:5]}")

        if self.uses_missing_indicators:
            x = feature_matrix_with_missing_indicators(test, self.raw_feature_columns)
        else:
            x = test.loc[:, self.feature_columns].to_numpy(dtype=np.float32, copy=True)
        dtest = xgb.DMatrix(x, feature_names=self.feature_columns, missing=np.nan, nthread=self.nthread)
        if isinstance(self.best_iteration, int) and self.best_iteration >= 0:
            prediction = self.booster.predict(dtest, iteration_range=(0, self.best_iteration + 1))
        else:
            prediction = self.booster.predict(dtest)
        return clean_prediction(prediction, lower=self.clip_lower, upper=self.clip_upper)

# XGBoost 稳健基线工作流架构 V1

## Summary

- 目标：先建立一个可复现、无未来泄露、能通过 Time-Series API 的 XGBoost 单模型基线。
- 数据事实：训练集 9 个 Parquet 分区，约 13,227,692 行；测试集 3 个分区，约 3,217,458 行；15 个 `asset_id`，323 个 `feature_*`。
- 第一版只使用 `feature_*` 作为模型输入；`row_id/time_id/asset_id` 只用于排序、切分、诊断和提交对齐。
- 训练使用 `target` 作为标签，`weight` 作为样本权重；验证指标使用官方 Weighted Zero-Mean R2。

## Key Changes

- 新建 XGBoost 工作流目录，建议结构：
  - `xgb_strategy/train.py`：读取分区、时序切分、训练、验证、保存模型。
  - `xgb_strategy/main.py`：实现官方要求的 `Model.__init__()` 和 `Model.predict(test)`。
  - `xgb_strategy/model/`：保存 `model.json`、`feature_columns.json`、`metrics.json`。
  - `xgb_strategy/utils.py`：指标、列选择、预测清洗等共享逻辑。
- 数据读取：
  - 从 `public_release_20260630/data/manifest.json` 读取分区列表。
  - 训练只读取 `time_id`, `weight`, `target`, `feature_*`，避免加载 responder。
  - 用 pandas/pyarrow 分区读取；如内存压力大，按分区拼接训练或使用 XGBoost external memory。
- 默认时序切分：
  - 训练：`train_partition_000` 到 `train_partition_006`。
  - 验证：`train_partition_007` 和 `train_partition_008`。
  - 禁止随机切分、随机 K 折和任何全量数据标准化。
- XGBoost 默认配置：
  - `objective="reg:squarederror"`
  - `tree_method="hist"`
  - `eval_metric="rmse"`
  - `max_depth=6`
  - `learning_rate=0.03`
  - `subsample=0.8`
  - `colsample_bytree=0.8`
  - `min_child_weight=50`
  - `reg_alpha=0.0`
  - `reg_lambda=5.0`
  - `n_estimators` 通过 early stopping 决定，初始上限 3000。
  - `nthread=4`，固定随机种子 `20260711`。
- 预测后处理：
  - 将 `NaN/inf/-inf` 统一替换为 `0.0`。
  - 可选裁剪到训练预测分布的 `0.5%` 到 `99.5%` 分位，裁剪阈值写入 `metrics.json`；第一版默认开启。
- 私榜推理：
  - `main.py` 初始化时只加载 XGBoost Booster 和特征列 JSON。
  - `predict(test)` 只取 `feature_*`，保持输入顺序，返回一维 float 数组。
  - 不在 `predict()` 内训练、不读取训练集、不访问网络、不读取 `weight/responder/target`。

## Test Plan

- 本地训练验证：
  - 输出 train/valid Weighted Zero-Mean R2。
  - 输出按 `time_id` 分桶的验证 R2，用于观察非平稳性。
  - 检查验证预测有限值比例为 100%。
- 提交接口验证：
  - 使用 `public_release_20260630/timeseries_api/run_timeseries_api.py` 跑 `xgb_strategy/main.py`。
  - 检查输出 CSV 仅包含 `row_id,target`，行数等于测试集 3,217,458。
  - 检查 runner JSON：`status="ok"`、无长度错误、无非有限预测警告。
- 性能验证：
  - `model_init_seconds < 180`。
  - `mean_predict_seconds < 0.05` 作为目标。
  - 若超过限制，减少树数量、降低 `max_depth` 或关闭预测裁剪外的额外逻辑。
- 泄露检查：
  - 确认特征列白名单只匹配 `feature_*`。
  - 确认训练和验证按 `time_id` 递增切分。
  - 确认最终 `main.py` 不读取测试未来分区以外的信息。

## Assumptions

- 第一版定位为稳健基线，不做模型集成、不做 responder 辅助训练、不做在线 rolling 特征。
- `asset_id` 暂不作为模型特征，避免第一版引入匿名标的编号的额外泛化假设；后续可单独做 ablation。
- 当前环境未安装 `xgboost`，实现阶段需要先安装或确认官方环境已提供该依赖。
- 公榜截止后的标签回补数据发布后，沿用同一工作流重新训练最终模型，只更新训练分区范围和验证方案。

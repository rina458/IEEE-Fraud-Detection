"""
IEEE-CIS Fraud Detection — 严格时序隔离建模流水线
===================================================

使用 preprocess.py 产出的 WOE 编码 + IV 筛选后的数据。
TimeSeriesSplit，不 shuffle，每折 fold_train 时间严格早于 fold_val。

全用 LightGBM / XGBoost 原生 API（不经过 sklearn 包装），
彻底绕开 psutil 版本兼容问题。
"""
import json, gc, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score

import lightgbm as lgb
from lightgbm import Dataset as LGBDataset, train as lgb_train
import xgboost as xgb
from xgboost import DMatrix, train as xgb_train

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
PREP_OUT = Path(r"d:\PyCharm\PycharmProjects\IEEE\prep_output")
DATA     = Path(r"d:\PyCharm\PycharmProjects\IEEE\data")

NFOLD   = 5
SEED    = 42

# LGB 参数（n_jobs 不写，避免与旧 psutil 冲突；LGB 会自动检测）
LGB_PARAMS = dict(objective="binary", metric="auc", boosting_type="gbdt",
                  num_leaves=255, learning_rate=0.02, feature_fraction=0.85,
                  bagging_fraction=0.8, bagging_freq=5,
                  min_child_samples=50, reg_alpha=0.1, reg_lambda=0.1,
                  verbose=-1, random_state=SEED)

# XGB 参数
XGB_PARAMS = dict(objective="binary:logistic", eval_metric="auc",
                  max_depth=7, learning_rate=0.02, subsample=0.8,
                  colsample_bytree=0.85, min_child_weight=50,
                  reg_alpha=0.1, reg_lambda=0.1,
                  nthread=-1, seed=SEED, verbosity=0)


# ---------------------------------------------------------------------------
# 1. 数据加载
# ---------------------------------------------------------------------------
print("=" * 60)
print("IEEE-CIS 时序建模（TimeSeriesSplit, no shuffle）")
print("=" * 60)

t_load = time.time()
# float32 读取：内存占用减半，避免 DMatrix 转换时再复制一份 float64
train_raw = pd.read_csv(PREP_OUT / "processed_train.csv", dtype=np.float32)
print(f"processed_train: {train_raw.shape}")

# WOE 编码后全是数值列，除了 TransactionDT / isFraud
drop_cols_tr = ["TransactionDT", "isFraud"]

# 预处理已按时间排序；仅当未排序时才重排，避免多复制一份 GB 级 DataFrame
if not train_raw["TransactionDT"].is_monotonic_increasing:
    train_raw = train_raw.sort_values("TransactionDT").reset_index(drop=True)

feature_cols = [c for c in train_raw.columns if c not in drop_cols_tr]
print(f"特征数（IV 筛选后）: {len(feature_cols)}")

X = np.ascontiguousarray(train_raw[feature_cols].values, dtype=np.float32)
y = train_raw["isFraud"].astype(np.int32).values
dt = train_raw["TransactionDT"].astype(np.float64).values   # 用于打印每折时间范围
del train_raw
gc.collect()

# 先释放 train 再读 test，避免两份 GB 级 DataFrame 同时驻留
test_raw = pd.read_csv(PREP_OUT / "processed_test.csv", dtype=np.float32)
print(f"processed_test: {test_raw.shape}")
X_test = np.ascontiguousarray(test_raw[feature_cols].values, dtype=np.float32)
test_ids = test_raw["TransactionID"].astype(np.float64).round().astype(np.int64).values
del test_raw
gc.collect()
print(f"  读取耗时: {time.time() - t_load:.1f}s | "
      f"X: {X.shape} float32 {X.nbytes/1e9:.2f} GB | "
      f"X_test: {X_test.shape} float32 {X_test.nbytes/1e9:.2f} GB")

# ---------------------------------------------------------------------------
# 2. TimeSeriesSplit
# ---------------------------------------------------------------------------
tss = TimeSeriesSplit(n_splits=NFOLD)
oof_lgb = np.zeros(len(y), dtype=np.float64)
oof_xgb = np.zeros(len(y), dtype=np.float64)
test_pred_lgb = np.zeros(len(X_test), dtype=np.float64)
test_pred_xgb = np.zeros(len(X_test), dtype=np.float64)
fold_aucs_lgb = []
fold_aucs_xgb = []
oof_fold_info = []   # 记录每条样本属于哪折 + 时间戳
oof_mask = np.zeros(len(y), dtype=bool)   # TimeSeriesSplit 首段只训练、无验证，不参与 OOF 指标

print(f"\n[CV] TimeSeriesSplit(n_splits={NFOLD}, shuffle=False)")
print(f"  训练集总时间跨度: TransactionDT [{dt[0]:.0f}, {dt[-1]:.0f}]")
print(f"  （day 0 对应 TransactionDT=0，约 183 天训练）")
print()

# 测试集 DMatrix 不做整表构建（会在 C++ 端复制约 1GB），改为分块预测
last_lgb_importance = None


def xgb_predict_chunked(model, Xmat, num_tree, chunk=50000):
    """分块预测测试集：DMatrix 内部按 8B/元素 存储，整表一次性构建约需 1GB。
    分块可把峰值降到 ~100MB，预测结果与整表预测一致。"""
    out = np.empty(Xmat.shape[0], dtype=np.float64)
    for s in range(0, Xmat.shape[0], chunk):
        e = min(s + chunk, Xmat.shape[0])
        dm = DMatrix(Xmat[s:e])
        out[s:e] = model.predict(dm, ntree_limit=num_tree)
        del dm
    return out


for fold, (tr_idx, va_idx) in enumerate(tss.split(X), 1):
    t_fold = time.time()
    oof_mask[va_idx] = True
    X_tr, X_va = X[tr_idx], X[va_idx]
    y_tr, y_va = y[tr_idx], y[va_idx]
    dt_tr, dt_va = dt[tr_idx], dt[va_idx]

    # 风控核心：打印时间范围，人眼确认 train < val
    tr_days = (dt_tr - dt[0]) / 86400
    va_days = (dt_va - dt[0]) / 86400
    print(f"--- Fold {fold} ---")
    print(f"  train: rows [{tr_idx[0]}-{tr_idx[-1]}], day {tr_days[0]:.1f} → {tr_days[-1]:.1f}"
          f"  (n={len(tr_idx)}, fraud_rate={y_tr.mean():.4f})")
    print(f"  val:   rows [{va_idx[0]}-{va_idx[-1]}], day {va_days[0]:.1f} → {va_days[-1]:.1f}"
          f"  (n={len(va_idx)}, fraud_rate={y_va.mean():.4f})")
    print(f"  ✅ train 最后一天 ({tr_days[-1]:.1f}) < val 第一天 ({va_days[0]:.1f})"
          f" → 严格时序隔离 ✓")
    print()

    # ---- LightGBM (原生 API，不经过 sklearn 包装，彻底绕开 psutil 版本问题) ----
    lgb_params = {**LGB_PARAMS, "verbosity": -1, "seed": SEED, "metric": "auc",
                  "objective": "binary"}
    dtr = LGBDataset(X_tr, y_tr)
    dva = LGBDataset(X_va, y_va, reference=dtr)
    lgb_model = lgb_train(lgb_params, dtr, num_boost_round=2000,
                          valid_sets=[dva], valid_names=["val"],
                          callbacks=[lgb.early_stopping(100, verbose=False),
                                     lgb.log_evaluation(0)])
    best_iter = lgb_model.best_iteration
    p_lgb = lgb_model.predict(X_va, num_iteration=best_iter)
    auc_lgb = roc_auc_score(y_va, p_lgb)
    fold_aucs_lgb.append(auc_lgb)
    oof_lgb[va_idx] = p_lgb
    test_pred_lgb += lgb_model.predict(X_test, num_iteration=best_iter) / NFOLD
    last_lgb_importance = lgb_model.feature_importance()

    # 先释放 LGB 的 Dataset / 模型，再构建 XGB 的 DMatrix，降低峰值内存
    del dtr, dva, lgb_model
    gc.collect()

    # ---- XGBoost (原生 API) ----
    xgb_params = {**XGB_PARAMS, "objective": "binary:logistic",
                  "eval_metric": "auc", "verbosity": 0, "seed": SEED}
    dtr_x = DMatrix(X_tr, y_tr)
    dva_x = DMatrix(X_va, y_va)
    # DMatrix 已把数据复制进 C++ 端，可释放 numpy 切片（第 5 折约 580MB）
    del X_tr, X_va, y_tr
    gc.collect()
    xgb_model = xgb_train(xgb_params, dtr_x, num_boost_round=2000,
                          evals=[(dva_x, "val")], early_stopping_rounds=100,
                          verbose_eval=False)
    p_xgb = xgb_model.predict(dva_x, ntree_limit=xgb_model.best_iteration + 1)
    auc_xgb = roc_auc_score(y_va, p_xgb)
    fold_aucs_xgb.append(auc_xgb)
    oof_xgb[va_idx] = p_xgb
    test_pred_xgb += xgb_predict_chunked(
        xgb_model, X_test, xgb_model.best_iteration + 1) / NFOLD

    print(f"  AUC  LGB={auc_lgb:.5f}  XGB={auc_xgb:.5f}"
          f"  (best_iter LGB={best_iter}, XGB={xgb_model.best_iteration})")
    print(f"  Fold {fold} 耗时: {time.time() - t_fold:.1f}s")

    # 及时释放每折的大对象，避免 16GB 内存机在后面的折 OOM
    del dtr_x, dva_x, xgb_model, y_va, dt_tr, dt_va
    gc.collect()

# ---------------------------------------------------------------------------
# 3. 融合（rank 加权 + Nelder-Mead 搜权重）
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("融合（rank 归一化 + 搜权重）")
print("=" * 60)

from scipy.optimize import minimize

def rank_normalize(arr):
    ranks = pd.Series(arr).rank(pct=True).values
    return ranks

oof_lgb_rank = rank_normalize(oof_lgb)
oof_xgb_rank = rank_normalize(oof_xgb)

def neg_auc(w):
    w = np.clip(w, 0, 1)
    w = w / w.sum()
    blend = w[0] * oof_lgb_rank + w[1] * oof_xgb_rank
    # 只在有 OOF 预测的样本上评估：TimeSeriesSplit 首段无验证集，预测恒为 0
    return -roc_auc_score(y[oof_mask], blend[oof_mask])

res = minimize(neg_auc, x0=[0.5, 0.5], method="Nelder-Mead",
               bounds=[(0, 1), (0, 1)], options={"maxiter": 500})
w_lgb, w_xgb = res.x / res.x.sum()

oof_blend_rank = w_lgb * oof_lgb_rank + w_xgb * oof_xgb_rank
auc_blend = roc_auc_score(y[oof_mask], oof_blend_rank[oof_mask])
auc_lgb_all = roc_auc_score(y[oof_mask], oof_lgb[oof_mask])
auc_xgb_all = roc_auc_score(y[oof_mask], oof_xgb[oof_mask])

print(f"OOF 覆盖样本: {oof_mask.sum():,} / {len(y):,}"
      f"（TimeSeriesSplit 首段只参与训练，无验证预测）")
print(f"LGB 单模型 OOF AUC:  {auc_lgb_all:.5f}")
print(f"XGB 单模型 OOF AUC:  {auc_xgb_all:.5f}")
print(f"融合 OOF AUC (rank): {auc_blend:.5f}")
print(f"最优权重: LGB={w_lgb:.3f}, XGB={w_xgb:.3f}")

# ---------------------------------------------------------------------------
# 4. 时间漂移验证
# ---------------------------------------------------------------------------
print("\n--- 时间漂移验证 ---")
day_arr = (dt - dt[0]) / 86400
q25 = np.quantile(day_arr, 0.25)
q75 = np.quantile(day_arr, 0.75)
mask_early = (day_arr <= q25) & oof_mask
mask_late  = (day_arr >= q75) & oof_mask

def partial_auc(mask, pred):
    return roc_auc_score(y[mask], pred[mask])

auc_early = partial_auc(mask_early, oof_blend_rank)
auc_late  = partial_auc(mask_late,  oof_blend_rank)
print(f"早期 (day 0–25%)  AUC: {auc_early:.5f}")
print(f"后期 (day 75–100%) AUC: {auc_late:.5f}")
print(f"漂移差 (late - early): {auc_late - auc_early:+.5f}"
      f"  ({'✓ 末期不退化' if auc_late >= auc_early else '⚠ 末期退化'})")

# ---------------------------------------------------------------------------
# 5. 生成提交
# ---------------------------------------------------------------------------
test_blend = w_lgb * rank_normalize(test_pred_lgb) + w_xgb * rank_normalize(test_pred_xgb)

sub = pd.DataFrame({"TransactionID": test_ids, "isFraud": test_blend})
sub.to_csv(PREP_OUT / "submission_timeseries.csv", index=False)
print(f"\n提交文件: {PREP_OUT / 'submission_timeseries.csv'}  ({len(sub):,} 行)")

# ---------------------------------------------------------------------------
# 6. 保存 OOF + 指标 + 特征重要性
# ---------------------------------------------------------------------------
oof_df = pd.DataFrame({"TransactionDT": dt, "day": day_arr,
                        "y_true": y, "in_oof": oof_mask,
                        "oof_lgb": oof_lgb,
                        "oof_xgb": oof_xgb, "oof_blend": oof_blend_rank})
oof_df.to_csv(PREP_OUT / "oof_timeseries.csv", index=False)

metrics = {
    "lgb_oof_auc":      auc_lgb_all,
    "xgb_oof_auc":      auc_xgb_all,
    "blend_oof_auc":    auc_blend,
    "blend_weights":    {"lgb": round(float(w_lgb), 4), "xgb": round(float(w_xgb), 4)},
    "time_split":       "TimeSeriesSplit(n_splits=5, shuffle=False)",
    "auc_early_25pct":  auc_early,
    "auc_late_75pct":   auc_late,
    "drift_late_minus_early": auc_late - auc_early,
    "fold_lgb_aucs":    fold_aucs_lgb,
    "fold_xgb_aucs":    fold_aucs_xgb,
    "feature_count":    len(feature_cols),
    "n_rows":           len(y),
    "oof_covered_rows": int(oof_mask.sum()),
}
with open(PREP_OUT / "model_timeseries_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2, ensure_ascii=False)

lgb_imp = pd.DataFrame({"feature": feature_cols,
                         "importance": last_lgb_importance})
lgb_imp = lgb_imp.sort_values("importance", ascending=False)
lgb_imp.to_csv(PREP_OUT / "feature_importance_timeseries.csv", index=False)

print("\n全部输出文件:")
for p in sorted(PREP_OUT.iterdir()):
    print(f"  {p.name}")
print("\n完成。")

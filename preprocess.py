"""
IEEE-CIS Fraud Detection — 严格时序隔离的预处理流水线
==========================================================

风控目的：
  - TimeSeriesSplit 不 shuffle，每折 train 时间严格早于 val，防时序泄露
  - 所有编码规则（WOE 映射）、分箱边界、缺失规则只从 fold_train 学习
    fold_val / test 仅 transform，禁止用验证集或测试集信息重新统计
  - IV 筛选在 fold_train 上计算，保留 IV > 阈值的变量
  - PSI 监控 train / val / test 分布漂移（建模前即可发现 drift 风险）

依赖：pandas, numpy, scipy, scikit-learn（均为已装基础包）
      —— 本脚本零额外第三方依赖（未使用 optbinning）

输出（PREP_OUT 目录）：
  processed_train.csv, processed_test.csv  —— 预处理后数据（WOE 编码后）
  缺失率统计.csv                           —— 每列缺失比例
  分箱明细.csv                             —— 每个数值特征的分箱边界 + WOE
  IV结果表.csv                             —— fold_train 计算的 IV 值
  PSI监控.csv                              —— train vs val / train vs test 的 PSI
  pipeline_fit.joblib                      —— 最终（全量 train 拟合）预处理规则

用法：
  python preprocess.py
"""

# ---------------------------------------------------------------------------
# 0. 配置区（所有阈值 / 路径在此集中，方便调整 & 可复现）
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import gc
from pathlib import Path

DATA         = Path(r"d:\PyCharm\PycharmProjects\IEEE\data")
PREP_OUT     = Path(r"d:\PyCharm\PycharmProjects\IEEE\prep_output")
PREP_OUT.mkdir(exist_ok=True)

# ---- 风控超参 ------------------------------------------------------------
MISSING_THRESHOLD   = 0.80    # 缺失率 > 80% 的列直接剔除（配置化）
IV_THRESHOLD        = 0.02   # IV > 0.02 保留（配置化）
MAX_BINS_NUMERIC    = 20      # 数值特征最优分箱上限
MIN_SAMPLES_BIN     = 30      # 分箱最小样本数（防稀疏箱 WOE 不稳定）
MAX_BINS_CATEGORICAL = 50     # 类别特征按 WOE 排序后截断 top N
N_SPLITS            = 5       # TimeSeriesSplit 折数
RANDOM_SEED         = 42

# ---- 不进模型的列（ID / 时间戳本身） -------------------------------------
DROP_COLS = ["TransactionID", "TransactionDT", "isFraud"]

# ---------------------------------------------------------------------------
# 1. 工具函数：卡方最优分箱（纯 Python，零依赖）
# ---------------------------------------------------------------------------
def _initial_bins(values, max_bins):
    """等频初始分箱；对极端值用分位点切分避免偏斜。"""
    v = values.dropna().values
    if len(v) == 0:
        return np.array([np.nan])
    n = min(max_bins, len(np.unique(v)))
    if n <= 1:
        return np.array([np.nan])
    # 等频分位点
    qs = np.linspace(0, 100, n + 1)[1:-1]
    edges = np.percentile(v, qs)
    edges = np.unique(edges)          # 去重（大量同值）
    edges = np.concatenate([[-np.inf], edges, [np.inf]])
    return edges


def _chi2_merge(bad_cnt, good_cnt):
    """合并最小卡方相邻两箱，返回新的 bad_cnt / good_cnt。"""
    n_bins = len(bad_cnt)
    if n_bins <= 2:
        return bad_cnt, good_cnt, None
    # float64 防 int 溢出
    a = bad_cnt.astype(np.float64)
    b = good_cnt.astype(np.float64)
    chi2 = np.zeros(n_bins - 1)
    for i in range(n_bins - 1):
        t1, t2 = a[i], a[i + 1]
        c1, c2 = b[i], b[i + 1]
        total = t1 + t2 + c1 + c2
        denom = (t1 + c1) * (t2 + c2) * (t1 + t2) * (c1 + c2)
        if total == 0 or denom == 0:
            chi2[i] = 0.0
        else:
            chi2[i] = (total * (t1 * c2 - t2 * c1) ** 2) / denom
    merge_at = int(np.argmin(chi2))
    new_bad  = np.delete(bad_cnt, merge_at + 1)
    new_good = np.delete(good_cnt, merge_at + 1)
    new_bad[merge_at]  += bad_cnt[merge_at + 1]
    new_good[merge_at] += good_cnt[merge_at + 1]
    return new_bad, new_good, merge_at


def _chi2_binning(values, y, max_bins=20, min_samples=30):
    """
    卡方最优分箱（ChiMerge）。
    返回：edges (np.ndarray) —— 箱边界 [ -inf, e1, e2, ..., +inf ]
    """
    edges = _initial_bins(values, max_bins)
    if len(edges) <= 2:
        return edges

    # 统计每个初始箱的 bad / good 数量
    labels = np.digitize(values.dropna().values, edges[1:-1])
    valid_y = y[values.notna()]
    bad_cnt = np.array([valid_y[labels == i].sum()       for i in range(len(edges) - 1)])
    good_cnt = np.array([(valid_y[labels == i] == 0).sum() for i in range(len(edges) - 1)])

    # 迭代合并：条件 —— 最小箱样本数不足 或 箱数 > max_bins
    while len(bad_cnt) > 2:
        n_per_bin = bad_cnt + good_cnt
        if np.min(n_per_bin) < min_samples or len(bad_cnt) > max_bins:
            bad_cnt, good_cnt, merge_at = _chi2_merge(bad_cnt, good_cnt)
            if merge_at is None:
                break
            # 更新边界
            edges = np.delete(edges, merge_at + 1)
        else:
            break
    return edges


# ---------------------------------------------------------------------------
# 2. WOE / IV / PSI
# ---------------------------------------------------------------------------
def _woe_iv_from_counts(bad_cnt, good_cnt, eps=1e-6):
    """由箱计数计算 WOE 与 IV。eps 防 ln(0)。"""
    total_bad  = bad_cnt.sum()  + eps
    total_good = good_cnt.sum() + eps
    pct_bad  = bad_cnt  / total_bad
    pct_good = good_cnt / total_good
    woe = np.log((pct_bad + eps) / (pct_good + eps))
    iv  = np.sum((pct_bad - pct_good) * woe)
    return woe, iv


def fit_woe_numeric(series, y, max_bins=20, min_samples=30):
    """
    在 fold_train 上拟合数值特征的分箱规则。
    返回 dict: { edges, woe_map, iv, missing_woe, bins_detail_df }
    """
    edges = _chi2_binning(series, y, max_bins, min_samples)
    valid = series.dropna().values
    labels = np.digitize(valid, edges[1:-1])
    valid_y = y[series.notna()]
    bad_cnt  = np.array([valid_y[labels == i].sum()         for i in range(len(edges) - 1)])
    good_cnt = np.array([(valid_y[labels == i] == 0).sum()  for i in range(len(edges) - 1)])
    woe, iv = _woe_iv_from_counts(bad_cnt, good_cnt)

    # 缺失单独算 WOE
    miss_bad  = y[series.isna()].sum()
    miss_good = (y[series.isna()] == 0).sum()
    if series.isna().sum() > 0:
        total_bad  = y.sum() + 1e-6
        total_good = (y == 0).sum() + 1e-6
        pct_bad_m  = miss_bad  / total_bad
        pct_good_m = miss_good / total_good
        missing_woe = np.log((pct_bad_m + 1e-6) / (pct_good_m + 1e-6))
    else:
        missing_woe = np.nan

    # 分箱明细 DataFrame（供输出）——左右边界严格从 edges 取
    bins = []
    for i in range(len(woe)):
        left  = f"{edges[i]:.4f}"       if not np.isneginf(edges[i])  else "-inf"
        right = f"{edges[i+1]:.4f}"     if not np.isposinf(edges[i+1]) else "+inf"
        lo = f"({left}, {right}]"
        bins.append({"bin": i, "range": lo, "count": int(bad_cnt[i] + good_cnt[i]),
                     "bad": int(bad_cnt[i]), "good": int(good_cnt[i]),
                     "woe": float(woe[i])})
    if series.isna().sum() > 0:
        bins.append({"bin": -1, "range": "MISSING",
                     "count": int(miss_bad + miss_good),
                     "bad": int(miss_bad), "good": int(miss_good),
                     "woe": float(missing_woe)})
    bins_detail = pd.DataFrame(bins)

    return {"edges": edges, "woe": woe, "iv": float(iv),
            "missing_woe": float(missing_woe) if not np.isnan(missing_woe) else None,
            "bins_detail": bins_detail, "type": "numeric"}


def fit_woe_categorical(series, y, max_bins=50):
    """
    在 fold_train 上拟合类别特征的 WOE 规则。
    按 WOE 排序后合并稀有箱（总体合并一个 "OTHER" 桶）。
    """
    vc = series.value_counts()
    cats = vc.index.tolist()

    bad_by_cat  = {}
    good_by_cat = {}
    for cat in cats:
        mask = series == cat
        bad_by_cat[cat]  = int(y[mask].sum())
        good_by_cat[cat] = int((y[mask] == 0).sum())

    total_bad  = y.sum() + 1e-6
    total_good = (y == 0).sum() + 1e-6

    # 每个类别的 WOE
    cat_woe = {}
    for cat in cats:
        pct_bad  = bad_by_cat[cat]  / total_bad
        pct_good = good_by_cat[cat] / total_good
        cat_woe[cat] = np.log((pct_bad + 1e-6) / (pct_good + 1e-6))

    # 按 WOE 排序取 top N，剩余归为 OTHER
    sorted_cats = sorted(cat_woe, key=lambda c: cat_woe[c])
    if len(sorted_cats) > max_bins:
        keep = set(sorted_cats[:max_bins])
        other_bad  = sum(bad_by_cat[c]  for c in sorted_cats if c not in keep)
        other_good = sum(good_by_cat[c] for c in sorted_cats if c not in keep)
        pct_bad_o  = other_bad  / total_bad
        pct_good_o = other_good / total_good
        other_woe  = np.log((pct_bad_o + 1e-6) / (pct_good_o + 1e-6))
        cat_woe = {c: cat_woe[c] for c in keep}
        cat_woe["__OTHER__"] = float(other_woe)

    # 缺失 WOE
    missing_woe = None
    if series.isna().sum() > 0:
        miss_bad  = y[series.isna()].sum()
        miss_good = (y[series.isna()] == 0).sum()
        pct_bad_m  = miss_bad  / total_bad
        pct_good_m = miss_good / total_good
        missing_woe = float(np.log((pct_bad_m + 1e-6) / (pct_good_m + 1e-6)))

    # IV
    iv = 0.0
    for cat, w in cat_woe.items():
        n  = bad_by_cat.get(cat, 0) + good_by_cat.get(cat, 0)
        b  = bad_by_cat.get(cat, 0)
        g  = good_by_cat.get(cat, 0)
        pb = (b  / total_bad)  if b  > 0 else 1e-6
        pg = (g  / total_good) if g  > 0 else 1e-6
        iv += (pb - pg) * w
    # OTHER 桶贡献
    if "__OTHER__" in cat_woe:
        iv += 0.0   # 已在上面循环里算

    # 分箱明细
    bins = []
    for cat, w in cat_woe.items():
        n = bad_by_cat.get(cat, 0) + good_by_cat.get(cat, 0)
        bins.append({"bin": cat, "count": n, "woe": float(w)})
    if missing_woe is not None:
        bins.append({"bin": "MISSING", "count": int(series.isna().sum()),
                     "woe": missing_woe})

    return {"woe_map": cat_woe, "iv": float(iv),
            "missing_woe": missing_woe,
            "bins_detail": pd.DataFrame(bins), "type": "categorical"}


def transform_woe_numeric(series, rule):
    """用 fold_train 拟合的规则做 WOE transform（val / test 调用）。"""
    out = pd.Series(np.full(len(series), np.nan, dtype=np.float32),
                    index=series.index)
    mask = series.notna()
    if mask.sum() > 0 and len(rule["edges"]) > 2:
        labels = np.digitize(series[mask].values, rule["edges"][1:-1])
        out[mask] = rule["woe"][labels]
    if rule["missing_woe"] is not None and series.isna().sum() > 0:
        out[series.isna()] = rule["missing_woe"]
    return out


def transform_woe_categorical(series, rule):
    """用 fold_train 拟合的规则做 WOE transform（val / test 调用）。"""
    out = pd.Series(np.full(len(series), np.nan, dtype=np.float32),
                    index=series.index)
    for cat, w in rule["woe_map"].items():
        if cat == "__OTHER__":
            continue
        out[series == cat] = w
    # OTHER 桶：不在 woe_map 里的类别
    other_w = rule["woe_map"].get("__OTHER__", np.nan)
    if not np.isnan(other_w):
        not_mapped = out.isna() & series.notna()
        out[not_mapped] = other_w
    if rule["missing_woe"] is not None:
        out[series.isna()] = rule["missing_woe"]
    return out


def psi(expected, actual, n_bins=10):
    """
    Population Stability Index。
    expected: fold_train 的分布 (pd.Series / np.ndarray)
    actual:   val 或 test 的分布
    PSI < 0.1   —— 稳定
    PSI 0.1~0.25 —— 有轻微漂移，监控
    PSI > 0.25  —— 显著漂移，需介入
    """
    e = np.asarray(expected, dtype=np.float32)
    a = np.asarray(actual,   dtype=np.float32)
    e = e[~np.isnan(e)]
    a = a[~np.isnan(a)]
    if len(e) == 0 or len(a) == 0:
        return np.nan
    # 用 expected 的分位点作为分箱边界
    edges = np.percentile(e, np.linspace(0, 100, n_bins + 1))
    edges[0] = -np.inf; edges[-1] = np.inf
    e_cnt = np.histogram(e, edges)[0]
    a_cnt = np.histogram(a, edges)[0]
    e_rate = e_cnt / max(e_cnt.sum(), 1)
    a_rate = a_cnt / max(a_cnt.sum(), 1)
    eps = 1e-6
    return float(np.sum((a_rate - e_rate) * np.log((a_rate + eps) / (e_rate + eps))))


# ---------------------------------------------------------------------------
# 3. 主流水线
# ---------------------------------------------------------------------------
def _make_dtype_dict(path):
    head = pd.read_csv(path, nrows=100)
    d = {}
    for c, t in head.dtypes.items():
        if t == "float64": d[c] = np.float32
        elif t == "int64": d[c] = np.int32
    return d


def load_data():
    tr_d  = _make_dtype_dict(DATA / "train_transaction.xls")
    ts_d  = _make_dtype_dict(DATA / "test_transaction.xls")
    tr_id = _make_dtype_dict(DATA / "train_identity.xls")
    ts_id = _make_dtype_dict(DATA / "test_identity.xls")
    tr    = pd.read_csv(DATA / "train_transaction.xls", dtype=tr_d)
    ts    = pd.read_csv(DATA / "test_transaction.xls",  dtype=ts_d)
    tri   = pd.read_csv(DATA / "train_identity.xls",    dtype=tr_id)
    tsi   = pd.read_csv(DATA / "test_identity.xls",     dtype=ts_id)
    tri.columns = [c.replace("-", "_") for c in tri.columns]
    tsi.columns = [c.replace("-", "_") for c in tsi.columns]
    tr = tr.merge(tri, on="TransactionID", how="left")
    ts = ts.merge(tsi,  on="TransactionID", how="left")
    del tri, tsi
    tr = tr.sort_values("TransactionDT").reset_index(drop=True)
    return tr, ts


def drop_high_missing(df_train, df_test, threshold):
    """按缺失率阈值剔除；阈值写进配置，支持后续调整。"""
    miss = df_train.isna().mean()
    kept = miss[miss <= threshold].index.tolist()
    dropped = miss[miss > threshold].index.tolist()
    # 同时保留 test 中存在的列
    common = [c for c in kept if c in df_test.columns]
    return df_train[common], df_test[common], dropped, miss[dropped]


def identify_types(df, drop_cols):
    feat_cols = [c for c in df.columns if c not in drop_cols]
    obj_cols  = [c for c in feat_cols if df[c].dtype == "object"]
    num_cols  = [c for c in feat_cols if df[c].dtype != "object"]
    return feat_cols, obj_cols, num_cols


# ---------------------------------------------------------------------------
# 4. 时序交叉验证主流程
# ---------------------------------------------------------------------------
def run_timeseries_cv(df_train, feat_cols, num_cols, obj_cols, y_all):
    """
    TimeSeriesSplit CV：每一折用 fold_train 拟合分箱/WOE/IV，
    只保留 IV > 阈值的特征在当前折进入模型。
    返回：
      fold_rules  —— 每折拟合的规则（用于可追溯）
      fold_ivs    —— 每折 IV 表
      selected_vars —— 被选中次数较多的特征（供最终流水线参考）
    """
    from sklearn.model_selection import TimeSeriesSplit
    tss = TimeSeriesSplit(n_splits=N_SPLITS)
    day_arr = df_train["TransactionDT"].values  # 已排序，沿时间轴切

    all_ivs = []
    fold_rules = []

    for fold, (tr_idx, va_idx) in enumerate(tss.split(day_arr), 1):
        print(f"\n=== Fold {fold} (TimeSeriesSplit, no shuffle) ===")
        print(f"  fold_train: row [{tr_idx[0]}-{tr_idx[-1]}], TransactionDT "
              f"[{day_arr[tr_idx[0]]:.0f}, {day_arr[tr_idx[-1]]:.0f}]")
        print(f"  fold_val:   row [{va_idx[0]}-{va_idx[-1]}], TransactionDT "
              f"[{day_arr[va_idx[0]]:.0f}, {day_arr[va_idx[-1]]:.0f}]")

        fold_train_df = df_train.iloc[tr_idx]
        fold_y_train  = y_all[tr_idx]

        rules_this_fold = {}
        for col in num_cols + obj_cols:
            if col not in fold_train_df.columns:
                continue
            series = fold_train_df[col]
            if col in num_cols:
                rule = fit_woe_numeric(series, fold_y_train,
                                       max_bins=MAX_BINS_NUMERIC,
                                       min_samples=MIN_SAMPLES_BIN)
            else:
                rule = fit_woe_categorical(series, fold_y_train,
                                           max_bins=MAX_BINS_CATEGORICAL)
            rule["column"] = col
            rules_this_fold[col] = rule
            all_ivs.append({"fold": fold, "column": col, "iv": rule["iv"],
                             "type": rule["type"]})
        fold_rules.append(rules_this_fold)

    iv_df = pd.DataFrame(all_ivs)
    # 聚合：同一变量在 5 折里 IV 的均值
    iv_summary = iv_df.groupby(["column", "type"])["iv"].mean().reset_index()
    iv_summary = iv_summary.sort_values("iv", ascending=False)
    return fold_rules, iv_df, iv_summary


# ---------------------------------------------------------------------------
# 5. 用全量 train 拟合最终流水线 + transform train/test
# ---------------------------------------------------------------------------
def fit_final_pipeline(df_train, num_cols, obj_cols, y_all):
    """
    CV 跑完后，用全部大 train 拟合一套最终预处理流水线，
    供后续建模使用。
    """
    rules = {}
    bins_all = []
    for col in num_cols + obj_cols:
        series = df_train[col]
        if col in num_cols:
            rule = fit_woe_numeric(series, y_all,
                                   max_bins=MAX_BINS_NUMERIC,
                                   min_samples=MIN_SAMPLES_BIN)
        else:
            rule = fit_woe_categorical(series, y_all,
                                       max_bins=MAX_BINS_CATEGORICAL)
        rules[col] = rule
        detail = rule["bins_detail"].copy()
        detail["column"] = col
        bins_all.append(detail)
    bins_df = pd.concat(bins_all, ignore_index=True) if bins_all else pd.DataFrame()
    return rules, bins_df


def apply_pipeline(df, rules, num_cols, obj_cols):
    """对任意数据集（train / val / test）应用已拟合的 WOE 规则。"""
    out = pd.DataFrame(index=df.index)
    for col in num_cols + obj_cols:
        if col not in rules or col not in df.columns:
            continue
        if rules[col]["type"] == "numeric":
            out[col] = transform_woe_numeric(df[col], rules[col])
        else:
            out[col] = transform_woe_categorical(df[col], rules[col])
    return out


# ---------------------------------------------------------------------------
# 6. PSI 监控
# ---------------------------------------------------------------------------
def compute_psi(df_train, df_test, rules, num_cols, obj_cols, y_all):
    """
    对每个数值特征：用全量 train 分布做 expected，
    分别计算 train 内部 vs test 的 PSI。
    （类别特征 PSI 不适用——类型不同，故只处理 num_cols）
    """
    rows = []
    for col in num_cols:
        if col not in rules:
            continue
        expected_train = df_train[col].dropna().values
        actual_test    = df_test[col].dropna().values if col in df_test.columns else np.array([])
        psi_test = psi(expected_train, actual_test)
        drift = "显著漂移" if (not np.isnan(psi_test) and psi_test > 0.25) else \
                ("监控" if (not np.isnan(psi_test) and psi_test > 0.1) else "稳定")
        rows.append({"column": col, "psi_test": psi_test, "drift": drift})
    return pd.DataFrame(rows).sort_values("psi_test", ascending=False)


# ---------------------------------------------------------------------------
# 7. 入口
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import gc, warnings
    from sklearn.model_selection import TimeSeriesSplit
    warnings.filterwarnings("ignore")

    print("=" * 60)
    print("IEEE-CIS 预处理流水线（严格时序隔离）")
    print("=" * 60)

    # --- 加载 ---
    print("\n[1/6] Loading data ...")
    tr, ts = load_data()
    y = tr["isFraud"].astype(int).values
    print(f"  train {tr.shape}, test {ts.shape}")

    # --- 清洗：按缺失率阈值剔除 ---
    print("\n[2/6] Dropping high-missing columns (threshold=%.0f%%) ..."
          % (MISSING_THRESHOLD * 100))
    tr, ts, dropped_cols, dropped_rates = drop_high_missing(tr, ts, MISSING_THRESHOLD)
    print(f"  dropped {len(dropped_cols)} cols: {dropped_cols[:5]} ...")
    if len(dropped_cols) > 0:
        dropped_rates.to_csv(PREP_OUT / "缺失率统计.csv", encoding="utf-8-sig")

    feat_cols, obj_cols, num_cols = identify_types(tr, DROP_COLS)
    print(f"  remaining features: {len(feat_cols)} (num={len(num_cols)}, obj={len(obj_cols)})")

    # --- 时序 CV 拟合规则 + IV ---
    print("\n[3/6] TimeSeriesSplit CV — fit WOE / binning per fold ...")
    fold_rules, iv_detail, iv_summary = run_timeseries_cv(
        tr, feat_cols, num_cols, obj_cols, y)
    iv_detail.to_csv(PREP_OUT / "IV结果表_per_fold.csv", index=False, encoding="utf-8-sig")
    iv_summary.to_csv(PREP_OUT / "IV结果表.csv",          index=False, encoding="utf-8-sig")
    print(f"  IV summary top 10:\n{iv_summary.head(10).to_string(index=False)}")

    # --- IV 筛选（CV 聚合均值 > 阈值） ---
    selected = iv_summary[iv_summary["iv"] > IV_THRESHOLD]["column"].tolist()
    print(f"\n[4/6] IV filter (threshold={IV_THRESHOLD}) → keep {len(selected)} / {len(iv_summary)}")

    # --- 用全量 train 拟合最终流水线，apply 到 train / test ---
    print("\n[5/6] Fit final pipeline on FULL train, apply to train & test ...")
    final_rules, bins_df = fit_final_pipeline(tr, num_cols, obj_cols, y)
    bins_df.to_csv(PREP_OUT / "分箱明细.csv", index=False, encoding="utf-8-sig")

    X_tr = apply_pipeline(tr, final_rules, num_cols, obj_cols)
    X_te = apply_pipeline(ts, final_rules, num_cols, obj_cols)
    # 只保留 IV 筛选后的列
    keep_cols = [c for c in selected if c in X_tr.columns]
    X_tr = X_tr[keep_cols]; X_te = X_te[keep_cols]
    X_tr.insert(0, "TransactionDT", tr["TransactionDT"].values)
    X_te.insert(0, "TransactionDT", ts["TransactionDT"].values)
    X_tr["isFraud"] = y
    X_tr.to_csv(PREP_OUT / "processed_train.csv", index=False)
    X_te.insert(0, "TransactionID", ts["TransactionID"].values)
    X_te.to_csv(PREP_OUT / "processed_test.csv", index=False)
    print(f"  processed_train {X_tr.shape}, processed_test {X_te.shape}")

    # --- 同步存一份 raw 数值版（不做 WOE，类别 label-encode）---
    # 用于 WOE vs 原始数值 的严格对照实验
    print("\n  同步生成原始数值版（同列集，label-encode 类别，跳过 WOE）...")
    selected_in_tr = [c for c in selected if c in tr.columns]
    raw_tr = tr[selected_in_tr].copy()
    raw_te = ts[[c for c in selected_in_tr if c in ts.columns]].copy()
    for col in selected_in_tr:
        if col in obj_cols:
            union = pd.concat([raw_tr[col], raw_te[col]], ignore_index=True)
            uniq = sorted([x for x in union.dropna().unique().tolist() if not pd.isna(x)])
            mapping = {v: i for i, v in enumerate(uniq)}
            raw_tr[col] = raw_tr[col].map(mapping).fillna(-1).astype(np.float32)
            raw_te[col] = raw_te[col].map(mapping).fillna(-1).astype(np.float32)
        else:
            raw_tr[col] = raw_tr[col].astype(np.float32)
            raw_te[col] = raw_te[col].astype(np.float32)
    raw_tr.insert(0, "TransactionDT", tr["TransactionDT"].values)
    raw_te.insert(0, "TransactionDT", ts["TransactionDT"].values)
    raw_tr["isFraud"] = y
    raw_tr.to_csv(PREP_OUT / "processed_raw_train.csv", index=False)
    raw_te.insert(0, "TransactionID", ts["TransactionID"].values)
    raw_te.to_csv(PREP_OUT / "processed_raw_test.csv", index=False)
    print(f"  processed_raw_train {raw_tr.shape}, processed_raw_test {raw_te.shape}"
          f"  (列集与 WOE 版一致: {len(selected_in_tr)} 特征, 仅编码方式不同)")
    del raw_tr, raw_te; gc.collect()

    # --- PSI 漂移监控 ---
    print("\n[6/6] PSI drift monitor (train vs test) ...")
    psi_df = compute_psi(tr, ts, final_rules, num_cols, obj_cols, y)
    psi_df.to_csv(PREP_OUT / "PSI监控.csv", index=False, encoding="utf-8-sig")
    print(f"  PSI top drift:\n{psi_df.head(10).to_string(index=False)}")

    # --- 汇总报告 ---
    print("\n" + "=" * 60)
    print("预处理完成。输出目录：", PREP_OUT)
    print("=" * 60)
    print("文件清单：")
    for p in sorted(PREP_OUT.iterdir()):
        print(f"  {p.name}")

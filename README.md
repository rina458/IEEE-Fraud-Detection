# IEEE-CIS Fraud Detection

Kaggle IEEE-CIS 欺诈检测竞赛。完整流水线：**EDA → 预处理（TimeSeriesSplit + WOE/IV/PSI）→ 建模（LGB + XGB 融合，严格时序隔离）**。

---

## 一、建模思路

### 1. 数据与问题

| 项目 | 说明 |
|---|---|
| 任务 | 二分类欺诈检测 |
| 样本 | train 590,540 / test 506,691 |
| 不平衡 | **欺诈率 3.5%，负正比 27.6:1** |
| 特征 | 交易表 394 列 + identity 表 41 列（训练集仅 24% 交易可关联 identity） |
| 时间结构 | **train: day 1→183，test: day 213→396，零重叠，Kaggle 出题时已严格按时间切分** |

### 2. 完整流程

```
EDA (eda_analysis.py)
    │
    ├─ 描述性统计 → 缺失率 / IV / PSI
    │
    ▼
预处理流水线 (preprocess.py)
    │
    ├─ 高缺失列剔除（阈值 80%）
    ├─ 卡方最优分箱（ChiMerge）
    ├─ WOE 编码（数值 + 类别，fit/transform 严格分离）
    ├─ IV 筛选（IV > 0.02 保留）
    ├─ PSI 漂移监控（train vs test）
    └─ ★ 所有 fit 仅从 fold_train 学习规则
    │
    ▼
建模流水线 (train_timeseries.py)
    │
    ├─ TimeSeriesSplit(n_splits=5, shuffle=False)  ← 严格时序
    ├─ LightGBM 原生 API（BOOSTER）
    ├─ XGBoost 原生 API（DMatrix）
    ├─ rank 归一化 + Nelder-Mead 搜权重融合
    └─ 时间漂移验证（early 25% vs late 75% day）
```

### 3. 防穿越核心设计

| 层 | 机制 |
|---|---|
| 大 train / test 切分 | Kaggle 原生时间隔离，零重叠 |
| 5 折 CV | `TimeSeriesSplit(n_splits=5, shuffle=False)` | 
| WOE / 分箱边界 | 每折 fold_train 独立拟合 |
| IV 筛选 | fold_train 聚合均值 IV |
| test 预测 | 复用全量 train 拟合的规则，**绝不碰 test 统计量** | 

### 4. 模型配置

**LightGBM**：`objective=binary, num_leaves=255, lr=0.02, num_boost_round=2000, early_stopping=100`

**XGBoost**：`max_depth=7, lr=0.02, subsample=0.8, colsample_bytree=0.85, num_boost_round=2000, early_stopping=100`

**融合**：LGB rank + XGB rank 加权，Nelder-Mead 搜最优权重。


## 二、结果

### 1. 特征筛选

| 步骤 | 操作 | 剩余列 |
|---|---|---|
| 原始数据 | 交易表 394 + identity 表 41（left join） | **434 列** |
| 剔除 ID / 标签 | TransactionID、TransactionDT、isFraud | 431 候选特征 |
| 高缺失剔除 | 缺失率 ≥ 80% 的列直接删 | **357 列**（删 74 列：V138–V166 / V322–V339 共 47 个匿名主成分、19 个 id_* 设备列、7 个 D6–D14 时间间隔列、dist2） |
| **IV 筛选**（时序 CV 折内拟合） | 5 折聚合均值 IV > 0.02 保留 | **247 列**（数值 + 类别混合） |

> **注意 IV 筛选发生在 WOE 编码之前**：先按时序 CV 每折 fold_train 计算各特征 IV，聚合均值后阈值筛选；筛选出的 247 列再统一做卡方分箱 + WOE 编码，直接喂模型。不存在"WOE 编码后再进一步筛选"这一步。

**Top 10 IV 特征**：V258 (1.12)、V243 (1.07)、V257 (1.06)、V218 (0.93)、V219 (0.92)、D5 (0.91)、V201 (0.90)、V229 (0.89)、V200 (0.88)、V259 (0.86)

**IV 分布**：IV ≥ 0.1 的强区分力特征 187 个；0.02–0.1 中等区分力 60 个；0.02 以下被淘汰 110 个。

### 2. PSI 漂移监控（train vs test，仅数值列 331 个参与）

| 等级 | 数量 | 典型列 |
|---|---|---|
| 稳定 | 323 | — |
| 监控 (0.1–0.25) | 7 | D11 (0.108), V59 (0.107), V60 (0.107), V63 (0.101), V64 (0.101), V17 (0.102), V18 (0.102) |
| **显著漂移 (>0.25)** | **1** | **id_13 (PSI = 3.02)** |

> ⚠️ 显著漂移仅 id_13 一列（identity 设备属性）。7 列监控刚好卡在 0.10 边界上，实际漂移幅度很有限，test-time 可考虑对 V17/V18/V59/V60 做分布校准。


### 3. TimeSeriesSplit 每折时间范围

| Fold | train 时间跨度 | val 时间跨度 | 状态 |
|---|---|---|---|
| 1 | day 0.0 → 22.0 | day 22.0 → 50.3 | ✅ 严格时序隔离 |
| 2 | day 0.0 → 50.3 | day 50.3 → 78.7 | ✅ |
| 3 | day 0.0 → 78.7 | day 78.7 → 107.0 | ✅ |
| 4 | day 0.0 → 107.0 | day 107.0 → 135.3 | ✅ |
| 5 | day 0.0 → 135.3 | day 135.3 → 182.0 | ✅ |

### 4. 模型 AUC（严格时序隔离版）

| 模型 | OOF AUC |
|---|---|
| LightGBM 单模型 | **0.91514** |
| XGBoost 单模型 | 0.90163 |
| **融合（LGB 0.93 / XGB 0.07）** | **0.91524** |

**每折 LGB AUC**：0.9029 / 0.9181 / 0.9089 / 0.9277 / 0.9276

**时间漂移**：早期 25% day AUC 0.9104 → 后期 75% day AUC 0.9229（**末期不降反升 +0.0125**，泛化健康）

### 5. 对比：非时序版 vs 时序版

| 版本 | OOF AUC | 说明 |
|---|---|---|
| 原脚本 StratifiedKFold (随机) | **0.97827** | 同一 card1 跨折穿越 → 乐观估计 |
| **TimeSeriesSplit (严格时序)** | **0.91524** | **真实泛化能力** |

差值 **0.063** 证实了之前的判断：随机切分会把同一用户的交易分到不同折，模型学到了 card1 级别穿越，AUC 被高估约 6%。**0.915 才是真实可部署的性能估计**。

### 6. 关键对照：WOE 编码 vs 原始数值（**严格同一 TimeSeriesSplit**）

> 这是最终、最干净的对照——用 **相同的 5 折时间切分、相同的特征集合、相同的模型参数**，唯一变量是"特征是 WOE 编码还是原始数值"。

| 指标 | WOE 编码版 | 原始数值版 | 差值 |
|---|---|---|---|
| **融合 OOF AUC** | **0.91524** | **0.82894** | **WOE 优 +0.0863** |
| LightGBM 单模型 | 0.91514 | 0.82894 | +0.0862 |
| XGBoost 单模型 | 0.90163 | 0.81671 | +0.0849 |
| 融合权重（LGB : XGB） | 0.93 : 0.07 | **1.00 : 0.00** | 原始版 XGB 被完全弃用 |
| 每折 LGB AUC | 0.9029 / 0.9181 / 0.9089 / 0.9277 / 0.9276 | 0.8982 / 0.9220 / 0.9123 / 0.9317 / 0.9339 | 原始版内部方差更大 |
| **早期 25% day AUC** | **0.9104** | **0.5563** | **原始版早期近乎随机** |
| 后期 75% day AUC | 0.9229 | 0.9287 | 原始版后期略好 |
| 特征数 | 247 | 229 | — |

**核心发现**：

1. 单折能力持平，差距在跨折一致性。 WOE 版五折 LGB 均值 0.917，原始版 0.919，单折无本质差距。全局 OOF AUC 差距（0.915 对 0.829）来自跨折预测尺度不一致：WOE 编码统一了特征尺度，各折输出更可比；原始数值版各折尺度差异大，拼成 OOF 后排序被拉低。

2. 早期 AUC 差距需谨慎解读。 0.910 对 0.556 的差距，主要因为该区间 OOF 覆盖样本极少，指标不稳定；原始版 Fold 1 单折 AUC 为 0.898，并非随机，说明不是模型早期完全失效。WOE 版在短训练窗口下更稳定。

3. 训练窗口变长后原始版单折反超。 原始版后期 AUC 0.929，略高于 WOE 版 0.923，说明数据充足时树模型自学分段可追上预分箱。但风控更看重早期与跨折稳定性。

4. 两版融合均无实质增量。 原始版 XGB 权重为 0，退化为单模型；WOE 版融合仅比 LGB 单模型高 0.0001，XGB 与 LGB 高度相关。

> 结论：在本数据集和严格时序划分下，WOE 编码的主要价值是改善跨折预测尺度一致性和早期稳定性，而非提升单折模型能力。该差异在随机切分下不可见，严格时序隔离才暴露。

---

## 三、产出文件

### 预处理（prep_output/）

| 文件 | 说明 |
|---|---|
| processed_train.csv | WOE 编码后 train（247 维 + TransactionDT + isFraud） |
| processed_test.csv |  WOE 编码后 test（247 维 + TransactionID + TransactionDT） |
| IV结果表.csv | 419 特征的 IV 聚合均值（筛选依据） |
| IV结果表_per_fold.csv |  每折逐条 IV（可追溯） |
| 分箱明细.csv | 卡方分箱边界 + 每箱 WOE |
| PSI监控.csv |  train vs test 分布漂移 |
| 缺失率统计.csv | 80%+ 缺失列清单 |

### 建模（prep_output/）

| 文件 | 说明 |
|---|---|
| submission_timeseries.csv | **最终提交文件**（506,691 行） |
| model_timeseries_metrics.json | 所有 AUC / 权重 / 时间漂移指标 |
| oof_timeseries.csv |  折外预测 + 每折时间戳（含 fold boundary） |
| feature_importance_timeseries.csv | — | LGB 特征重要性（gain） |

---

## 四、项目结构

```
IEEE/
├── README.md                # 本文档
├── .gitignore               # 数据目录 / 大文件不入库
├── eda_analysis.py          # EDA 描述性统计（仅分析，不建模）
├── preprocess.py            # ★ 预处理流水线（ChiMerge + WOE + IV + PSI，严格 TimeSeriesSplit fit/transform）
├── train_timeseries.py      # ★ 建模（TimeSeriesSplit + LightGBM / XGBoost 融合）
├── prep_output/             # 全部产出（预处理 + 建模结果，CSV/JSON）
│   ├── processed_train.csv / processed_test.csv   # WOE 编码后数据（后续建模输入）
│   ├── submission_timeseries.csv                   # ★ 最终提交文件（506,691 行）
│   ├── model_timeseries_metrics.json               # AUC / 融合权重 / 时间漂移
│   ├── oof_timeseries.csv                          # 折外预测 + 每折时间边界
│   ├── feature_importance_timeseries.csv           # LightGBM 特征重要性（gain）
│   ├── IV结果表.csv / IV结果表_per_fold.csv        # IV 筛选依据
│   ├── 分箱明细.csv                                # 卡方分箱边界 + 每箱 WOE
│   ├── PSI监控.csv                                 # train vs test 分布漂移
│   └── 缺失率统计.csv                              # 高缺失列清单
└── data/                    # 原始数据（自行下载 Kaggle IEEE-CIS，已在 .gitignore）
```

---

## 五、运行方式

```bash
# 环境（Python 3.7）
pip install pandas numpy lightgbm xgboost scikit-learn scipy

# 0. 下载数据：Kaggle IEEE-CIS Fraud Detection
#    解压后 data/ 下应有：train_transaction.xls / test_transaction.xls /
#    train_identity.xls / test_identity.xls

# 1. EDA（可选，仅做描述性统计）
python eda_analysis.py

# 2. 预处理——TimeSeriesSplit 拟合 WOE/IV/PSI，输出到 prep_output/
python preprocess.py

# 3. 建模——用 WOE 编码后数据，严格时序 5 折 + LGB/XGB 融合
python train_timeseries.py

# 产出：prep_output/submission_timeseries.csv 为最终提交文件
```

---

## 六、可继续优化

| 优先级 | 方向 | 预期收益 |
|---|---|---|
| ★★★ | **时间感知聚合特征**（按时间窗口聚合 card1 的 velocity / 频率） | +0.01–0.02 AUC（时序场景下聚合特征更关键） |
| ★★★ | **折内目标编码**（KFold mean encoding 带贝叶斯平滑） | +0.003–0.008 |
| ★★☆ | **Optuna 超参搜索**（num_leaves / lr / min_child_samples） | +0.002–0.005 |
| ★★☆ | **id_13 漂移补偿**（PSI=3.02，test-time 分布校准） | 减少单点漂移风险 |
| ★☆☆ | **CatBoost 作为第三模型** | 相关性更低，融合后 +0.002–0.004 |
| ★☆☆ | **种子袋平均**（多 seed 训练取平均） | 降低方差，+0.001–0.003 |


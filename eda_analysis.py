# -*- coding: utf-8 -*-
"""IEEE-CIS Fraud Detection - Descriptive statistics analysis"""
import pandas as pd
import numpy as np
import json
import sys
import warnings
warnings.filterwarnings("ignore")

DATA = r"d:\PyCharm\PycharmProjects\IEEE\data"

def load(name, nrows=None):
    return pd.read_csv(f"{DATA}\\{name}", nrows=nrows)

print("=" * 70)
print("1. LOADING DATA")
print("=" * 70)
train_txn = load("train_transaction.xls")
test_txn = load("test_transaction.xls")
train_id = load("train_identity.xls")
test_id = load("test_identity.xls")
sub = load("sample_submission.xls")

print(f"train_transaction shape : {train_txn.shape}")
print(f"test_transaction  shape : {test_txn.shape}")
print(f"train_identity    shape : {train_id.shape}")
print(f"test_identity     shape : {test_id.shape}")
print(f"sample_submission shape : {sub.shape}")

print("\n--- dtypes overview (train_transaction) ---")
dt = train_txn.dtypes.value_counts()
print(dt)
cat_cols = train_txn.select_dtypes(include=["object"]).columns.tolist()
num_cols = train_txn.select_dtypes(include=[np.number]).columns.tolist()
print(f"\nCategorical(object) cols: {len(cat_cols)}")
print(f"Numeric cols: {len(num_cols)}")

print("\n" + "=" * 70)
print("2. TARGET DISTRIBUTION")
print("=" * 70)
vc = train_txn["isFraud"].value_counts()
print(vc)
print(f"Fraud rate: {train_txn['isFraud'].mean():.4%}  ({vc[1]} fraud / {len(train_txn)} total)")
print(f"Imbalance ratio: {vc[0]/vc[1]:.2f} : 1")

print("\n" + "=" * 70)
print("3. MISSING VALUES (train_transaction)")
print("=" * 70)
miss = train_txn.isnull().mean().sort_values(ascending=False)
miss_nonzero = miss[miss > 0]
print(f"Columns with missing: {len(miss_nonzero)} / {train_txn.shape[1]}")
print("\nTop 25 most-missing columns:")
print(miss_nonzero.head(25).apply(lambda x: f"{x:.2%}").to_string())

# group missing by prefix
print("\n--- Missing rate by column prefix group ---")
prefix_miss = {}
for c in train_txn.columns:
    pref = c.split("_")[0] if "_" in c else c
    prefix_miss.setdefault(pref, []).append(miss[c])
for p, vals in sorted(prefix_miss.items(), key=lambda x: -np.mean(x[1])):
    print(f"  {p:12s}: n_cols={len(vals):3d}  mean_missing={np.mean(vals):.2%}  max={np.max(vals):.2%}")

print("\n" + "=" * 70)
print("4. IDENTITY MERGE COVERAGE")
print("=" * 70)
m_train = train_txn["TransactionID"].isin(train_id["TransactionID"]).mean()
m_test = test_txn["TransactionID"].isin(test_id["TransactionID"]).mean()
print(f"Train transactions with identity info : {m_train:.2%} ({train_txn['TransactionID'].isin(train_id['TransactionID']).sum()})")
print(f"Test  transactions with identity info : {m_test:.2%} ({test_txn['TransactionID'].isin(test_id['TransactionID']).sum()})")

merged = train_txn.merge(train_id, on="TransactionID", how="left")
has_id = merged["id_01"].notna()
print("\nFraud rate by identity presence:")
print(merged.groupby(has_id)["isFraud"].agg(["mean", "count"]).rename(index={True: "has_identity", False: "no_identity"}))

print("\n" + "=" * 70)
print("5. TRANSACTION AMOUNT (TransactionAmt)")
print("=" * 70)
amt = train_txn["TransactionAmt"]
print(amt.describe(percentiles=[.25, .5, .75, .9, .95, .99, .999]).to_string())
print(f"skewness: {amt.skew():.2f}   kurtosis: {amt.kurt():.2f}")
print(f"zero amounts: {(amt == 0).sum()}")
print("\nAmount stats by isFraud:")
print(train_txn.groupby("isFraud")["TransactionAmt"].agg(["count", "mean", "median", "std", "max"]).to_string())

print("\n--- Fraud rate by amount bins ---")
bins = [0, 10, 50, 100, 250, 500, 1000, 5000, np.inf]
labels = ["0-10", "10-50", "50-100", "100-250", "250-500", "500-1000", "1000-5000", "5000+"]
train_txn["amt_bin"] = pd.cut(train_txn["TransactionAmt"], bins=bins, labels=labels)
g = train_txn.groupby("amt_bin")["isFraud"].agg(["count", "mean"])
g["mean"] = g["mean"].apply(lambda x: f"{x:.3%}")
print(g.to_string())

print("\n" + "=" * 70)
print("6. CATEGORICAL / KEY FEATURE FRAUD RATES")
print("=" * 70)
def cat_stat(df, col, topn=15):
    if col not in df.columns:
        return
    st = df.groupby(col)["isFraud"].agg(["count", "mean"]).sort_values("count", ascending=False)
    st["mean"] = st["mean"].apply(lambda x: f"{x:.2%}")
    print(f"\n[{col}]  nunique={df[col].nunique()}")
    print(st.head(topn).to_string())

for c in ["ProductCD", "card4", "card6"]:
    cat_stat(train_txn, c)

print("\n--- card1 top categories ---")
cat_stat(train_txn, "card1", 10)

print("\n--- addr1 ---")
cat_stat(train_txn, "addr1", 10)

print("\n--- Email domains ---")
for c in ["P_emaildomain", "R_emaildomain"]:
    cat_stat(train_txn, c, 12)

print("\n--- C columns (counting) sample stats ---")
c_cols = [c for c in train_txn.columns if c.startswith("C") and c[1:].isdigit()]
print(train_txn[c_cols].describe().T[["mean", "std", "min", "50%", "max"]].head(14).to_string())

print("\n--- V columns summary ---")
v_cols = [c for c in train_txn.columns if c.startswith("V") and c[1:].isdigit()]
vmiss = train_txn[v_cols].isnull().mean()
print(f"V cols: {len(v_cols)}, fully-null cols: {(vmiss==1).sum()}, mean missing: {vmiss.mean():.2%}")

print("\n--- D columns summary ---")
d_cols = [c for c in train_txn.columns if c.startswith("D") and c[1:].isdigit()]
print(train_txn[d_cols].describe().T[["mean", "std", "min", "50%", "max"]].to_string())

print("\n--- M columns (match) fraud rate ---")
m_cols = [c for c in train_txn.columns if c.startswith("M") and c[1:].isdigit()]
print(f"M cols: {m_cols}")
for c in m_cols:
    st = train_txn.groupby(c)["isFraud"].agg(["count", "mean"])
    print(f"{c}: " + " | ".join([f"val{idx}: rate={r:.2%}(n={int(n)})" for idx, r, n in zip(st.index, st["mean"], st["count"])]))

print("\n" + "=" * 70)
print("7. TIME / DIMENSION STRUCTURE")
print("=" * 70)
print(f"TransactionDT range: {train_txn['TransactionDT'].min()} - {train_txn['TransactionDT'].max()}")
print(f"Approx days span: {train_txn['TransactionDT'].max()/86400:.1f} days")
print(f"Test TransactionDT range: {test_txn['TransactionDT'].min()} - {test_txn['TransactionDT'].max()}")

# fraud rate over time (daily buckets)
train_txn["day"] = (train_txn["TransactionDT"] // 86400).astype(int)
daily = train_txn.groupby("day")["isFraud"].agg(["count", "mean"])
daily["mean"] = (daily["mean"] * 100).round(2)
print("\nFraud rate by day (first 10 & last 10):")
print(daily.head(10).to_string())
print("...")
print(daily.tail(10).to_string())

print("\n" + "=" * 70)
print("8. IDENTITY FEATURES SUMMARY")
print("=" * 70)
print(f"identity cols: {train_id.shape[1]}")
id_miss = train_id.isnull().mean().sort_values(ascending=False)
print("\nTop missing identity cols:")
print(id_miss.head(15).apply(lambda x: f"{x:.2%}").to_string())
id_merged = train_txn[["TransactionID", "isFraud"]].merge(train_id, on="TransactionID", how="inner")
print(f"\nMerged rows with identity: {len(id_merged)}, fraud rate: {id_merged['isFraud'].mean():.2%}")
for c in ["DeviceType", "DeviceInfo"]:
    st = id_merged.groupby(c)["isFraud"].agg(["count", "mean"]).sort_values("count", ascending=False)
    st["mean"] = st["mean"].apply(lambda x: f"{x:.2%}")
    print(f"\n[{c}] null_rate={id_merged[c].isnull().mean():.2%}")
    print(st.head(8).to_string())

print("\n" + "=" * 70)
print("9. TRAIN/TEST DISTRIBUTION SHIFT CHECK")
print("=" * 70)
for c in ["ProductCD", "card4", "card6"]:
    tr = train_txn[c].value_counts(normalize=True)
    te = test_txn[c].value_counts(normalize=True)
    comp = pd.DataFrame({"train": tr, "test": te}).fillna(0)
    comp["diff"] = comp["train"] - comp["test"]
    print(f"\n[{c}]")
    print((comp * 100).round(2).to_string())

print("\nAmt train vs test:")
print("train:", train_txn["TransactionAmt"].describe()[["mean", "50%", "max"]].round(2).to_dict())
print("test :", test_txn["TransactionAmt"].describe()[["mean", "50%", "max"]].round(2).to_dict())

print("\n" + "=" * 70)
print("10. HIGH-CARDINALITY / CONSTANT CHECK")
print("=" * 70)
const_cols = [c for c in train_txn.columns if train_txn[c].nunique() <= 1]
print(f"Constant/near-constant columns: {len(const_cols)} -> {const_cols[:20]}")
high_card = [(c, train_txn[c].nunique()) for c in cat_cols if train_txn[c].nunique() > 50]
print(f"High-cardinality categorical cols (>50): {high_card}")

print("\nEDA COMPLETE")

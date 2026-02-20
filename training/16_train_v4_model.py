# ============================================================
# 16_train_v4_model.py
# FINAL – V1 PRODUCTION TRAINING (RAW → FEATURES)
# ============================================================

import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

# ============================================================
# PATHS (AUTO-DETECT EXCEL FILE)
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
excel_files = list(BASE_DIR.glob("*.xlsx"))

if not excel_files:
    raise FileNotFoundError(f"No Excel (.xlsx) file found in {BASE_DIR}")

DATA_PATH = excel_files[0]
ARTIFACT_PATH = BASE_DIR / "sla_breach_model_artifacts.joblib"

print(f"📄 Using dataset file: {DATA_PATH.name}")

THRESHOLD = 0.30
SLA_HOURS = 24
RANDOM_STATE = 42

# ============================================================
# FINAL FEATURE LIST (MODEL CONTRACT)
# ============================================================

FEATURE_COLUMNS = [
    "month",
    "diff_b/w_sip_and_vans_h:mm",
    "vans_all",
    "dex_all",
    "pod_ddex_all",
    "last_station",
]

# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_excel(DATA_PATH)
print(f"\nDataset loaded: {df.shape}")

# ============================================================
# 2. AUTO-DETECT TIMESTAMP COLUMNS
# ============================================================

def find_column(keywords):
    for col in df.columns:
        if any(k in col.lower() for k in keywords):
            return col
    return None

sip_col = find_column(["sip"])
vans_col = find_column(["vans", "delivery"])

if sip_col is None or vans_col is None:
    raise ValueError(
        f"Could not detect SIP/VANS timestamps.\n"
        f"SIP: {sip_col}, VANS: {vans_col}\n"
        f"Available: {list(df.columns)}"
    )

print(f"🕒 SIP column detected      : {sip_col}")
print(f"🕒 Delivery column detected : {vans_col}")

df[sip_col] = pd.to_datetime(df[sip_col], errors="coerce")
df[vans_col] = pd.to_datetime(df[vans_col], errors="coerce")

df = df.dropna(subset=[sip_col, vans_col])

# ============================================================
# 3. CREATE SLA LABEL
# ============================================================

df["transit_time_hours"] = (
    (df[vans_col] - df[sip_col]).dt.total_seconds() / 3600
)

df["sla_breach"] = (df["transit_time_hours"] > SLA_HOURS).astype(int)

print("\nSLA distribution:")
print(df["sla_breach"].value_counts())

# ============================================================
# 4. FEATURE ENGINEERING (ROBUST DEFAULTS)
# ============================================================

# Month
df["month"] = df[sip_col].dt.month

# SIP → VANS gap (core signal)
df["diff_b/w_sip_and_vans_h:mm"] = df["transit_time_hours"]

# Ops flags (safe defaults if columns missing)
df["vans_all"] = np.where(
    df.columns.str.contains("vans", case=False).any(), 1, 0
)

df["dex_all"] = np.where(
    df.columns.str.contains("dex", case=False).any(), 1, 0
)

df["pod_ddex_all"] = np.where(
    df.columns.str.contains("pod", case=False).any(), 1, 0
)

df["last_station"] = df.get("Last Station", "UNKNOWN").astype(str)

# ============================================================
# 5. FEATURE SELECTION (GUARANTEED)
# ============================================================

X = df[FEATURE_COLUMNS].copy()
y = df["sla_breach"]

for col in X.columns:
    if X[col].dtype == "object":
        X[col] = X[col].astype(str)

# ============================================================
# 6. TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    stratify=y,
    random_state=RANDOM_STATE
)

print(f"\nTrain size: {X_train.shape}")
print(f"Test size : {X_test.shape}")

# ============================================================
# 7. PREPROCESSING
# ============================================================

categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
numeric_cols = X.select_dtypes(exclude=["object"]).columns.tolist()

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols),
    ]
)

# ============================================================
# 8. MODEL (V1 – LOGISTIC REGRESSION)
# ============================================================

model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        )),
    ]
)

# ============================================================
# 9. TRAIN
# ============================================================

model.fit(X_train, y_train)

# ============================================================
# 10. EVALUATION
# ============================================================

y_prob = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_prob)

print(f"\nROC-AUC on holdout set: {roc_auc:.4f}")

# ============================================================
# 11. SAVE ARTIFACT
# ============================================================

artifacts = {
    "model": model,
    "features": FEATURE_COLUMNS,
    "threshold": THRESHOLD,
}

joblib.dump(artifacts, ARTIFACT_PATH)

print("\n✅ SLA model artifact saved successfully")
print(f"File     : {ARTIFACT_PATH.name}")
print(f"Features : {FEATURE_COLUMNS}")
print(f"Threshold: {THRESHOLD}")
print("✅ V4 model trained and saved")

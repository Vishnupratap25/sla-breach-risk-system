import pandas as pd
import pickle
from sklearn.metrics import classification_report, roc_auc_score

# ===============================
# CONFIG
# ===============================
TEST_FILE = "test_encoded.csv"
MODEL_FILE = "xgb_sla_breach_model.pkl"
OUTPUT_FILE = "sla_risk_predictions_jan_test.csv"

# Tuned threshold for SLA breach (recall-optimized)
THRESHOLD = 0.30

FEATURES = [
    "sip_hour",
    "sip_dayofweek",
    "sip_month",
    "last_station",
    "delivery_type"
]

TARGET = "sla_breach"

# ===============================
# LOAD TEST DATA
# ===============================
test_df = pd.read_csv(TEST_FILE)

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

# ===============================
# LOAD TRAINED MODEL
# ===============================
with open(MODEL_FILE, "rb") as f:
    model = pickle.load(f)

# ===============================
# PREDICTIONS
# ===============================
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= THRESHOLD).astype(int)

# ===============================
# EVALUATION
# ===============================
print("\n📊 CLASSIFICATION REPORT (TEST SET)")
print(f"Decision Threshold: {THRESHOLD}\n")
print(classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_prob)
print("📈 ROC-AUC:", round(roc_auc, 4))

# ===============================
# SLA RISK SCORING
# ===============================
test_df["sla_risk_score"] = y_prob

test_df["risk_bucket"] = pd.cut(
    test_df["sla_risk_score"],
    bins=[0.0, 0.2, 0.5, 1.0],
    labels=["Low", "Medium", "High"]
)

# ===============================
# SAVE FINAL OUTPUT
# ===============================
test_df.to_csv(OUTPUT_FILE, index=False)

print("\n✅ Evaluation & risk scoring completed successfully")
print(f"📁 Final output saved as: {OUTPUT_FILE}")

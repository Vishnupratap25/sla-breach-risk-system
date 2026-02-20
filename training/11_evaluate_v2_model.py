import pandas as pd
import pickle
from sklearn.metrics import classification_report, roc_auc_score

# ===============================
# CONFIG
# ===============================
TEST_FILE = "test_v2.csv"
MODEL_FILE = "xgb_sla_breach_model_v2.pkl"
THRESHOLD = 0.30

FEATURES = [
    "sip_hour",
    "sip_dayofweek",
    "sip_month",
    "last_station",
    "delivery_type",
    "station_breach_rate",
    "late_booking_flag"
]

TARGET = "sla_breach"

# ===============================
# LOAD DATA
# ===============================
test_df = pd.read_csv(TEST_FILE)

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

# ===============================
# LOAD MODEL
# ===============================
with open(MODEL_FILE, "rb") as f:
    model = pickle.load(f)

# ===============================
# PREDICTIONS
# ===============================
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= THRESHOLD).astype(int)

# ===============================
# METRICS
# ===============================
print("\n📊 V2 CLASSIFICATION REPORT (TEST SET)")
print(f"Decision Threshold: {THRESHOLD}\n")
print(classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_prob)
print("📈 V2 ROC-AUC:", round(roc_auc, 4))

# ===============================
# SAVE V2 OUTPUT
# ===============================
test_df["sla_risk_score_v2"] = y_prob
test_df.to_csv("sla_risk_predictions_v2.csv", index=False)

print("\n✅ V2 evaluation completed")
print("📁 Output saved as: sla_risk_predictions_v2.csv")

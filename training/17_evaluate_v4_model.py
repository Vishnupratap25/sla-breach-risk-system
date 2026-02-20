import pandas as pd
import pickle
from sklearn.metrics import classification_report, roc_auc_score

THRESHOLD = 0.30

# ===============================
# LOAD DATA
# ===============================
test_df = pd.read_csv("test_v4.csv")

TARGET = "sla_breach"
FEATURES = [c for c in test_df.columns if c != TARGET]

X_test = test_df[FEATURES]
y_test = test_df[TARGET]

# ===============================
# LOAD MODEL
# ===============================
with open("xgb_sla_breach_model_v4.pkl", "rb") as f:
    model = pickle.load(f)

# ===============================
# PREDICTIONS
# ===============================
y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= THRESHOLD).astype(int)

# ===============================
# METRICS
# ===============================
print("\n📊 V4 CLASSIFICATION REPORT (TEST SET)")
print(f"Decision Threshold: {THRESHOLD}\n")
print(classification_report(y_test, y_pred))

roc_auc = roc_auc_score(y_test, y_prob)
print("📈 V4 ROC-AUC:", round(roc_auc, 4))

# ===============================
# SAVE OUTPUT
# ===============================
test_df["sla_risk_score_v4"] = y_prob
test_df.to_csv("sla_risk_predictions_v4.csv", index=False)

print("\n✅ V4 evaluation completed")
print("📁 Saved as: sla_risk_predictions_v4.csv")

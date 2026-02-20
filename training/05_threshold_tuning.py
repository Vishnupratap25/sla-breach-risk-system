import pandas as pd
import pickle
import numpy as np
from sklearn.metrics import precision_recall_fscore_support

# ===============================
# LOAD DATA & MODEL
# ===============================
test_df = pd.read_csv("test_encoded.csv")

with open("xgb_sla_breach_model.pkl", "rb") as f:
    model = pickle.load(f)

features = [
    "sip_hour",
    "sip_dayofweek",
    "sip_month",
    "last_station",
    "delivery_type"
]

X_test = test_df[features]
y_test = test_df["sla_breach"]

# ===============================
# PREDICT PROBABILITIES
# ===============================
probs = model.predict_proba(X_test)[:, 1]

# ===============================
# THRESHOLD SEARCH
# ===============================
results = []

for threshold in np.arange(0.2, 0.6, 0.05):
    preds = (probs >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, preds, average="binary", zero_division=0
    )
    results.append((threshold, precision, recall, f1))

# ===============================
# DISPLAY RESULTS
# ===============================
print("\nThreshold | Precision | Recall | F1")
print("-----------------------------------")
for r in results:
    print(f"{r[0]:.2f}      | {r[1]:.2f}      | {r[2]:.2f}   | {r[3]:.2f}")

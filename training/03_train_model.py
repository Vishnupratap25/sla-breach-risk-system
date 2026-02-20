import pandas as pd
import pickle
from xgboost import XGBClassifier

# ===============================
# LOAD DATA (FROM PROJECT ROOT)
# ===============================
train_df = pd.read_csv("train_encoded.csv")
val_df = pd.read_csv("val_encoded.csv")

# ===============================
# FEATURES & TARGET
# ===============================
features = [
    "sip_hour",
    "sip_dayofweek",
    "sip_month",
    "last_station",
    "delivery_type"
]

target = "sla_breach"

X_train = train_df[features]
y_train = train_df[target]

X_val = val_df[features]
y_val = val_df[target]

# ===============================
# HANDLE CLASS IMBALANCE
# ===============================
scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
print("⚖️ scale_pos_weight:", round(scale_pos_weight, 2))

# ===============================
# XGBOOST MODEL
# ===============================
model = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric="logloss"
)

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=False
)

# ===============================
# SAVE TRAINED MODEL
# ===============================
MODEL_FILE = "xgb_sla_breach_model.pkl"

with open(MODEL_FILE, "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained successfully")
print(f"📁 Model saved as: {MODEL_FILE}")

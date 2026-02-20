import pandas as pd
import pickle
from xgboost import XGBClassifier

train_df = pd.read_csv("train_v2.csv")
val_df = pd.read_csv("val_v2.csv")

FEATURES = [
    "sip_hour",
    "sip_dayofweek",
    "sip_month",
    "last_station",
    "delivery_type",
    "station_breach_rate",
    "late_booking_flag"
]

X_train = train_df[FEATURES]
y_train = train_df["sla_breach"]

X_val = val_df[FEATURES]
y_val = val_df["sla_breach"]

scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

model = XGBClassifier(
    n_estimators=350,
    max_depth=6,
    learning_rate=0.04,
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

with open("xgb_sla_breach_model_v2.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ V2 model trained and saved")

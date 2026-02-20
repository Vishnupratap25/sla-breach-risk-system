import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt

# ===============================
# LOAD DATA & MODEL
# ===============================
test_df = pd.read_csv("test_encoded.csv")

with open("xgb_sla_breach_model.pkl", "rb") as f:
    model = pickle.load(f)

FEATURES = [
    "sip_hour",
    "sip_dayofweek",
    "sip_month",
    "last_station",
    "delivery_type"
]

X = test_df[FEATURES]

# ===============================
# SHAP EXPLAINER
# ===============================
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# ===============================
# GLOBAL EXPLAINABILITY
# ===============================
print("🔍 Showing global feature importance...")
shap.summary_plot(shap_values, X, show=True)

# ===============================
# LOCAL EXPLAINABILITY (1 SHIPMENT)
# ===============================
sample_index = 10  # change this to inspect any shipment

print(f"\n🔎 Explaining shipment at index {sample_index}")
shap.force_plot(
    explainer.expected_value,
    shap_values[sample_index],
    X.iloc[sample_index],
    matplotlib=True
)

plt.show()

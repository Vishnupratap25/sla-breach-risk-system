import pandas as pd

# ===============================
# LOAD DATA
# ===============================
model_df = pd.read_excel("BOMCL_INBOUND_CLEANED_FOR_SLA.xlsx")
agg_scan = pd.read_excel("scan_features_station_level.xlsx")

# ===============================
# MERGE (ONE-TO-MANY SAFE)
# ===============================
merged = model_df.merge(
    agg_scan,
    on=["last_station", "delivery_type"],
    how="left"
)

# ===============================
# HANDLE MISSING VALUES
# ===============================
merged["avg_sip_to_vans_hours"] = merged["avg_sip_to_vans_hours"].fillna(
    merged["avg_sip_to_vans_hours"].median()
)

merged["abnormal_delay_ratio"] = merged[
    "abnormal_delay_ratio"
].fillna(0)

merged["same_day_ratio"] = merged[
    "same_day_ratio"
].fillna(0)

merged["shipment_count"] = merged[
    "shipment_count"
].fillna(0)

# ===============================
# SAVE FINAL DATASET
# ===============================
merged.to_excel(
    "BOMCL_INBOUND_V4_FEATURES.xlsx",
    index=False
)

print("✅ Aggregated scan features merged safely")
print("📁 Saved as: BOMCL_INBOUND_V4_FEATURES.xlsx")

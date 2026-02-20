import pandas as pd

# ===============================
# LOAD SCAN FEATURES
# ===============================
scan_df = pd.read_excel("scan_level_features.xlsx")

# ===============================
# FIX DATA TYPES
# ===============================

# Convert same_day_delivery to numeric flag
# Adjust mapping if labels differ slightly
scan_df["same_day_delivery_flag"] = (
    scan_df["same_day_delivery"]
    .astype(str)
    .str.lower()
    .str.contains("same")
    .astype(int)
)

# Ensure numeric columns are numeric
scan_df["sip_to_vans_hours"] = pd.to_numeric(
    scan_df["sip_to_vans_hours"], errors="coerce"
)

scan_df["abnormal_sip_vans_delay"] = pd.to_numeric(
    scan_df["abnormal_sip_vans_delay"], errors="coerce"
)

# ===============================
# AGGREGATE TO STATION LEVEL
# ===============================
agg_scan = (
    scan_df
    .groupby(["last_station", "delivery_type"])
    .agg(
        avg_sip_to_vans_hours=("sip_to_vans_hours", "mean"),
        abnormal_delay_ratio=("abnormal_sip_vans_delay", "mean"),
        same_day_ratio=("same_day_delivery_flag", "mean"),
        shipment_count=("sip_to_vans_hours", "count")
    )
    .reset_index()
)

# ===============================
# SAVE AGGREGATED FEATURES
# ===============================
agg_scan.to_excel(
    "scan_features_station_level.xlsx",
    index=False
)

print("✅ Scan features aggregated safely (numeric-only)")
print("📁 Saved as: scan_features_station_level.xlsx")

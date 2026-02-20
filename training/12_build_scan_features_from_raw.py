import pandas as pd

# ===============================
# LOAD RAW DATA
# ===============================
raw = pd.read_excel("BOMCL_INBOUND - working (1).xlsx")

# Rename columns for consistency
raw = raw.rename(columns={
    "Tracking Number": "tracking_number",
    "SIP Date & Time": "sip_datetime",
    "VANS Date & Time": "vans_datetime",
    "Last Station": "last_station",
    "Delivery Type": "delivery_type",
    "Same Day Delivery": "same_day_delivery"
})

# ===============================
# PARSE DATETIMES (SAFE WAY)
# ===============================
raw["sip_datetime"] = pd.to_datetime(raw["sip_datetime"], errors="coerce")
raw["vans_datetime"] = pd.to_datetime(raw["vans_datetime"], errors="coerce")

# ===============================
# SIP → VANS DELAY (HOURS)
# ===============================
raw["sip_to_vans_hours"] = (
    (raw["vans_datetime"] - raw["sip_datetime"])
    .dt.total_seconds() / 3600
)

# Negative or invalid delays → NaN
raw.loc[raw["sip_to_vans_hours"] < 0, "sip_to_vans_hours"] = None

# ===============================
# HANDLE MISSING VANS CASES
# ===============================
# If VANS not done, delay is unknown → treat as high risk but not infinite
median_delay = raw["sip_to_vans_hours"].median()
raw["sip_to_vans_hours"] = raw["sip_to_vans_hours"].fillna(median_delay)

# ===============================
# ABNORMAL DELAY FLAG
# ===============================
mean_delay = raw["sip_to_vans_hours"].mean()
std_delay = raw["sip_to_vans_hours"].std()

raw["abnormal_sip_vans_delay"] = (
    raw["sip_to_vans_hours"] > (mean_delay + 2 * std_delay)
).astype(int)

# ===============================
# ONE ROW PER SHIPMENT
# ===============================
scan_features = raw[[
    "tracking_number",
    "sip_to_vans_hours",
    "abnormal_sip_vans_delay",
    "same_day_delivery",
    "delivery_type",
    "last_station"
]].drop_duplicates("tracking_number")

# ===============================
# SAVE FEATURES
# ===============================
scan_features.to_excel(
    "scan_level_features.xlsx",
    index=False
)

print("✅ Scan-level milestone features created successfully")
print("📁 Saved as: scan_level_features.xlsx")

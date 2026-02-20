import pandas as pd

# ===============================
# LOAD CLEAN DATA
# ===============================
df = pd.read_excel("BOMCL_INBOUND_CLEANED_FOR_SLA.xlsx")

df["sip_date_&_time"] = pd.to_datetime(df["sip_date_&_time"])

# ===============================
# DEFINE TRAIN PERIOD (NO LEAKAGE)
# ===============================
train_period = df[
    (df["sip_date_&_time"] >= "2025-11-01") &
    (df["sip_date_&_time"] <= "2025-12-31")
].copy()

# ===============================
# 1️⃣ STATION HISTORICAL BREACH RATE
# ===============================
station_breach_rate = (
    train_period
    .groupby("last_station")["sla_breach"]
    .mean()
)

df["station_breach_rate"] = df["last_station"].map(
    station_breach_rate
).fillna(station_breach_rate.mean())

# ===============================
# 2️⃣ LATE BOOKING FLAG
# ===============================
df["late_booking_flag"] = (df["sip_hour"] >= 18).astype(int)

# ===============================
# SAVE V2 DATASET
# ===============================
df.to_excel(
    "BOMCL_INBOUND_V2_FEATURES.xlsx",
    index=False
)

print("✅ V2 features added successfully")
print("📁 Saved as: BOMCL_INBOUND_V2_FEATURES.xlsx")

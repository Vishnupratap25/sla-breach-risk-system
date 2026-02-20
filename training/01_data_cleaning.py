import pandas as pd
import os

# ===============================
# LOAD DATA (SAME FOLDER)
# ===============================
FILE_NAME = "BOMCL_INBOUND - working (1).xlsx"

if not os.path.exists(FILE_NAME):
    raise FileNotFoundError(
        f"❌ File not found: {FILE_NAME}\n"
        "👉 Keep the Excel file in the same folder as this script"
    )

df = pd.read_excel(FILE_NAME)

# ===============================
# CLEAN COLUMN NAMES
# ===============================
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# ===============================
# DATETIME HANDLING
# ===============================
df["sip_date_&_time"] = pd.to_datetime(
    df["sip_date_&_time"], errors="coerce"
)

# ===============================
# TIME FEATURES
# ===============================
df["sip_hour"] = df["sip_date_&_time"].dt.hour
df["sip_dayofweek"] = df["sip_date_&_time"].dt.dayofweek
df["sip_month"] = df["sip_date_&_time"].dt.month

# ===============================
# TARGET VARIABLE
# ===============================
df["sla_breach"] = df["same_day_delivery"].apply(
    lambda x: 1 if str(x).lower().startswith("delayed") else 0
)

# ===============================
# HANDLE NULLS
# ===============================
df["last_station"] = df["last_station"].fillna("unknown")
df["delivery_type"] = df["delivery_type"].fillna("unknown")

# ===============================
# FINAL DATASET
# ===============================
final_cols = [
    "sip_date_&_time",
    "sip_hour",
    "sip_dayofweek",
    "sip_month",
    "last_station",
    "delivery_type",
    "sla_breach"
]

df_final = df[final_cols]

# ===============================
# SAVE OUTPUT
# ===============================
OUTPUT_FILE = "BOMCL_INBOUND_CLEANED_FOR_SLA.xlsx"
df_final.to_excel(OUTPUT_FILE, index=False)

print("✅ Data cleaning completed successfully")
print(f"📁 Output saved as: {OUTPUT_FILE}")

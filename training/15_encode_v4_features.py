import pandas as pd

# ===============================
# LOAD DATA
# ===============================
df = pd.read_excel("BOMCL_INBOUND_V4_FEATURES.xlsx")
df["sip_date_&_time"] = pd.to_datetime(df["sip_date_&_time"])

# ===============================
# TIME-BASED SPLIT
# ===============================
train_df = df[
    (df["sip_date_&_time"] >= "2025-11-01") &
    (df["sip_date_&_time"] <= "2025-12-31")
].copy()

val_df = df[
    (df["sip_date_&_time"] >= "2026-01-01") &
    (df["sip_date_&_time"] <= "2026-01-15")
].copy()

test_df = df[
    (df["sip_date_&_time"] >= "2026-01-16") &
    (df["sip_date_&_time"] <= "2026-01-31")
].copy()

# ===============================
# FREQUENCY ENCODING (TRAIN ONLY)
# ===============================
for col in ["last_station", "delivery_type"]:
    freq_map = train_df[col].value_counts(normalize=True)

    train_df[col] = train_df[col].map(freq_map)
    val_df[col] = val_df[col].map(freq_map)
    test_df[col] = test_df[col].map(freq_map)

    # Unseen categories → 0
    train_df[col] = train_df[col].fillna(0)
    val_df[col] = val_df[col].fillna(0)
    test_df[col] = test_df[col].fillna(0)

# ===============================
# DROP RAW DATETIME
# ===============================
for d in [train_df, val_df, test_df]:
    d.drop(columns=["sip_date_&_time"], inplace=True)

# ===============================
# SAVE
# ===============================
train_df.to_csv("train_v4.csv", index=False)
val_df.to_csv("val_v4.csv", index=False)
test_df.to_csv("test_v4.csv", index=False)

print("✅ V4 frequency encoding & split completed")
print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

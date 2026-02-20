import pandas as pd

# ===============================
# LOAD V2 DATA
# ===============================
df = pd.read_excel("BOMCL_INBOUND_V2_FEATURES.xlsx")

df["sip_date_&_time"] = pd.to_datetime(df["sip_date_&_time"])
df = df.sort_values("sip_date_&_time").reset_index(drop=True)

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
# FREQUENCY ENCODING
# ===============================
def freq_encode(train, val, test, col):
    freq = train[col].value_counts(normalize=True)
    train[col] = train[col].map(freq)
    val[col] = val[col].map(freq).fillna(0)
    test[col] = test[col].map(freq).fillna(0)
    return train, val, test

for col in ["last_station", "delivery_type"]:
    train_df, val_df, test_df = freq_encode(train_df, val_df, test_df, col)

# ===============================
# DROP DATETIME
# ===============================
for d in [train_df, val_df, test_df]:
    d.drop(columns=["sip_date_&_time"], inplace=True)

# ===============================
# SAVE V2 FILES
# ===============================
train_df.to_csv("train_v2.csv", index=False)
val_df.to_csv("val_v2.csv", index=False)
test_df.to_csv("test_v2.csv", index=False)

print("✅ V2 feature encoding completed")

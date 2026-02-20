import pandas as pd

# ===============================
# LOAD CLEANED DATA
# ===============================
FILE_NAME = "BOMCL_INBOUND_CLEANED_FOR_SLA.xlsx"
df = pd.read_excel(FILE_NAME)

# Ensure datetime & sort
df["sip_date_&_time"] = pd.to_datetime(df["sip_date_&_time"])
df = df.sort_values("sip_date_&_time").reset_index(drop=True)

# ===============================
# TIME-BASED SPLIT (CORRECT DATES)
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

print("📊 Time-based split completed")
print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

# ===============================
# FREQUENCY ENCODING
# ===============================
def frequency_encoding(train, val, test, col):
    freq = train[col].value_counts(normalize=True)
    train[col] = train[col].map(freq)
    val[col] = val[col].map(freq).fillna(0)
    test[col] = test[col].map(freq).fillna(0)
    return train, val, test

for col in ["last_station", "delivery_type"]:
    train_df, val_df, test_df = frequency_encoding(
        train_df, val_df, test_df, col
    )

# ===============================
# DROP DATETIME COLUMN
# ===============================
train_df.drop(columns=["sip_date_&_time"], inplace=True)
val_df.drop(columns=["sip_date_&_time"], inplace=True)
test_df.drop(columns=["sip_date_&_time"], inplace=True)

# ===============================
# SAVE DATASETS
# ===============================
train_df.to_csv("train_encoded.csv", index=False)
val_df.to_csv("val_encoded.csv", index=False)
test_df.to_csv("test_encoded.csv", index=False)

print("✅ Feature encoding completed successfully")
print("📁 Files saved:")
print(" - train_encoded.csv")
print(" - val_encoded.csv")
print(" - test_encoded.csv")

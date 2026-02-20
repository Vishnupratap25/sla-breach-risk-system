import pandas as pd

df = pd.read_excel("BOMCL_INBOUND_CLEANED_FOR_SLA.xlsx")

print("Min date:", df["sip_date_&_time"].min())
print("Max date:", df["sip_date_&_time"].max())
print(df["sip_date_&_time"].dt.month.value_counts())

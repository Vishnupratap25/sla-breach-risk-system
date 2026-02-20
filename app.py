# ==========================================================
# IMPORTS
# ==========================================================
import streamlit as st

st.set_page_config(
    page_title="SLA Breach Risk Predictor",
    page_icon="📦",
    layout="wide"
)

import pandas as pd
import numpy as np
import pickle
import shap
import matplotlib.pyplot as plt

# ==========================================================
# LIGHT UI STYLING (NO LAYOUT CHANGE)
# ==========================================================
st.markdown("""
<style>
[data-testid="metric-container"] {
    background: #f8fafc;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 0 6px 16px rgba(0,0,0,0.06);
}

.dataframe tbody tr:hover {
    background-color: #f1f5f9 !important;
}

.shap-box {
    background: #ffffff;
    padding: 18px;
    border-radius: 16px;
    box-shadow: 0 8px 20px rgba(0,0,0,0.08);
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# ==========================================================
# CONFIG
# ==========================================================
MODEL_PATH = "xgb_sla_breach_model.pkl"
THRESHOLD = 0.30

# ==========================================================
# LOAD MODEL
# ==========================================================
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

explainer = shap.TreeExplainer(model)

# ==========================================================
# FEATURE ALIGNMENT
# ==========================================================
def align_features_to_model(X: pd.DataFrame, model) -> pd.DataFrame:
    expected = model.get_booster().feature_names
    extra = set(X.columns) - set(expected)
    if extra:
        X = X.drop(columns=list(extra))
    return X[expected]

# ==========================================================
# PREPROCESSING
# ==========================================================
def preprocess_raw_ops_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    COLUMN_MAP = {
        "sip_datetime": [
            "sip_date_and_time",
            "SIPS Date Time Loc Latest",
            "SIPS Date Time Latest",
            "SIP Date Time"
        ],
        "vans_datetime": [
            "vans_date_and_time",
            "VANS Date Time Loc Latest",
            "VANS Date Time"
        ],
        "vans_all": ["VANS All", "vans_all"],
        "dex_all": ["DEX All", "dex_all"],
        "pod_ddex_all": ["POD DDEX All", "pod_ddex_all"],
        "last_station": ["Last Station", "last_station"],
        "delivery_type": ["Delivery Type", "delivery_type"]
    }

    def resolve(aliases):
        for a in aliases:
            if a in df.columns:
                return a
        return None

    sip_col = resolve(COLUMN_MAP["sip_datetime"])
    vans_col = resolve(COLUMN_MAP["vans_datetime"])

    if sip_col is None or vans_col is None:
        raise ValueError("SIP / VANS datetime column not found")

    df["sip_date_and_time"] = pd.to_datetime(df[sip_col], errors="coerce")
    df["vans_date_and_time"] = pd.to_datetime(df[vans_col], errors="coerce")

    df["sip_hour"] = df["sip_date_and_time"].dt.hour
    df["sip_dayofweek"] = df["sip_date_and_time"].dt.dayofweek
    df["sip_month"] = df["sip_date_and_time"].dt.month

    df["diff_b/w_sip_and_vans_h:mm"] = (
        (df["vans_date_and_time"] - df["sip_date_and_time"])
        .dt.total_seconds() / 3600
    )

    def flag_to_binary(x):
        if pd.isna(x):
            return 0
        x = str(x).lower()
        return 0 if "not" in x or "no" in x else 1

    for logical, aliases in [
        ("vans_all", COLUMN_MAP["vans_all"]),
        ("dex_all", COLUMN_MAP["dex_all"]),
        ("pod_ddex_all", COLUMN_MAP["pod_ddex_all"]),
    ]:
        col = resolve(aliases)
        df[logical] = df[col].apply(flag_to_binary) if col else 0

    def frequency_encode(series):
        freq = series.value_counts(normalize=True)
        return series.map(freq).fillna(0)

    last_station_col = resolve(COLUMN_MAP["last_station"])
    delivery_type_col = resolve(COLUMN_MAP["delivery_type"])

    df["last_station"] = frequency_encode(df[last_station_col]) if last_station_col else 0
    df["delivery_type"] = frequency_encode(df[delivery_type_col]) if delivery_type_col else 0

    FEATURES = [
        "sip_hour",
        "sip_dayofweek",
        "sip_month",
        "diff_b/w_sip_and_vans_h:mm",
        "vans_all",
        "dex_all",
        "pod_ddex_all",
        "last_station",
        "delivery_type",
    ]

    return df[FEATURES].fillna(0)

# ==========================================================
# UI
# ==========================================================
st.title("📦 SLA Breach Risk Predictor")
st.write(
    "Upload **raw inbound ops data** (Excel or CSV). "
    "The system internally converts it and scores SLA breach risk."
)

st.info(
    """
**Risk interpretation**
- 🟢 < 0.30 → Low risk  
- 🟠 0.30 – 0.60 → Medium risk  
- 🔴 > 0.60 → High risk
"""
)

uploaded_file = st.file_uploader(
    "Upload Ops File",
    type=["xlsx", "csv"]
)

if uploaded_file:
    raw_df = (
        pd.read_excel(uploaded_file)
        if uploaded_file.name.endswith(".xlsx")
        else pd.read_csv(uploaded_file)
    )

    st.success(f"File loaded: {raw_df.shape[0]} rows")

    st.subheader("🔍 Raw Data Preview")
    st.dataframe(raw_df.head(), use_container_width=True)

    # -------- PREPROCESS + PREDICT --------
    X = preprocess_raw_ops_data(raw_df)
    X = align_features_to_model(X, model)

    probs = model.predict_proba(X)[:, 1]
    raw_df["sla_breach_risk"] = np.round(probs, 3)
    raw_df["risk_level"] = np.where(
        probs > 0.6, "High",
        np.where(probs >= THRESHOLD, "Medium", "Low")
    )

    # ✅ ADD ONLY THESE LINES (FIX)
    raw_df["sip_hour"] = X["sip_hour"].values
    raw_df["sip_dayofweek"] = X["sip_dayofweek"].values
    raw_df["sip_month"] = X["sip_month"].values

    # -------- KPIs --------
    c1, c2, c3 = st.columns(3)
    c1.metric("📦 Total Shipments", len(raw_df))
    c2.metric("🔴 High Risk Shipments", (raw_df["risk_level"] == "High").sum())
    c3.metric("📊 Average Risk", f"{raw_df['sla_breach_risk'].mean():.2%}")

    # -------- TABLE --------
    st.subheader("📊 Top High-Risk Shipments")

    def highlight_risk(row):
        if row["risk_level"] == "High":
            return ["background-color: #fee2e2"] * len(row)
        elif row["risk_level"] == "Medium":
            return ["background-color: #fff7ed"] * len(row)
        else:
            return ["background-color: #ecfdf5"] * len(row)

    top_df = raw_df.sort_values("sla_breach_risk", ascending=False).head(20)

    st.dataframe(
        top_df.style.apply(highlight_risk, axis=1),
        use_container_width=True
    )

    st.download_button(
        "⬇️ Download Scored File",
        raw_df.to_csv(index=False),
        "sla_scored_output.csv",
        "text/csv"
    )

    # -------- INTERACTIVE SHAP --------
    st.markdown('<div class="shap-box">', unsafe_allow_html=True)
    st.subheader("🧠 SHAP Explanation")

    selected_idx = st.selectbox(
        "🎯 Select shipment to explain",
        top_df.index,
        format_func=lambda x: f"Index {x} | Risk {raw_df.loc[x, 'sla_breach_risk']:.2f}"
    )

    X_single = X.loc[[selected_idx]]
    shap_vals = explainer.shap_values(X_single)[0]

    fig, ax = plt.subplots(figsize=(9, 4))
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_vals,
            base_values=explainer.expected_value,
            data=X_single.iloc[0],
            feature_names=X.columns
        ),
        show=False
    )
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("</div>", unsafe_allow_html=True)

    # ==========================================================
    # 📊 INTERACTIVE INSIGHTS DASHBOARD (BOTTOM)
    # ==========================================================
    st.subheader("📊 Interactive SLA Risk Insights")

    d1, d2, d3 = st.columns(3)

    with d1:
        st.bar_chart(raw_df["risk_level"].value_counts())

    with d2:
        st.line_chart(
            raw_df.groupby("sip_hour")["sla_breach_risk"].mean().sort_index()
        )

    with d3:
        shap_global = np.abs(explainer.shap_values(X)).mean(axis=0)
        st.bar_chart(
            pd.Series(shap_global, index=X.columns)
            .sort_values(ascending=False)
            .head(6)
        )

st.markdown("---")
st.caption("⚙️ XGBoost | TreeSHAP | Interactive Explainability | SLA Risk Prediction Engine")

import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

st.set_page_config(
    page_title="AquaPulse | IoT Aquaponics Anomaly Console",
    page_icon="💧",
    layout="wide",
)

@st.cache_data
def load_data():
    df = pd.read_csv("aquapulse_hourly.csv")
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df

df = load_data()

# Sidebar controls
st.sidebar.title("AquaPulse Controls")
st.sidebar.caption("DSAIL Research Prototype | IoTPond2.csv (172,249 raw rows)")

mode = st.sidebar.radio(
    "Signal View Mode",
    ["Sanitized (Tier 1 Filtered)", "Raw (Unfiltered Sensor Feed)"],
    index=0,
)

min_dt, max_dt = df["timestamp"].min().to_pydatetime(), df["timestamp"].max().to_pydatetime()
date_range = st.sidebar.slider(
    "Inspection Window",
    min_value=min_dt,
    max_value=max_dt,
    value=(min_dt, max_dt),
    format="YYYY-MM-DD",
)

filtered = df[(df["timestamp"] >= date_range[0]) & (df["timestamp"] <= date_range[1])].copy()

# Header
st.title("AquaPulse — Edge-to-Cloud Aquaculture Anomaly Console")
st.markdown(
    "Two-tier anomaly detection separating **deterministic sensor/hardware faults** "
    "(Tier 1: DS18B20 `-127°C`, pH `< 0 / > 14`, MQ-137 `> 1e6`) from **multivariate biological stress events** "
    "(Tier 2: Isolation Forest on sanitized water-quality telemetry)."
)

# KPI Strip
total_rows = int(filtered["row_count"].sum())
hw_faults = int(filtered["is_hw_fault"].sum())
bio_flags = int(filtered["is_bio_anomaly"].sum())
outage_gaps = int(filtered["is_outage_gap"].sum())
max_gap_hr = float(filtered["gap_sec"].max() / 3600) if len(filtered) > 0 else 0.0
hw_pct = (hw_faults / total_rows * 100) if total_rows > 0 else 0.0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Telemetry Rows", f"{total_rows:,}")
c2.metric("Tier 1 HW Faults", f"{hw_faults:,}", f"{hw_pct:.1f}% of feed", delta_color="inverse")
c3.metric("Tier 2 Bio Stress", f"{bio_flags:,}", "Sanitized Isolation Forest")
c4.metric("Outage Gaps > 60s", f"{outage_gaps:,}")
c5.metric("Max Blackout Gap", f"{max_gap_hr:.2f} hrs")

tab1, tab2, tab3, tab4 = st.tabs([
    "Telemetry Comparison",
    "Tier 1 vs. Tier 2 Anomalies",
    "Network & Outage Audit",
    "Flagged Hours & Export",
])

with tab1:
    st.subheader(f"Hourly Water-Quality Telemetry — {mode}")
    temp_col = "Temperature_clean" if "Sanitized" in mode else "Temperature_C"
    ph_col = "pH_clean" if "Sanitized" in mode else "pH"
    amm_col = "Ammonia_clean" if "Sanitized" in mode else "Ammonia_raw"

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("**Temperature (°C)**")
        st.line_chart(filtered.set_index("timestamp")[temp_col])
        st.markdown("**pH Level**")
        st.line_chart(filtered.set_index("timestamp")[ph_col])
        st.markdown("**Ammonia (median raw / sanitized)**")
        st.line_chart(filtered.set_index("timestamp")[amm_col])
    with col_b:
        st.markdown("**Dissolved Oxygen (raw)**")
        st.line_chart(filtered.set_index("timestamp")["DO_raw"])
        st.markdown("**Turbidity (NTU)**")
        st.line_chart(filtered.set_index("timestamp")["Turbidity_NTU"])
        st.markdown("**Nitrate (raw)**")
        st.line_chart(filtered.set_index("timestamp")["Nitrate_raw"])

with tab2:
    st.subheader("Hardware Faults vs. Biological Stress Events (Hourly Counts)")
    chart_df = filtered[["timestamp", "is_hw_fault", "is_bio_anomaly"]].melt(
        "timestamp", var_name="Anomaly_Type", value_name="Count"
    )
    chart_df["Anomaly_Type"] = chart_df["Anomaly_Type"].map({
        "is_hw_fault": "Tier 1: Hardware Fault",
        "is_bio_anomaly": "Tier 2: Biological Stress",
    })
    bar = (
        alt.Chart(chart_df)
        .mark_bar()
        .encode(
            x=alt.X("timestamp:T", title="Timestamp"),
            y=alt.Y("Count:Q", title="Flagged Rows per Hour"),
            color=alt.Color(
                "Anomaly_Type:N",
                scale=alt.Scale(
                    domain=["Tier 1: Hardware Fault", "Tier 2: Biological Stress"],
                    range=["#dc2626", "#f59e0b"],
                ),
            ),
            tooltip=["timestamp:T", "Anomaly_Type:N", "Count:Q"],
        )
        .properties(height=360)
    )
    st.altair_chart(bar, use_container_width=True)

    st.markdown("**Tier 1 Hardware Fault Breakdown**")
    f1, f2, f3 = st.columns(3)
    f1.metric("DS18B20 Disconnects (-127°C / OOB)", f"{int(filtered['fault_temp_ds18b20'].sum()):,}")
    f2.metric("pH Probe Failures (<0 or >14)", f"{int(filtered['fault_ph_bounds'].sum()):,}")
    f3.metric("MQ-137 Overflow / NaN (>1e6)", f"{int(filtered['fault_ammonia_overflow'].sum()):,}")

with tab3:
    st.subheader("Connectivity & Outage Diagnostics")
    st.markdown(
        "Explicitly logs telemetry dropouts (`gap > 60s`) rather than silently interpolating "
        "fake sensor curves across dead network windows."
    )
    gap_df = filtered.copy()
    gap_df["max_gap_hours"] = gap_df["gap_sec"] / 3600.0
    st.bar_chart(gap_df.set_index("timestamp")["max_gap_hours"])

    worst = gap_df.sort_values("gap_sec", ascending=False).head(10)[
        ["timestamp", "max_gap_hours", "is_outage_gap", "row_count"]
    ]
    st.markdown("**Top 10 Longest Outage Windows**")
    st.dataframe(worst, use_container_width=True)

with tab4:
    st.subheader("Inspect & Export Flagged Hours")
    only_flagged = st.checkbox("Show only hours with Tier 1 or Tier 2 flags", value=True)
    table_df = filtered.copy()
    if only_flagged:
        table_df = table_df[(table_df["is_hw_fault"] > 0) | (table_df["is_bio_anomaly"] > 0)]
    st.dataframe(table_df, use_container_width=True)

    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Filtered Hourly Audit CSV",
        data=csv_bytes,
        file_name="aquapulse_audit_export.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "AquaPulse v1 | Built by Brian David Amai (DeKUT BSc Telecommunication & Information Engineering) "
    "| Data source: HiPIC Aquaponics IoT Dataset (IoTPond2.csv, CC BY 4.0)"
)

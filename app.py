import sqlite3
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="AquaPulse v2 | Multi-Pond IoT Fleet Console",
    page_icon="💧",
    layout="wide",
)

BASE_DIR = Path(__file__).parent


@st.cache_data
def load_csv(filename: str) -> pd.DataFrame:
    path = BASE_DIR / filename
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


@st.cache_data
def load_hourly() -> pd.DataFrame:
    df = load_csv("aquapulse_hourly.csv")
    if not df.empty and "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


fleet_df = load_csv("aquapulse_fleet_summary.csv")
scorecard_df = load_csv("aquapulse_sensor_scorecard.csv")
hourly_df = load_hourly()

# Sidebar
st.sidebar.title("AquaPulse v2 Controls")
st.sidebar.caption("Production-grade multi-pond IoT telemetry & anomaly platform")

mode = st.sidebar.radio(
    "Signal View Mode (Hourly Deep-Dive)",
    ["Sanitized (Tier 1 Filtered)", "Raw (Unfiltered Sensor Feed)"],
)

pond_options = ["All Ponds (Fleet)"] + (
    sorted(scorecard_df["pond"].unique().tolist()) if not scorecard_df.empty else []
)
selected_pond = st.sidebar.selectbox("Scorecard Pond Filter", pond_options)

if not hourly_df.empty:
    min_dt = hourly_df["timestamp"].min().to_pydatetime()
    max_dt = hourly_df["timestamp"].max().to_pydatetime()
    date_range = st.sidebar.slider(
        "IoTPond2 Inspection Window",
        min_value=min_dt,
        max_value=max_dt,
        value=(min_dt, max_dt),
        format="YYYY-MM-DD",
    )
    filtered = hourly_df[
        (hourly_df["timestamp"] >= date_range[0]) & (hourly_df["timestamp"] <= date_range[1])
    ].copy()
else:
    filtered = pd.DataFrame()

# Header
st.title("AquaPulse v2 — Multi-Pond IoT Fleet & Anomaly Console")
st.markdown(
    "End-to-end **schema normalization** (`schema_registry.py`), **proactive fault & drift diagnostics** "
    "(`config/sensor_profiles.yaml` + `fault_engine.py`), and **live MQTT quarantine ingestion** "
    "(`mqtt_ingest.py`) across all 11 aquaponics ponds."
)

# Fleet KPI Strip
if not fleet_df.empty:
    f_rows = int(fleet_df["rows"].sum())
    f_hw = int(fleet_df["hw_faults"].sum())
    f_flat = int(fleet_df["flatline_rows"].sum())
    f_slew = int(fleet_df["slew_spikes"].sum())
    f_drift = int(fleet_df["drift_warnings"].sum())
    f_hw_pct = (f_hw / f_rows * 100.0) if f_rows else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Fleet Telemetry Rows", f"{f_rows:,}", f"{len(fleet_df)} ponds")
    k2.metric("Hardware Faults", f"{f_hw:,}", f"{f_hw_pct:.1f}% of fleet", delta_color="inverse")
    k3.metric("Flatlined Rows", f"{f_flat:,}", "Frozen / stuck probes")
    k4.metric("Slew-Rate Spikes", f"{f_slew:,}", "Impossible jumps")
    k5.metric("Drift Warnings", f"{f_drift:,}", "Rolling 24h median shift")

tab_fleet, tab_scorecard, tab_deepdive, tab_outages, tab_live = st.tabs([
    "Fleet Overview (11 Ponds)",
    "Sensor Reliability Scorecards",
    "Tier 1 vs. Tier 2 (IoTPond2)",
    "Network & Outage Audit",
    "Live MQTT & Quarantine",
])

with tab_fleet:
    st.subheader("Fleet-Wide Fault Profile Across All 11 Ponds")
    if not fleet_df.empty:
        melt_df = fleet_df[["pond", "hw_faults", "flatline_rows", "slew_spikes", "drift_warnings"]].melt(
            "pond", var_name="Failure_Mode", value_name="Rows"
        )
        melt_df["Failure_Mode"] = melt_df["Failure_Mode"].map({
            "hw_faults": "Hardware Bounds / Fault Code",
            "flatline_rows": "Flatline / Frozen Probe",
            "slew_spikes": "Slew-Rate Spike",
            "drift_warnings": "Rolling Drift Warning",
        })
        chart = (
            alt.Chart(melt_df)
            .mark_bar()
            .encode(
                x=alt.X("pond:N", title="Pond"),
                y=alt.Y("Rows:Q", title="Flagged Rows"),
                color=alt.Color(
                    "Failure_Mode:N",
                    scale=alt.Scale(
                        domain=[
                            "Hardware Bounds / Fault Code",
                            "Flatline / Frozen Probe",
                            "Slew-Rate Spike",
                            "Rolling Drift Warning",
                        ],
                        range=["#dc2626", "#6366f1", "#f59e0b", "#14b8a6"],
                    ),
                ),
                tooltip=["pond:N", "Failure_Mode:N", "Rows:Q"],
            )
            .properties(height=360)
        )
        st.altair_chart(chart, width="stretch")

        st.markdown("**Fleet Summary Table**")
        st.dataframe(fleet_df, width="stretch")
    else:
        st.warning("aquapulse_fleet_summary.csv not found.")

with tab_scorecard:
    st.subheader(f"Sensor Reliability Scorecards — {selected_pond}")
    if not scorecard_df.empty:
        sc = (
            scorecard_df
            if selected_pond == "All Ponds (Fleet)"
            else scorecard_df[scorecard_df["pond"] == selected_pond]
        )
        bar = (
            alt.Chart(sc)
            .mark_bar()
            .encode(
                x=alt.X("sensor:N", title="Canonical Sensor"),
                y=alt.Y("reliability_pct:Q", title="Reliability (%)", scale=alt.Scale(domain=[0, 100])),
                color=alt.Color("pond:N", title="Pond"),
                tooltip=["pond:N", "sensor:N", "reliability_pct:Q", "hw_faults:Q", "flatline_rows:Q", "slew_spikes:Q", "drift_warnings:Q"],
            )
            .properties(height=340)
        )
        st.altair_chart(bar, width="stretch")
        st.dataframe(sc.sort_values(["reliability_pct", "pond"]), width="stretch")
    else:
        st.warning("aquapulse_sensor_scorecard.csv not found.")

with tab_deepdive:
    st.subheader(f"IoTPond2 Hourly Telemetry & Anomaly Breakdown — {mode}")
    if not filtered.empty:
        temp_col = "Temperature_clean" if "Sanitized" in mode else "Temperature_C"
        ph_col = "pH_clean" if "Sanitized" in mode else "pH"
        amm_col = "Ammonia_clean" if "Sanitized" in mode else "Ammonia_raw"

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Temperature (°C)**")
            st.line_chart(filtered.set_index("timestamp")[temp_col])
            st.markdown("**pH Level**")
            st.line_chart(filtered.set_index("timestamp")[ph_col])
        with col_b:
            st.markdown("**Ammonia (raw / sanitized)**")
            st.line_chart(filtered.set_index("timestamp")[amm_col])
            st.markdown("**Dissolved Oxygen (raw)**")
            st.line_chart(filtered.set_index("timestamp")["DO_raw"])

        chart_df = filtered[["timestamp", "is_hw_fault", "is_bio_anomaly"]].melt(
            "timestamp", var_name="Anomaly_Type", value_name="Count"
        )
        chart_df["Anomaly_Type"] = chart_df["Anomaly_Type"].map({
            "is_hw_fault": "Tier 1: Hardware Fault",
            "is_bio_anomaly": "Tier 2: Biological Stress",
        })
        t_bar = (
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
            .properties(height=320)
        )
        st.altair_chart(t_bar, width="stretch")
    else:
        st.warning("aquapulse_hourly.csv not found.")

with tab_outages:
    st.subheader("Connectivity & Outage Diagnostics (IoTPond2)")
    if not filtered.empty:
        gap_df = filtered.copy()
        gap_df["max_gap_hours"] = gap_df["gap_sec"] / 3600.0
        st.bar_chart(gap_df.set_index("timestamp")["max_gap_hours"])
        worst = gap_df.sort_values("gap_sec", ascending=False).head(10)[
            ["timestamp", "max_gap_hours", "is_outage_gap", "row_count"]
        ]
        st.markdown("**Top 10 Longest Outage Windows**")
        st.dataframe(worst, width="stretch")

with tab_live:
    st.subheader("Live MQTT Ingestion & Quarantine Monitor")
    live_db = BASE_DIR / "aquapulse_live.db"
    if live_db.exists():
        conn = sqlite3.connect(live_db)
        tel_df = pd.read_sql_query(
            "SELECT * FROM telemetry_live ORDER BY id DESC LIMIT 50", conn
        )
        quar_df = pd.read_sql_query(
            "SELECT * FROM quarantine_live ORDER BY id DESC LIMIT 50", conn
        )
        conn.close()

        c1, c2 = st.columns(2)
        c1.metric("Live Packets Ingested", len(tel_df))
        c2.metric("Quarantined Packets", len(quar_df))
        st.markdown("**Recent Live Telemetry (`telemetry_live`)**")
        st.dataframe(tel_df, width="stretch")
        st.markdown("**Quarantined Payloads (`quarantine_live`)**")
        st.dataframe(quar_df, width="stretch")
    else:
        st.info(
            "No local `aquapulse_live.db` detected in this environment. "
            "Run `python mqtt_ingest.py` locally to stream live ESP32/MQTT packets on "
            "`aquapulse/+/telemetry` and populate the quarantine monitor."
        )

st.divider()
st.caption(
    "AquaPulse v2 | Built by Brian David Amai (DeKUT BSc Telecommunication & Information Engineering) "
    "| Data source: HiPIC Aquaponics IoT Dataset (11 Ponds, 1,114,969 rows, CC BY 4.0)"
)

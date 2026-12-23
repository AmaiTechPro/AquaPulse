import sqlite3
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest

CSV_FILE = "IoTPond2.csv"
DB_FILE = "aquapulse.db"
HOURLY_CSV = "aquapulse_hourly.csv"

def run_pipeline():
    print(f"[1/4] Loading {CSV_FILE}...")
    df = pd.read_csv(CSV_FILE)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={
        "created_at": "timestamp",
        "Temperature (C)": "Temperature_C",
        "Turbidity (NTU)": "Turbidity_NTU",
        "Dissolved Oxygen(g/ml)": "DO_raw",
        "PH": "pH",
        "Ammonia(g/ml)": "Ammonia_raw",
        "Nitrate(g/ml)": "Nitrate_raw",
        "Fish_Length (cm)": "Fish_Length_cm",
        "Fish_Weight (g)": "Fish_Weight_g",
    })
    df["timestamp"] = pd.to_datetime(
        df["timestamp"].astype(str).str.replace(r"\s+(CET|CEST|UTC)$", "", regex=True).str.strip(),
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce"
    )
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    # Gap detection
    df["gap_sec"] = df["timestamp"].diff().dt.total_seconds().fillna(0)
    df["is_outage_gap"] = (df["gap_sec"] > 60).astype(int)

    # ---------------------------------------------------------
    # TIER 1: Deterministic Physics / Hardware Fault Filters
    # ---------------------------------------------------------
    print("[2/4] Running Tier 1 hardware-fault rules...")
    df["fault_temp_ds18b20"] = (df["Temperature_C"] == -127.0) | (df["Temperature_C"] < 0) | (df["Temperature_C"] > 50)
    df["fault_ph_bounds"] = (df["pH"] < 0.0) | (df["pH"] > 14.0)
    df["fault_ammonia_overflow"] = df["Ammonia_raw"].isna() | (df["Ammonia_raw"] > 1e6)
    df["fault_turbidity_sat"] = (df["Turbidity_NTU"] >= 100.0)

    df["is_hw_fault"] = (
        df["fault_temp_ds18b20"] | df["fault_ph_bounds"] | df["fault_ammonia_overflow"]
    ).astype(int)

    # ---------------------------------------------------------
    # TIER 2: Multivariate Isolation Forest on Sanitized Data
    # ---------------------------------------------------------
    print("[3/4] Running Tier 2 Isolation Forest on sanitized rows...")
    features = ["Temperature_C", "Turbidity_NTU", "DO_raw", "pH", "Ammonia_raw", "Nitrate_raw"]
    clean_mask = df["is_hw_fault"] == 0
    df["is_bio_anomaly"] = 0

    clean_X = df.loc[clean_mask, features].copy()
    if len(clean_X) > 0:
        iso = IsolationForest(contamination=0.02, random_state=42, n_jobs=-1)
        preds = iso.fit_predict(clean_X)
        df.loc[clean_mask, "is_bio_anomaly"] = (preds == -1).astype(int)

    df["status"] = np.where(
        df["is_hw_fault"] == 1, "HARDWARE_FAULT",
        np.where(df["is_bio_anomaly"] == 1, "BIO_STRESS", "NORMAL")
    )

    # ---------------------------------------------------------
    # Persist full telemetry locally (SQLite) + compact hourly CSV for Streamlit Cloud
    # ---------------------------------------------------------
    print(f"[4/4] Saving {DB_FILE} and compact {HOURLY_CSV}...")
    conn = sqlite3.connect(DB_FILE)
    df_save = df.copy()
    df_save["timestamp"] = df_save["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    df_save.to_sql("telemetry", conn, if_exists="replace", index=False)

    # Sanitized columns (replace hardware faults with NaN for clean plotting)
    df_clean = df.copy()
    df_clean.loc[df_clean["fault_temp_ds18b20"], "Temperature_C"] = np.nan
    df_clean.loc[df_clean["fault_ph_bounds"], "pH"] = np.nan
    df_clean.loc[df_clean["fault_ammonia_overflow"], "Ammonia_raw"] = np.nan

    hourly = df.set_index("timestamp").resample("1h").agg({
        "Temperature_C": "mean",
        "Turbidity_NTU": "mean",
        "DO_raw": "mean",
        "pH": "mean",
        "Ammonia_raw": "median",
        "Nitrate_raw": "mean",
        "Fish_Length_cm": "last",
        "Fish_Weight_g": "last",
        "fault_temp_ds18b20": "sum",
        "fault_ph_bounds": "sum",
        "fault_ammonia_overflow": "sum",
        "is_hw_fault": "sum",
        "is_bio_anomaly": "sum",
        "is_outage_gap": "sum",
        "gap_sec": "max",
    })
    hourly["row_count"] = df.set_index("timestamp").resample("1h").size()
    hourly["Temperature_clean"] = df_clean.set_index("timestamp")["Temperature_C"].resample("1h").mean()
    hourly["pH_clean"] = df_clean.set_index("timestamp")["pH"].resample("1h").mean()
    hourly["Ammonia_clean"] = df_clean.set_index("timestamp")["Ammonia_raw"].resample("1h").median()

    hourly = hourly.reset_index()
    hourly = hourly[hourly["row_count"] > 0].copy()
    hourly["timestamp"] = hourly["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S")
    hourly.to_sql("hourly_summary", conn, if_exists="replace", index=False)
    hourly.to_csv(HOURLY_CSV, index=False)
    conn.close()

    print("\n=== AQUAPULSE PIPELINE SUMMARY ===")
    print(f"Total rows ingested:      {len(df):,}")
    print(f"Tier 1 Hardware Faults:   {df['is_hw_fault'].sum():,} ({df['is_hw_fault'].mean()*100:.2f}%)")
    print(f"  - DS18B20 (-127C/oob):  {df['fault_temp_ds18b20'].sum():,}")
    print(f"  - pH Probe (<0 or >14): {df['fault_ph_bounds'].sum():,}")
    print(f"  - MQ-137 Overflow/NaN:  {df['fault_ammonia_overflow'].sum():,}")
    print(f"Tier 2 Bio Stress Flags:  {df['is_bio_anomaly'].sum():,} (on {clean_mask.sum():,} sanitized rows)")
    print(f"Outage gaps > 60s:        {df['is_outage_gap'].sum():,} (max gap: {df['gap_sec'].max()/3600:.2f} hrs)")
    print(f"Hourly summary rows:      {len(hourly):,} -> {HOURLY_CSV}")

if __name__ == "__main__":
    run_pipeline()

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import IsolationForest

CSV_FILE = "IoTPond2.csv"
df = pd.read_csv(CSV_FILE)
df.columns = [c.strip() for c in df.columns]

# Clean column names for plotting/reporting
rename_map = {
    "created_at": "timestamp",
    "Temperature (C)": "Temperature_C",
    "Turbidity (NTU)": "Turbidity_NTU",
    "Dissolved Oxygen(g/ml)": "DO_raw",
    "PH": "pH",
    "Ammonia(g/ml)": "Ammonia_raw",
    "Nitrate(g/ml)": "Nitrate_raw",
    "Fish_Length (cm)": "Fish_Length_cm",
    "Fish_Weight (g)": "Fish_Weight_g",
}
df = df.rename(columns=rename_map)

# Parse timestamps
df["timestamp"] = pd.to_datetime(df["timestamp"].astype(str).str.replace(r"\s+(CET|CEST|UTC)$", "", regex=True).str.strip(), format="%Y-%m-%d %H:%M:%S", errors="coerce")
bad_ts = df["timestamp"].isna().sum()
df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

sensor_cols = ["Temperature_C", "Turbidity_NTU", "DO_raw", "pH", "Ammonia_raw", "Nitrate_raw"]

print(f"=== {CSV_FILE} EDA SUMMARY ===")
print(f"Total rows: {len(df):,} (dropped {bad_ts} unparseable timestamps)")
print(f"Date range: {df['timestamp'].min()} -> {df['timestamp'].max()}")
print("\nMissing values:")
print(df[sensor_cols + ["Population", "Fish_Length_cm", "Fish_Weight_g"]].isna().sum())

print("\nSummary statistics:")
print(df[sensor_cols + ["Population", "Fish_Length_cm", "Fish_Weight_g"]].describe().T[["count", "mean", "std", "min", "50%", "max"]].to_string())

# Sampling interval & telemetry gaps
intervals = df["timestamp"].diff().dt.total_seconds().dropna()
print(f"\nMedian sampling interval: {intervals.median():.1f}s | Mean: {intervals.mean():.1f}s | Max gap: {intervals.max()/3600:.2f} hrs")
print(f"Gaps > 60s: {(intervals > 60).sum():,} | Gaps > 1hr: {(intervals > 3600).sum():,}")

# Duplicate timestamps check
print(f"Duplicate timestamps: {df['timestamp'].duplicated().sum():,}")

# Unique growth measurements
print(f"Unique Fish_Length values: {df['Fish_Length_cm'].nunique()} | Unique Fish_Weight values: {df['Fish_Weight_g'].nunique()}")

sns.set_theme(style="whitegrid", font_scale=0.95)

# --- FIGURE 1: Hourly Mean Time Series of 6 IoT Sensors ---
ts_hourly = df.set_index("timestamp")[sensor_cols].resample("1h").mean()
fig, axes = plt.subplots(3, 2, figsize=(11, 7.5), sharex=True)
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#d62728", "#8c564b"]
for ax, col, color in zip(axes.flat, sensor_cols, colors):
    ax.plot(ts_hourly.index, ts_hourly[col], linewidth=1.0, color=color)
    ax.set_title(col, fontsize=10, fontweight="bold")
    ax.grid(True, alpha=0.3)
fig.suptitle("IoTPond2: Hourly Mean Sensor Telemetry Over Monitoring Period", fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("fig1_sensor_timeseries.png", dpi=200, bbox_inches="tight")
plt.close()

# --- FIGURE 2: Correlation Heatmap ---
corr_cols = sensor_cols + ["Fish_Length_cm", "Fish_Weight_g"]
corr = df[corr_cols].corr()
plt.figure(figsize=(8, 6.2))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, square=True, cbar_kws={"shrink": 0.8})
plt.title("IoTPond2: Pearson Correlation Matrix (Water Quality & Growth)", fontsize=11, fontweight="bold")
plt.tight_layout()
plt.savefig("fig2_correlation_heatmap.png", dpi=200, bbox_inches="tight")
plt.close()

# --- FIGURE 3: Isolation Forest Anomaly Detection (Temperature vs pH) ---
clean = df[sensor_cols].dropna().copy()
iso = IsolationForest(contamination=0.02, random_state=42)
clean["anomaly"] = iso.fit_predict(clean)
n_anom = (clean["anomaly"] == -1).sum()
print(f"\nIsolation Forest flagged {n_anom:,} anomalies ({100*n_anom/len(clean):.2f}%) out of {len(clean):,} complete rows.")

# Sample for fast crisp scatter rendering
plot_sample = clean.sample(n=min(15000, len(clean)), random_state=42)
normal = plot_sample[plot_sample["anomaly"] == 1]
anom = plot_sample[plot_sample["anomaly"] == -1]

plt.figure(figsize=(8, 4.8))
plt.scatter(normal["Temperature_C"], normal["pH"], s=5, alpha=0.25, color="#2b8cbe", label="Normal")
plt.scatter(anom["Temperature_C"], anom["pH"], s=14, alpha=0.85, color="#de2d26", label="Flagged Anomaly (2%)")
plt.xlabel("Temperature (°C)")
plt.ylabel("pH")
plt.title("IoTPond2: Unsupervised Anomaly Detection (Isolation Forest, n=15k sample)", fontsize=11, fontweight="bold")
plt.legend()
plt.tight_layout()
plt.savefig("fig3_anomaly_detection.png", dpi=200, bbox_inches="tight")
plt.close()

print("\nSaved: fig1_sensor_timeseries.png, fig2_correlation_heatmap.png, fig3_anomaly_detection.png")

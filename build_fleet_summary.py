import glob
import pandas as pd
from schema_registry import normalize_dataframe
from fault_engine import run_proactive_diagnostics

rows = []
sensor_rows = []
for path in sorted(glob.glob("IoT*[Pp]ond*.csv")):
    raw = pd.read_csv(path, low_memory=False)
    clean, quar, rep = normalize_dataframe(raw, source_name=path)
    _, stats = run_proactive_diagnostics(clean)
    rows.append({
        "pond": path.replace(".csv", ""),
        "rows": stats["rows"],
        "quarantined_ts": rep["quarantined_rows"],
        "hw_faults": stats["total_hw_faults"],
        "flatline_rows": stats["total_flatline_rows"],
        "slew_spikes": stats["total_slew_spikes"],
        "drift_warnings": stats["total_drift_warnings"],
        "outage_gaps": stats["outage_gaps"],
        "max_gap_hours": stats["max_gap_hours"],
        "hw_fault_pct": round(stats["total_hw_faults"] / max(stats["rows"], 1) * 100, 2),
        "flatline_pct": round(stats["total_flatline_rows"] / max(stats["rows"], 1) * 100, 2),
    })
    for s_name, s_stats in stats["sensors"].items():
        sensor_rows.append({"pond": path.replace(".csv", ""), "sensor": s_name, **s_stats})

pd.DataFrame(rows).sort_values("pond").to_csv("aquapulse_fleet_summary.csv", index=False)
pd.DataFrame(sensor_rows).sort_values(["pond", "sensor"]).to_csv("aquapulse_sensor_scorecard.csv", index=False)
print("Saved aquapulse_fleet_summary.csv and aquapulse_sensor_scorecard.csv!")

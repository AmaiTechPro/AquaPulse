from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd
from schema_registry import load_sensor_profiles, normalize_dataframe, DEFAULT_CONFIG_PATH


def run_proactive_diagnostics(
    df: pd.DataFrame,
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Apply declarative sensor health checks driven by config/sensor_profiles.yaml:
      1. Hardware fault codes & physical out-of-bounds
      2. Flatline / frozen-sensor detection
      3. Slew-rate / impossible spike detection
      4. 24-hour rolling drift warning (catches gradual degradation early)
    """
    profiles = load_sensor_profiles(config_path)
    sensors = profiles.get("sensors", {})
    out = df.sort_values("timestamp").reset_index(drop=True).copy()

    # Elapsed time in minutes between consecutive samples
    dt_sec = out["timestamp"].diff().dt.total_seconds()
    dt_min = dt_sec.clip(lower=1.0) / 60.0
    out["gap_sec"] = dt_sec.fillna(0.0)
    out["is_outage_gap"] = (out["gap_sec"] > 60.0).astype(int)

    summary: Dict[str, Any] = {
        "rows": len(out),
        "outage_gaps": int(out["is_outage_gap"].sum()),
        "max_gap_hours": round(float(out["gap_sec"].max() / 3600.0), 2) if len(out) else 0.0,
        "sensors": {},
    }

    hw_any = np.zeros(len(out), dtype=bool)
    flatline_any = np.zeros(len(out), dtype=bool)
    slew_any = np.zeros(len(out), dtype=bool)
    drift_any = np.zeros(len(out), dtype=bool)

    for s_name, spec in sensors.items():
        if s_name not in out.columns:
            continue
        series = pd.to_numeric(out[s_name], errors="coerce")

        # 1. Hardware fault codes & physical bounds
        fault_codes = spec.get("fault_codes", [])
        is_code = series.isin(fault_codes) if fault_codes else pd.Series(False, index=out.index)
        is_oob = (series < spec["physical_min"]) | (series > spec["physical_max"])
        is_hw = (is_code | is_oob).fillna(False)

        # 2. Flatline / frozen-sensor detection (consecutive identical values)
        win = int(spec.get("flatline_window_rows", 120))
        same_as_prev = series.eq(series.shift(1)) & series.notna()
        run_id = (~same_as_prev).cumsum()
        run_len = same_as_prev.groupby(run_id).cumsum()
        is_flatline = (run_len >= win) & (~is_hw)

        # 3. Slew-rate / impossible spike detection
        max_slew = float(spec.get("max_slew_per_min", 1e9))
        rate_per_min = (series.diff().abs() / dt_min).replace([np.inf, -np.inf], np.nan)
        is_slew = (rate_per_min > max_slew).fillna(False) & (~is_hw)

        # 4. Rolling drift warning on sanitized signal
        clean_s = series.mask(is_hw | is_slew, np.nan)
        roll_med = clean_s.rolling(window=720, min_periods=120).median()
        global_med = clean_s.median()
        global_iqr = clean_s.quantile(0.75) - clean_s.quantile(0.25)
        if pd.notna(global_iqr) and global_iqr > 0:
            is_drift = ((roll_med - global_med).abs() > (2.5 * global_iqr)).fillna(False)
        else:
            is_drift = pd.Series(False, index=out.index)

        out[f"{s_name}_clean"] = clean_s
        out[f"hw_{s_name}"] = is_hw.astype(int)
        out[f"flatline_{s_name}"] = is_flatline.astype(int)
        out[f"slew_{s_name}"] = is_slew.astype(int)
        out[f"drift_{s_name}"] = is_drift.astype(int)

        hw_any |= is_hw.to_numpy()
        flatline_any |= is_flatline.to_numpy()
        slew_any |= is_slew.to_numpy()
        drift_any |= is_drift.to_numpy()

        # Sensor reliability score (0-100%)
        fault_rate = (is_hw | is_slew).mean() * 100.0
        summary["sensors"][s_name] = {
            "hw_faults": int(is_hw.sum()),
            "flatline_rows": int(is_flatline.sum()),
            "slew_spikes": int(is_slew.sum()),
            "drift_warnings": int(is_drift.sum()),
            "reliability_pct": round(100.0 - fault_rate, 2),
        }

    out["is_hw_fault"] = hw_any.astype(int)
    out["is_flatline"] = flatline_any.astype(int)
    out["is_slew_spike"] = slew_any.astype(int)
    out["is_drift_warn"] = drift_any.astype(int)

    summary["total_hw_faults"] = int(hw_any.sum())
    summary["total_flatline_rows"] = int(flatline_any.sum())
    summary["total_slew_spikes"] = int(slew_any.sum())
    summary["total_drift_warnings"] = int(drift_any.sum())

    return out, summary


if __name__ == "__main__":
    import glob

    print("=== AQUAPULSE v2 PROACTIVE DIAGNOSTICS (ALL 11 PONDS) ===")
    csv_files = sorted(glob.glob("IoT*[Pp]ond*.csv"))
    for path in csv_files:
        raw = pd.read_csv(path, low_memory=False)
        clean, _, _ = normalize_dataframe(raw, source_name=path)
        _, stats = run_proactive_diagnostics(clean)
        print(
            f"• {path:14s} | rows={stats['rows']:7,} | hw={stats['total_hw_faults']:6,} "
            f"| flatline={stats['total_flatline_rows']:6,} | slew={stats['total_slew_spikes']:5,} "
            f"| drift={stats['total_drift_warnings']:6,} | gaps={stats['outage_gaps']:6,} "
            f"| max_gap={stats['max_gap_hours']:6.1f}h"
        )

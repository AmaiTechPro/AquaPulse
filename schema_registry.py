from pathlib import Path
from typing import Dict, List, Tuple, Any
import re
import yaml
import pandas as pd
import numpy as np

DEFAULT_CONFIG_PATH = Path(__file__).parent / "config" / "sensor_profiles.yaml"


def load_sensor_profiles(config_path: Path = DEFAULT_CONFIG_PATH) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _build_alias_map(profiles: Dict[str, Any]) -> Dict[str, str]:
    alias_map: Dict[str, str] = {}
    for canonical, spec in profiles.get("sensors", {}).items():
        alias_map[canonical.lower()] = canonical
        for a in spec.get("aliases", []):
            alias_map[a.strip().lower()] = canonical
    for canonical, spec in profiles.get("metadata_fields", {}).items():
        alias_map[canonical.lower()] = canonical
        for a in spec.get("aliases", []):
            alias_map[a.strip().lower()] = canonical
    return alias_map


def _detect_unit_notes(raw_columns: List[str]) -> List[str]:
    notes = []
    for col in raw_columns:
        low = col.lower()
        if "(g/ml)" in low:
            notes.append(f"Column '{col}' declares g/ml (verify datasheet vs mg/L)")
        elif "(mg/l)" in low:
            notes.append(f"Column '{col}' declares mg/L")
    return notes


def normalize_dataframe(
    df: pd.DataFrame,
    source_name: str = "unknown",
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Normalize any aquaponics pond CSV into AquaPulse's canonical schema,
    quarantine unparseable timestamps/rows, and return an audit report.
    """
    profiles = load_sensor_profiles(config_path)
    alias_map = _build_alias_map(profiles)
    tz_pattern = r"\s+(" + "|".join(profiles.get("strip_tz_suffixes", ["CET", "UTC"])) + r")$"

    raw_cols = list(df.columns)
    unit_notes = _detect_unit_notes(raw_cols)

    # Drop junk Excel/CSV trailing columns
    drop_cols = [c for c in raw_cols if str(c).strip().lower().startswith("unnamed")]
    work = df.drop(columns=drop_cols, errors="ignore").copy()

    # Map known aliases -> canonical names
    rename_map: Dict[str, str] = {}
    unmapped_cols: List[str] = []
    for c in work.columns:
        key = str(c).strip().lower()
        if key in alias_map:
            target = alias_map[key]
            # Avoid duplicate canonical columns if both created_at and Date exist
            if target not in rename_map.values():
                rename_map[c] = target
            else:
                work = work.drop(columns=[c])
        else:
            unmapped_cols.append(c)

    work = work.rename(columns=rename_map)

    # Parse timestamps safely
    if "timestamp" not in work.columns:
        raise ValueError(f"[{source_name}] Missing timestamp column after normalization. Raw cols: {raw_cols}")

    ts_clean = work["timestamp"].astype(str).str.replace(tz_pattern, "", regex=True).str.strip()
    work["timestamp"] = pd.to_datetime(ts_clean, format="mixed", dayfirst=True, utc=True, errors="coerce").dt.tz_convert(None)

    bad_ts_mask = work["timestamp"].isna()
    quarantine = work.loc[bad_ts_mask].copy()
    if len(quarantine) > 0:
        quarantine["quarantine_reason"] = "unparseable_timestamp"

    clean = work.loc[~bad_ts_mask].sort_values("timestamp").reset_index(drop=True)

    # Ensure numeric types for canonical sensors
    sensors_present = []
    for sensor_name in profiles.get("sensors", {}).keys():
        if sensor_name in clean.columns:
            clean[sensor_name] = pd.to_numeric(clean[sensor_name], errors="coerce")
            sensors_present.append(sensor_name)

    report = {
        "source": source_name,
        "raw_rows": len(df),
        "clean_rows": len(clean),
        "quarantined_rows": len(quarantine),
        "dropped_unnamed_cols": drop_cols,
        "unmapped_cols": unmapped_cols,
        "sensors_present": sensors_present,
        "unit_notes": unit_notes,
    }
    return clean, quarantine, report


def validate_payload(
    payload: Dict[str, Any],
    config_path: Path = DEFAULT_CONFIG_PATH,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Validate a single live ESP32/MQTT JSON payload against sensor_profiles.yaml.
    Returns (normalized_record, list_of_issue_codes).
    """
    profiles = load_sensor_profiles(config_path)
    alias_map = _build_alias_map(profiles)
    sensors = profiles.get("sensors", {})

    record: Dict[str, Any] = {}
    issues: List[str] = []

    for k, v in payload.items():
        key = str(k).strip().lower()
        target = alias_map.get(key, k)
        record[target] = v

    for sensor_name, spec in sensors.items():
        if sensor_name not in record:
            continue
        val = record[sensor_name]
        if val is None or (isinstance(val, float) and np.isnan(val)):
            issues.append(f"{sensor_name}:null_reading")
            continue
        try:
            fval = float(val)
        except (TypeError, ValueError):
            issues.append(f"{sensor_name}:non_numeric")
            continue
        record[sensor_name] = fval

        if fval in spec.get("fault_codes", []):
            issues.append(f"{sensor_name}:hardware_fault_code({fval})")
        elif fval < spec["physical_min"] or fval > spec["physical_max"]:
            issues.append(f"{sensor_name}:out_of_bounds({fval})")

    return record, issues


if __name__ == "__main__":
    import glob

    print("=== AQUAPULSE SCHEMA REGISTRY AUDIT (ALL POND CSVs) ===")
    csv_files = sorted(glob.glob("IoT*[Pp]ond*.csv"))
    for path in csv_files:
        raw = pd.read_csv(path, low_memory=False)
        clean, quar, rep = normalize_dataframe(raw, source_name=path)
        print(
            f"• {path:15s} | rows={rep['clean_rows']:7,} | quar={rep['quarantined_rows']:4} "
            f"| dropped={len(rep['dropped_unnamed_cols'])} | sensors={len(rep['sensors_present'])}/6"
        )
        if rep["unmapped_cols"]:
            print(f"    ! Unmapped: {rep['unmapped_cols']}")

    print("\n=== LIVE ESP32 JSON PAYLOAD TEST ===")
    sample_esp32 = {
        "created_at": "2026-12-23 17:30:00 EAT",
        "Temperature (C)": -127.0,
        "PH": -1.4,
        "DISOLVED OXYGEN": 6.8,
        "Ammonia": 0.42,
        "Turbidity (NTU)": 48.0,
        "Nitrate": 310.0,
    }
    norm, errs = validate_payload(sample_esp32)
    print("Normalized:", norm)
    print("Detected Issues:", errs)



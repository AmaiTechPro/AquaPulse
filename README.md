# AquaPulse

**Edge-to-cloud IoT aquaponics telemetry audit & two-tier anomaly detection console.**

Built to separate **real hardware/sensor failures** (DS18B20 `-127°C` disconnects, collapsed pH probes, MQ-137 overflow spikes) from **true multivariate biological stress events** across 172,249 real-world sensor records (`IoTPond2.csv`).

* **Author:** Brian David Amai (BSc Telecommunication & Information Engineering, DeKUT)
* **Context:** DSAIL Undergraduate Research Assistant Assessment
* **Dataset:** [Sensor Based Aquaponics Fish Pond Datasets](https://www.kaggle.com/datasets/ogbuokiriblessing/sensor-based-aquaponics-fish-pond-datasets) (HiPIC Research Group / Lacuna Fund, CC BY 4.0)
* **Live Console:** [https://aquapulse-ops.streamlit.app/](https://aquapulse-ops.streamlit.app/)

---

## Key Findings (`IoTPond2.csv` — 172,249 rows)

| Metric | Value | Notes |
| :--- | :--- | :--- |
| **Total rows ingested** | `172,249` | `2021-06-19` to `2021-10-31` (after stripping `CET` suffix) |
| **Tier 1 Hardware Faults** | `64,474` (`37.43%`) | `60,119` pH `<0/>14`, `5,627` MQ-137 `>1e6`/NaN, `1` DS18B20 `-127°C` |
| **Tier 2 Bio Stress Flags** | `2,156` | Isolation Forest (2% contamination) run **only** on `107,775` sanitized rows |
| **Network Outage Gaps** | `19,296` (`> 60s`) | Longest continuous blackout: `230.11 hrs` (~9.6 days) |

---

## Repository Contents

* **`aquapulse_pipeline.py`** — End-to-end ingestion, Tier 1 deterministic hardware-fault filter, Tier 2 Isolation Forest anomaly engine, SQLite persistence (`aquapulse.db`), and compact hourly export (`aquapulse_hourly.csv`).
* **`app.py`** — Interactive Streamlit operator console with Raw vs. Sanitized telemetry toggle, Tier 1 vs. Tier 2 breakdown, network outage audit, and CSV export.
* **`aquapulse_hourly.csv`** — Pre-aggregated hourly summary artifact (`2,179` rows) powering the hosted dashboard without committing raw multi-MB CSVs.
* **`inspect_ponds.py`** — Automated schema, row-count, and unit-label audit across all 11 pond CSVs.
* **`eda_aquaponics.py`** — Initial timestamp parsing (`CET` suffix fix), summary diagnostics, gap analysis, and Isolation Forest exploration.
* **`requirements.txt`** — Python dependencies.

---

## Quick Start

### 1. Run the Dashboard Immediately (uses included hourly artifact)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py


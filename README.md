# AquaPulse v2 — Production-Grade Multi-Pond IoT Telemetry & Anomaly Platform

[![Live Console](https://img.shields.io/badge/Streamlit-Live%20Console-FF4B4B?logo=streamlit&logoColor=white)](https://aquapulse-ops.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MQTT](https://img.shields.io/badge/Ingest-MQTT%20%2F%20ESP32-660066)](mqtt_ingest.py)
[![License: CC BY 4.0](https://img.shields.io/badge/Dataset-CC%20BY%204.0-lightgrey)](https://creativecommons.org/licenses/by/4.0/)

AquaPulse v2 is a pond-agnostic, edge-to-cloud IoT telemetry audit and anomaly detection platform built for real-world aquaponics sensor networks. Instead of patching isolated bugs after the fact, it enforces a **declarative data contract** (`config/sensor_profiles.yaml`) across **all 11 HiPIC aquaponics ponds (`1,114,969` rows)** and live **ESP32/MQTT** streams—separating hardware/firmware failures from biological stress events and catching future probe degradation early.

- **Author:** Brian David Amai (BSc Telecommunication & Information Engineering, Dedan Kimathi University of Technology)
- **Live Fleet Console:** [https://aquapulse-ops.streamlit.app/](https://aquapulse-ops.streamlit.app/)
- **Dataset:** Sensor Based Aquaponics Fish Pond Datasets (HiPIC Research Group / Lacuna Fund, CC BY 4.0)

---

## Fleet-Wide Findings (11 Ponds — `1,114,969` Normalized Rows)

Running `schema_registry.py` and `fault_engine.py` across the full multi-pond dataset surfaced systemic hardware, firmware, and network reliability issues:

| Metric | Fleet Value | Notes |
| :--- | ---: | :--- |
| **Normalized rows ingested** | `1,114,969` | `6/6` canonical sensors mapped across all 11 CSVs (`1` genuinely corrupted timestamp quarantined) |
| **Hardware fault / OOB rows** | `335,238` | `~30.1%` of fleet (DS18B20 `-127°C`, pH `<0 / >14`, MQ-137 `>1e6`) |
| **Worst hardware fault rate** | `IoTPond7.csv` | `144,705` / `279,612` rows (`51.8%` fault rate) |
| **Worst flatlined / frozen probe** | `IoTPond12.csv` | `3,405` / `3,590` rows (`94.8%` stuck/repeated readings) |
| **Worst slew-rate spikes** | `IoTPond8.csv` | `59,988` / `70,744` rows (`84.8%` impossible jump rate) |
| **Connectivity blackout gaps** | `600–940 hrs` | Logged explicitly across main ponds (`3,625h` max gap in `IoTPond10.csv`) |

*(All compact fleet metrics are pre-aggregated in `aquapulse_fleet_summary.csv` and `aquapulse_sensor_scorecard.csv` so the live console loads instantaneously without committing raw multi-megabyte CSVs.)*

---

## Architecture (`v2`)

- **Ingestion:** 11 Pond CSVs and live ESP32/MQTT streams converge into `schema_registry.py` (driven by `config/sensor_profiles.yaml`).
- **Diagnostics:** `fault_engine.py` applies hardware bounds, flatline detection, slew-rate spike checks, and 24-hour rolling median drift warnings.
- **Storage & Replay:** `mqtt_ingest.py` persists live and quarantined payloads to `aquapulse_live.db`; batch summaries are saved to `aquapulse_fleet_summary.csv` and `aquapulse_sensor_scorecard.csv`.
- **Console:** `app.py` serves the 5-tab Streamlit operations console.

### Core Modules
- **`config/sensor_profiles.yaml`** — Declarative data contract defining canonical sensor names, header aliases (including typos like `DISOLVED OXYGEN` and `Lenght`), physical bounds, disconnect codes (`-127.0`), flatline windows, and slew-rate limits.
- **`schema_registry.py`** — Multi-pond schema normalizer (mixed date formats + UTC alignment, stray `Unnamed:` removal, dead-letter quarantine) and single-packet validator (`validate_payload`) for live ESP32 JSON payloads.
- **`fault_engine.py`** — Proactive diagnostic engine detecting hardware fault codes/OOB, frozen probes (flatlines), impossible jumps (slew-rate spikes), and 24-hour rolling median drift warnings.
- **`mqtt_ingest.py`** — Live `paho-mqtt` ingestion worker subscribed to `aquapulse/+/telemetry`, persisting healthy and quarantined packets into SQLite (`aquapulse_live.db`).
- **`build_fleet_summary.py`** — Reproducible batch script that generates `aquapulse_fleet_summary.csv` and `aquapulse_sensor_scorecard.csv`.
- **`app.py`** — 5-tab Streamlit operations console (`Fleet Overview`, `Sensor Reliability Scorecards`, `Tier 1 vs. Tier 2 Deep-Dive`, `Network & Outage Audit`, `Live MQTT & Quarantine`).

---

## Quick Start

1. Install dependencies: `pip install -r requirements.txt`
2. Validate schemas across local pond CSVs + simulated ESP32 payload: `python schema_registry.py`
3. Run proactive fault & drift diagnostics: `python fault_engine.py`
4. Regenerate fleet summary & sensor scorecards: `python build_fleet_summary.py`
5. Launch the Streamlit console: `streamlit run app.py`
6. *(Optional)* Start live MQTT ingestion worker: `python mqtt_ingest.py`

---

## Data & Privacy Note
Raw Kaggle CSVs (`IoTPond*.csv`) and local SQLite databases (`*.db`) are excluded via `.gitignore`. Only code, declarative YAML configuration, and compact aggregated CSV artifacts are tracked in this repository.

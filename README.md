# AquaPulse

IoT aquaponics telemetry audit & anomaly detection pipeline analyzing 172,249+ sensor rows—exposing DS18B20/pH/MQ-137 hardware faults, cross-pond schema drift, and proposing an edge-to-cloud monitoring system.

Built for the **DSAIL Undergraduate Research Assistant Recruitment** assessment (Dedan Kimathi University of Technology).

**Author:** Brian David Amai (BSc Telecommunication & Information Engineering, Reg. No. `E020-01-0994/2024`)  
**Dataset:** [Sensor Based Aquaponics Fish Pond Datasets (CC BY 4.0)](https://www.kaggle.com/datasets/ogbuokiriblessing/sensor-based-aquaponics-fish-pond-datasets)

## Repository Contents
- `inspect_ponds.py` — Automated schema, row count, and unit-label audit across all 11 pond CSVs.
- `eda_aquaponics.py` — Timestamp parsing (CET suffix fix), summary diagnostics, gap analysis, and Isolation Forest anomaly detection on `IoTPond2.csv` (172,249 rows).
- `build_report_pdf.py` — Regenerates polished figures (`fig1_clean.png`, `fig2_clean.png`, `fig3_clean.png`) and compiles the 3-page PDF report (`Brian_David_Amai_DSAIL_Report.pdf`).
- `Brian_David_Amai_DSAIL_Report.pdf` — Final 3-page technical submission.
- `requirements.txt` — Python dependencies.

## Quick Start
1. Create and activate a virtual environment: `python -m venv .venv` then `.\.venv\Scripts\Activate.ps1`
2. Install dependencies: `pip install -r requirements.txt`
3. Place the extracted Kaggle CSVs in this directory and run:
   - `python inspect_ponds.py`
   - `python eda_aquaponics.py`
   - `python build_report_pdf.py`

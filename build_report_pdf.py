import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from sklearn.ensemble import IsolationForest

from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak, HRFlowable
)

# ==========================================================
# 1. RE-LOAD DATA & GENERATE POLISHED, OVERLAP-FREE FIGURES
# ==========================================================
CSV_FILE = "IoTPond2.csv"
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
sensor_cols = ["Temperature_C", "Turbidity_NTU", "DO_raw", "pH", "Ammonia_raw", "Nitrate_raw"]

sns.set_theme(style="whitegrid", font_scale=0.88)

# --- Clean Figure 1: Hourly Mean Telemetry (fixed non-overlapping dates) ---
ts_hourly = df.set_index("timestamp")[sensor_cols].resample("1h").mean()
fig, axes = plt.subplots(3, 2, figsize=(10.5, 5.8), sharex=True)
palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#7e57c2", "#d62728", "#8c564b"]
labels = [
    "Temperature (°C)", "Turbidity (NTU)",
    "Dissolved Oxygen (raw)", "pH (note mid-Sept probe drop)",
    "Ammonia (raw — 1e10 spikes)", "Nitrate (raw)"
]
for ax, col, color, lbl in zip(axes.flat, sensor_cols, palette, labels):
    ax.plot(ts_hourly.index, ts_hourly[col], linewidth=0.95, color=color)
    ax.set_title(lbl, fontsize=9, fontweight="bold", pad=3)
    ax.grid(True, alpha=0.25)
    ax.tick_params(axis="both", labelsize=7.5)
for ax in axes[-1, :]:
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=7.5)
fig.suptitle("IoTPond2: Hourly Mean IoT Sensor Telemetry (June – October 2021)", fontsize=10.5, fontweight="bold", y=0.99)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("fig1_clean.png", dpi=220, bbox_inches="tight")
plt.close()

# --- Clean Figure 2: Correlation Heatmap ---
corr_cols = sensor_cols + ["Fish_Length_cm", "Fish_Weight_g"]
corr = df[corr_cols].corr()
plt.figure(figsize=(6.4, 4.4))
sns.heatmap(
    corr, annot=True, fmt=".2f", cmap="coolwarm", center=0,
    square=True, annot_kws={"size": 7.5}, cbar_kws={"shrink": 0.78}
)
plt.xticks(rotation=30, ha="right", fontsize=7.5)
plt.yticks(fontsize=7.5)
plt.title("Pearson Correlation Matrix (Raw Telemetry vs. Growth)", fontsize=9.5, fontweight="bold", pad=6)
plt.tight_layout()
plt.savefig("fig2_clean.png", dpi=220, bbox_inches="tight")
plt.close()

# --- Clean Figure 3: Isolation Forest Anomaly Detection ---
clean = df[sensor_cols].dropna().copy()
iso = IsolationForest(contamination=0.02, random_state=42)
clean["anomaly"] = iso.fit_predict(clean)
plot_sample = clean.sample(n=min(15000, len(clean)), random_state=42)
normal = plot_sample[plot_sample["anomaly"] == 1]
anom = plot_sample[plot_sample["anomaly"] == -1]

plt.figure(figsize=(6.4, 3.3))
plt.scatter(normal["Temperature_C"], normal["pH"], s=4, alpha=0.22, color="#2b8cbe", label="Normal")
plt.scatter(anom["Temperature_C"], anom["pH"], s=12, alpha=0.85, color="#de2d26", label="Flagged Anomaly (2%)")
plt.axhline(0, color="#666666", linestyle="--", linewidth=0.7, alpha=0.7)
plt.xlabel("Temperature (°C)", fontsize=8.5)
plt.ylabel("pH", fontsize=8.5)
plt.xticks(fontsize=7.5)
plt.yticks(fontsize=7.5)
plt.title("Isolation Forest Anomaly Detection (n=15,000 Sample; 6D Feature Space)", fontsize=9.5, fontweight="bold", pad=6)
plt.legend(fontsize=7.5, loc="center left")
plt.tight_layout()
plt.savefig("fig3_clean.png", dpi=220, bbox_inches="tight")
plt.close()

# ==========================================================
# 2. BUILD STRICTLY 3-PAGE PDF REPORT
# ==========================================================
PDF_FILE = "Brian_David_Amai_DSAIL_Report.pdf"
doc = SimpleDocTemplate(
    PDF_FILE,
    pagesize=A4,
    leftMargin=1.45 * cm,
    rightMargin=1.45 * cm,
    topMargin=0.95 * cm,
    bottomMargin=0.95 * cm,
)

PRIMARY = colors.HexColor("#0F3D5E")
ACCENT = colors.HexColor("#1E6F9F")
LIGHT_BG = colors.HexColor("#F2F6FA")
BORDER = colors.HexColor("#CBD5E1")
TEXT = colors.HexColor("#1E293B")
MUTED = colors.HexColor("#475569")

styles = getSampleStyleSheet()
title_s = ParagraphStyle("TitleS", fontName="Helvetica-Bold", fontSize=14.5, leading=17, textColor=PRIMARY, spaceAfter=2)
subtitle_s = ParagraphStyle("SubS", fontName="Helvetica", fontSize=8.5, leading=11, textColor=MUTED, spaceAfter=4)
h1_s = ParagraphStyle("H1S", fontName="Helvetica-Bold", fontSize=10.5, leading=13, textColor=PRIMARY, spaceBefore=7, spaceAfter=3)
h2_s = ParagraphStyle("H2S", fontName="Helvetica-Bold", fontSize=8.8, leading=11, textColor=ACCENT, spaceBefore=5, spaceAfter=2)
body_s = ParagraphStyle("BodyS", fontName="Helvetica", fontSize=8.2, leading=11.2, textColor=TEXT, alignment=TA_JUSTIFY, spaceAfter=2.2)
bullet_s = ParagraphStyle("BulletS", fontName="Helvetica", fontSize=8.0, leading=10.8, textColor=TEXT, leftIndent=11, firstLineIndent=-6, spaceAfter=2)
cap_s = ParagraphStyle("CapS", fontName="Helvetica-Oblique", fontSize=7.4, leading=9.5, textColor=MUTED, alignment=TA_CENTER, spaceBefore=2, spaceAfter=5)
th_s = ParagraphStyle("THS", fontName="Helvetica-Bold", fontSize=7.6, leading=9.5, textColor=colors.white, alignment=TA_LEFT)
td_s = ParagraphStyle("TDS", fontName="Helvetica", fontSize=7.5, leading=9.4, textColor=TEXT, alignment=TA_LEFT)
td_r = ParagraphStyle("TDR", fontName="Helvetica", fontSize=7.5, leading=9.4, textColor=TEXT, alignment=TA_LEFT)
small_s = ParagraphStyle("SmallS", fontName="Helvetica", fontSize=7.4, leading=9.6, textColor=MUTED)

story = []

# -------------------- PAGE 1 --------------------
story.append(Paragraph("Exploratory Analysis & Edge-to-Cloud Anomaly Detection Proposal:<br/>IoT-Based Aquaponics Fish Pond Monitoring Dataset", title_s))
story.append(Paragraph(
    "<b>Applicant:</b> Brian David Amai &nbsp;|&nbsp; <b>Reg. No.:</b> E020-01-0994/2024 &nbsp;|&nbsp; "
    "<b>Program:</b> BSc Telecommunication &amp; Information Engineering (Year 3, DeKUT)<br/>"
    "<b>Assessment:</b> DSAIL Undergraduate Research Assistant Recruitment (Prof. Ciira Maina) &nbsp;|&nbsp; "
    "<b>Email:</b> david.brian24@students.dkut.ac.ke &nbsp;|&nbsp; <b>GitHub:</b> github.com/AmaiTechPro",
    subtitle_s
))
story.append(HRFlowable(width="100%", thickness=1.5, color=PRIMARY, spaceAfter=6))

story.append(Paragraph("1. Dataset Overview &amp; Repository Audit", h1_s))
story.append(Paragraph(
    "The <b>Sensor-Based Aquaponics Fish Pond Datasets</b> (curated by the HiPIC Research Group, University of Nigeria, Nsukka, "
    "funded by the Lacuna Fund under a CC BY 4.0 license) provide real-time multi-sensor water quality telemetry collected from "
    "microcontroller-instrumented catfish ponds and logged to ThingSpeak. Across the downloaded archive, <b>11 pond CSV files</b> "
    "(<i>IoTpond1</i>–<i>IoTPond12</i>, excluding missing <i>IoTPond5</i>) span <b>620 rows</b> (<i>IoTPond10.csv</i>) to "
    "<b>279,612 rows</b> (<i>IoTPond7.csv</i>). This report selects <b>IoTPond2.csv</b> as the primary analysis dataset because it "
    "offers high volume (<b>172,249 records</b>, 13.7 MB), clean tabular headers without stray unnamed columns, and complete biological "
    "metadata (<i>Population</i>, <i>Fish_Length</i>, and <i>Fish_Weight</i>).",
    body_s
))

meta_data = [
    [Paragraph("Attribute", th_s), Paragraph("IoTPond2.csv Details", th_s)],
    [Paragraph("Records &amp; Span", td_s), Paragraph("172,249 timestamped rows (2021-06-19 00:00:05 to 2021-10-31 04:33:00 CET; 0 unparseable after stripping TZ suffix)", td_s)],
    [Paragraph("Sensors Logged (6)", td_s), Paragraph("Temperature (°C, DS18B20), Turbidity (NTU), Dissolved Oxygen (raw), pH (analog probe), Ammonia (MQ-137), Nitrate (MQ-135)", td_s)],
    [Paragraph("Biological Columns (3)", td_s), Paragraph("Population (constant = 50), Fish_Length (cm; 111 unique values), Fish_Weight (g; 111 unique values)", td_s)],
    [Paragraph("Sampling &amp; Reliability", td_s), Paragraph("Median interval: <b>20.0 s</b> (mean: 67.3 s); 19,296 gaps &gt; 60 s; 87 gaps &gt; 1 hr; max outage: <b>230.11 hrs</b> (~9.6 days)", td_s)],
    [Paragraph("Missing / Duplicate Data", td_s), Paragraph("0 duplicate timestamps; 90 NaN values in <i>Ammonia_raw</i>; 0 NaNs in all other sensor and growth columns", td_s)],
]
t_meta = Table(meta_data, colWidths=[3.7 * cm, 14.3 * cm])
t_meta.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("TOPPADDING", (0, 0), (-1, -1), 2.1),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
]))
story.append(t_meta)
story.append(Spacer(1, 4))

story.append(Paragraph("2. Motivation &amp; Why I Chose This Dataset Over Similar Alternatives", h1_s))
story.append(Paragraph(
    "I selected the aquaponics IoT dataset over other Lacuna Fund candidates based on <b>technical defensibility</b>, "
    "<b>alignment with my hands-on IoT engineering background</b>, and <b>relevance to Sub-Saharan African food security</b>:",
    body_s
))
story.append(Paragraph("• <b>Compared to the Pakistan Off-Grid Electricity Dataset (CISNR, ~580 MB, 45M+ rows):</b> Both capture continuous IoT telemetry, but the power dataset requires domain-heavy three-phase electrical modeling (phase imbalance, power factor, micro-hydro load curves) and power-coupled blackout handling. The aquaponics dataset lets me directly apply my practical experience building ESP32-based MQTT/SQLite/Streamlit telemetry pipelines while focusing deeply on sensor hardware faults, drift, and lightweight edge analytics.", bullet_s))
story.append(Paragraph("• <b>Compared to Miti360 (Forest Monitoring, DeKUT) and Drone/Satellite Datasets:</b> Miti360 fuses GeoTIFF orthophotos, terrestrial imagery, and weather APIs suited to heavy computer-vision pipelines. Rather than chasing large imagery downloads, I chose a compact, multi-sensor tabular time series where I can run full local audits, uncover subtle signal defects, and build a genuinely reproducible anomaly-detection prototype.", bullet_s))
story.append(Paragraph("• <b>Compared to the Southern Nigeria Abattoir Air Quality Dataset:</b> Mixing particulate matter (PM) sensors with drone images splits focus across modalities. The aquaponics dataset pairs six continuous environmental signals with longitudinal biological growth targets, creating a rich testbed for data fusion and sampling-rate alignment.", bullet_s))

story.append(Paragraph("3. Cross-Pond Schema &amp; Metadata Audit (All 11 Files)", h1_s))
story.append(Paragraph(
    "Before modeling, an automated Python audit (<i>inspect_ponds.py</i>) revealed critical real-world ingestion inconsistencies "
    "across the 11 CSVs that would break any naive multi-pond ETL pipeline:",
    body_s
))
audit_data = [
    [Paragraph("Issue Type", th_s), Paragraph("Affected Files", th_s), Paragraph("Observation &amp; Engineering Implication", th_s)],
    [Paragraph("Contradictory Units", td_s), Paragraph("IoTPond8 vs. Others", td_s), Paragraph("<i>IoTPond8</i> labels DO, Ammonia, and Nitrate as <b>mg/L</b>, while other ponds label them <b>g/ml</b> (a 10<super>6</super>x unit discrepancy likely caused by manual logging typos).", td_s)],
    [Paragraph("Typos &amp; Case Drift", td_s), Paragraph("IoTPond10–12", td_s), Paragraph("Column names include <i>DISOLVED OXYGEN</i>, <i>Lenght</i> (<i>IoTPond11</i>), and mixed casing (<i>pH</i> vs <i>PH</i>, <i>Date</i> vs <i>created_at</i>). Schema normalization is mandatory.", td_s)],
    [Paragraph("Stray / Junk Columns", td_s), Paragraph("IoTPond7, IoTPond8", td_s), Paragraph("Trailing <i>Unnamed: 11–13</i> columns (<i>IoTPond7</i>) and <i>Unnamed: 0, 11</i> (<i>IoTPond8</i>) indicate unescaped commas or Excel export artifacts.", td_s)],
    [Paragraph("Timestamp Suffix", td_s), Paragraph("IoTPond2 (all rows)", td_s), Paragraph("Literal <i>CET</i> timezone strings cause <i>pandas 3.x</i> default parsing to coerce 100% of timestamps to <i>NaT</i> unless stripped before parsing.", td_s)],
]
t_audit = Table(audit_data, colWidths=[3.2 * cm, 3.3 * cm, 11.5 * cm])
t_audit.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("TOPPADDING", (0, 0), (-1, -1), 1.8),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 1.8),
]))
story.append(t_audit)

story.append(Spacer(1, 5))
story.append(Paragraph("Summary Statistics — Raw Telemetry in IoTPond2.csv (n = 172,249)", h2_s))
stats_data = [
    [Paragraph("Feature", th_s), Paragraph("Count", th_s), Paragraph("Mean", th_s), Paragraph("Std Dev", th_s), Paragraph("Min", th_s), Paragraph("Median", th_s), Paragraph("Max", th_s)],
    [Paragraph("Temperature_C", td_s), Paragraph("172,249", td_r), Paragraph("24.98", td_r), Paragraph("0.90", td_r), Paragraph("<b>-127.00</b>", td_r), Paragraph("24.94", td_r), Paragraph("27.81", td_r)],
    [Paragraph("Turbidity_NTU", td_s), Paragraph("172,249", td_r), Paragraph("90.97", td_r), Paragraph("21.10", td_r), Paragraph("1.00", td_r), Paragraph("100.00", td_r), Paragraph("100.00", td_r)],
    [Paragraph("DO_raw", td_s), Paragraph("172,249", td_r), Paragraph("9.71", td_r), Paragraph("10.97", td_r), Paragraph("0.007", td_r), Paragraph("3.28", td_r), Paragraph("41.05", td_r)],
    [Paragraph("pH", td_s), Paragraph("172,249", td_r), Paragraph("3.97", td_r), Paragraph("3.96", td_r), Paragraph("<b>-3.14</b>", td_r), Paragraph("7.10", td_r), Paragraph("8.55", td_r)],
    [Paragraph("Ammonia_raw", td_s), Paragraph("172,159", td_r), Paragraph("3.11e8", td_r), Paragraph("1.26e10", td_r), Paragraph("0.007", td_r), Paragraph("8.47", td_r), Paragraph("<b>9.97e11</b>", td_r)],
    [Paragraph("Nitrate_raw", td_s), Paragraph("172,249", td_r), Paragraph("719.89", td_r), Paragraph("415.98", td_r), Paragraph("45.00", td_r), Paragraph("890.00", td_r), Paragraph("2,224.00", td_r)],
    [Paragraph("Fish_Length_cm", td_s), Paragraph("172,249", td_r), Paragraph("23.43", td_r), Paragraph("9.61", td_r), Paragraph("6.96", td_r), Paragraph("20.97", td_r), Paragraph("35.39", td_r)],
    [Paragraph("Fish_Weight_g", td_s), Paragraph("172,249", td_r), Paragraph("166.47", td_r), Paragraph("145.75", td_r), Paragraph("3.36", td_r), Paragraph("65.48", td_r), Paragraph("394.66", td_r)],
]
t_stats = Table(stats_data, colWidths=[3.2 * cm, 2.1 * cm, 2.1 * cm, 2.3 * cm, 2.3 * cm, 2.1 * cm, 3.9 * cm])
t_stats.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
    ("TOPPADDING", (0, 0), (-1, -1), 1.5),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
]))
story.append(t_stats)

# -------------------- PAGE 2 --------------------
story.append(PageBreak())
story.append(Paragraph("4. Exploratory Data Analysis (EDA) &amp; Signal Quality Diagnostics", h1_s))
story.append(Paragraph(
    "Resampling <i>IoTPond2.csv</i> to hourly means exposes both genuine biological trends and severe hardware/telemetry faults "
    "that must be sanitized before training any predictive model:",
    body_s
))

story.append(Image("fig1_clean.png", width=17.8 * cm, height=9.7 * cm))
story.append(Paragraph("Figure 1: Hourly mean sensor telemetry for IoTPond2 (June–October 2021). Note the mid-September pH probe step-drop, sustained Turbidity ceiling at 100 NTU, Nitrate accumulation, and 10<super>10</super>-scale MQ-137 Ammonia overflow spikes.", cap_s))

story.append(Paragraph("• <b>DS18B20 OneWire Disconnect Error (-127.0 °C):</b> The minimum temperature of -127.0 °C is not a cold snap—it is the exact <i>DEVICE_DISCONNECTED_C</i> fault code emitted by Dallas DS18B20 sensors during power resets or loose wiring. Filtering invalid codes restores a stable pond temperature around 24–27 °C.", bullet_s))
story.append(Paragraph("• <b>Catastrophic pH Probe Step-Drop (Min: -3.14):</b> While pH sits cleanly between ~6.9 and 8.5 from June to August, readings collapse to ~0 and -2 immediately after a September telemetry gap. Because physical fish-pond water cannot sustain negative pH, this clearly reflects probe failure or voltage-reference loss.", bullet_s))
story.append(Paragraph("• <b>MQ-137 Ammonia Overflow &amp; Turbidity Saturation:</b> <i>Ammonia_raw</i> exhibits spikes up to 9.97×10<super>11</super> (likely resistance-to-ppm division-by-zero when sensor resistance drops near zero), flattening both the time series and Pearson correlations. Meanwhile, <i>Turbidity_NTU</i> remains pinned at 100 NTU for prolonged stretches, indicating upper-bound sensor saturation.", bullet_s))

# Side-by-side Figure 2 and Figure 3
fig2_img = Image("fig2_clean.png", width=8.7 * cm, height=6.0 * cm)
fig3_img = Image("fig3_clean.png", width=8.9 * cm, height=4.6 * cm)
fig_table = Table([[fig2_img, fig3_img]], colWidths=[9.0 * cm, 9.0 * cm])
fig_table.setStyle(TableStyle([
    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ("LEFTPADDING", (0, 0), (-1, -1), 0),
    ("RIGHTPADDING", (0, 0), (-1, -1), 0),
]))
story.append(Spacer(1, 3))
story.append(fig_table)
cap_table = Table([[
    Paragraph("Figure 2: Pearson correlation matrix. Note the spurious pH–weight (-0.97) correlation driven by simultaneous probe drift and fish growth.", cap_s),
    Paragraph("Figure 3: Unsupervised Isolation Forest (2% contamination) isolating negative pH probe faults from healthy operating clusters.", cap_s),
]], colWidths=[9.0 * cm, 9.0 * cm])
story.append(cap_table)

story.append(Paragraph("• <b>Spurious Sensor-Drift Correlation:</b> Naive correlation analysis reports <i>pH vs. Fish_Weight = -0.97</i> and <i>pH vs. Fish_Length = -0.94</i>. In reality, fish grew monotonically while the pH probe drifted downward and failed—proving why blind ML training on raw IoT streams produces dangerously misleading feature importance.", bullet_s))
story.append(Paragraph("• <b>Genuine Biological Signal vs. Zeroed Correlation:</b> <i>Nitrate_raw</i> rises steadily from ~150 to ~1,200 as biomass increases (<i>r</i> = 0.89 with length, 0.81 with weight), reflecting real nitrogen-cycle accumulation. Conversely, <i>Ammonia_raw</i> shows <i>r</i> ≈ 0.00 everywhere because extreme 10<super>11</super> outliers dominate linear variance.", bullet_s))

# -------------------- PAGE 3 --------------------
story.append(PageBreak())
story.append(Paragraph("5. Proposed System: What I Would Build", h1_s))
story.append(Paragraph(
    "Using this dataset, I would build an <b>Edge-to-Cloud Aquaculture Water-Quality Anomaly Detection &amp; Alert System</b> "
    "designed for smallholder fish farms in East Africa. Unlike dashboards that merely display raw numbers, the system explicitly "
    "separates <b>hardware/sensor faults</b> (e.g., -127 °C disconnects, negative pH, floating-pin spikes) from <b>true biological "
    "stress events</b> (e.g., falling dissolved oxygen or rising ammonia) before alerting farmers.",
    body_s
))

arch_data = [
    [Paragraph("Pipeline Stage", th_s), Paragraph("Implementation Stack &amp; Design Choice", th_s)],
    [Paragraph("1. Edge Acquisition", td_s), Paragraph("ESP32 node polling DS18B20, pH, DO, turbidity, and gas probes every 20–30 s; on-device sanity filter drops hardware fault codes (-127 °C, negative pH, NaN) and buffers readings locally during Wi-Fi/cellular drops.", td_s)],
    [Paragraph("2. Ingestion Layer", td_s), Paragraph("Lightweight MQTT broker (e.g., HiveMQ / Mosquitto) forwarding JSON payloads to a Python ingestion worker (<i>paho-mqtt</i>) that normalizes units (standardizing to mg/L) and stores validated time series in SQLite/PostgreSQL.", td_s)],
    [Paragraph("3. Anomaly Engine", td_s), Paragraph("Two-tier detection: (a) deterministic domain bounds for instant hardware-fault flags, and (b) rolling-window Isolation Forest / z-score detector over multivariate windows to catch subtle drift and DO/turbidity divergence.", td_s)],
    [Paragraph("4. Operator Dashboard", td_s), Paragraph("Streamlit monitoring console (mirroring my prior ESP32 smart-parking architecture) displaying live pond health, active fault vs. water-stress alerts, uptime gaps, and daily aggregated growth metrics.", td_s)],
]
t_arch = Table(arch_data, colWidths=[3.4 * cm, 14.6 * cm])
t_arch.setStyle(TableStyle([
    ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
    ("GRID", (0, 0), (-1, -1), 0.4, BORDER),
    ("VALIGN", (0, 0), (-1, -1), "TOP"),
    ("TOPPADDING", (0, 0), (-1, -1), 2.1),
    ("BOTTOMPADDING", (0, 0), (-1, -1), 2.1),
]))
story.append(t_arch)
story.append(Spacer(1, 4))

story.append(Paragraph("6. Step-by-Step Implementation Roadmap &amp; Evaluation Strategy", h1_s))
roadmap = [
    ("Step 1 — Schema Harmonization &amp; Data Hygiene:",
     "Unify column names and casing across all 11 pond CSVs, strip timezone suffixes before parsing, drop stray <i>Unnamed</i> columns, and reconcile <i>g/ml</i> vs. <i>mg/L</i> unit metadata with sensor datasheets before cross-pond merging."),
    ("Step 2 — Physics-Guided Fault Filtering &amp; Gap Tagging:",
     "Replace DS18B20 <i>-127.0 °C</i> codes, clamp/flag impossible <i>pH</i> (&lt; 0 or &gt; 14), and apply robust winsorization (or MAD-based filtering) on <i>Ammonia_raw</i> to remove 10<super>11</super> overflow spikes. Preserve a binary <i>is_sensor_fault</i> flag and log gaps &gt; 60 s as explicit outage indicators rather than interpolating across the 230-hour blackout."),
    ("Step 3 — Feature Engineering &amp; Sampling-Rate Alignment:",
     "Because <i>Fish_Length</i> and <i>Fish_Weight</i> have only 111 unique measurements across 172,249 timestamps, avoid row-level random train/test splits (which cause severe data leakage). Aggregate telemetry to <b>daily or sampling-interval windows</b> (mean, std, min, max, rolling 6 h trend, and rate of change) aligned to each unique growth measurement."),
    ("Step 4 — Baseline &amp; Target Modeling:",
     "<i>Anomaly detection:</i> Benchmark rule-based thresholds against Isolation Forest (already flagging 3,444/172,159 = 2.00% of raw rows) and a lightweight One-Class SVM or Autoencoder on sanitized data. <i>Growth forecasting:</i> Train Ridge Regression and Random Forest/XGBoost baselines using <b>chronological walk-forward validation</b> to predict fish weight from sanitized Nitrate, Temperature, and cumulative feeding-period features (excluding drifted pH)."),
    ("Step 5 — Evaluation Metrics &amp; Field Validation:",
     "Evaluate anomaly detectors using precision, recall, F1-score on manually labeled fault windows, and <b>false-alarm rate per day</b> (critical so farmers do not mute alerts). Evaluate growth forecasting with MAE and RMSE in grams, and verify robustness across held-out ponds (e.g., train on <i>IoTPond2</i>, validate on <i>IoTPond3</i>)."),
]
for lead, txt in roadmap:
    story.append(Paragraph(f"• <b>{lead}</b> {txt}", bullet_s))

story.append(Paragraph("7. Key Risks, Limitations &amp; Mitigation", h1_s))
story.append(Paragraph(
    "The dataset’s primary limitation is the lack of independent ground-truth labels for both water-quality anomalies and "
    "hardware malfunctions, alongside documented calibration issues in the initial sensor batch. Mitigations include: (1) keeping "
    "physics-based fault rules decoupled from ML anomaly scores, (2) periodic manual probe recalibration in real deployments, "
    "and (3) testing cross-pond generalization on <i>IoTPond3</i> and <i>IoTPond9</i> before trusting any single-pond model.",
    body_s
))

story.append(Paragraph("8. Reproducibility &amp; Code Artifacts", h1_s))
story.append(Paragraph(
    "All analysis, schema audits, anomaly detection, and PDF report generation were executed in a dedicated Python 3.12 virtual "
    "environment (<i>pandas</i>, <i>numpy</i>, <i>matplotlib</i>, <i>seaborn</i>, <i>scikit-learn</i>, <i>reportlab</i>). "
    "The submitted code package contains: <b>(1) inspect_ponds.py</b> — automated cross-file schema/unit audit; "
    "<b>(2) eda_aquaponics.py</b> — timestamp parsing, summary diagnostics, Isolation Forest flagging, and initial charts; and "
    "<b>(3) build_report_pdf.py</b> — clean figure regeneration and reproducible compilation of this 3-page report.",
    body_s
))

story.append(Spacer(1, 6))
story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER, spaceAfter=4))
story.append(Paragraph(
    "<b>References:</b> (1) Udanor, C., Ogbuokiri, B., &amp; Nweke, O. (2021). <i>Sensor Based Aquaponics Fish Pond Datasets: "
    "IoT Fish Pond Monitoring Datasets</i>. Lacuna Fund / Kaggle. CC BY 4.0. "
    "https://www.kaggle.com/datasets/ogbuokiriblessing/sensor-based-aquaponics-fish-pond-datasets &nbsp;|&nbsp; "
    "(2) Center for Data Science and Artificial Intelligence (DSAIL), Dedan Kimathi University of Technology (2026).",
    small_s
))

doc.build(story)
print(f"SUCCESS! Generated 3-page PDF: {PDF_FILE}")


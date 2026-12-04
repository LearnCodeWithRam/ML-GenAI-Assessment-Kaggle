# Predictive Maintenance on EDFA & SFP Telemetry

**Role Assessment:** AI/ML Engineer II, Solutions R&D — Commtel Networks  
**Environment:** Python 3.10+, offline, laptop CPU only (`0.40 minutes` end-to-end on `5.58 million` raw rows)  
**Total Time Spent:** ~9 hours across Parts A–E  

---

## Project Overview

In this assessment, I analysed real optical telemetry from two **EDFAs** (`1,273,606` rows) and one **SFP multiplexer** (`4,305,818` rows) alongside a `2,771`-entry sensor mapping JSON. Instead of treating this as generic outlier detection, I framed the task around **physical equipment wear and early degradation** (pump laser ageing, SFP laser bias creep, cooling stress, and sudden fibre drops) while cleanly separating network outages and monitoring quirks.

---

## Repository Contents

| File / Folder | Purpose |
| :--- | :--- |
| [Assignment_1_Predictive_Maintenance.ipynb](Assignment_1_Predictive_Maintenance.ipynb) | End-to-end runnable notebook covering Parts A, B, C, D, and E (`Run All`) |
| [requirements.txt](requirements.txt) | Pinned Python package versions |
| [insights.md](insights.md) | Part C: 7 quantified maintenance insights with evidence and plots |
| [decision_log.md](decision_log.md) | Part E: Rejected options, assumptions, surprises, 10x roadmap, offline deployment |
| [outputs/preprocessing_log.md](outputs/preprocessing_log.md) | Part B: Step-by-step preprocessing audit table (`csv` + `md`) |
| [outputs/root_cause_report.md](outputs/root_cause_report.md) | Part D: Learned baseline physics equations & plain-English root-cause cards |
| [outputs/edfa_sensor_inventory.csv](outputs/edfa_sensor_inventory.csv) | Part A: EDFA sensor inventory (`count`, `min`, `max`, `n_distinct`, role) |
| [outputs/sfp_sensor_inventory.csv](outputs/sfp_sensor_inventory.csv) | Part A: SFP sensor inventory (`90` mapped sensors) |
| `outputs/*.parquet` | Processed wide raw tables, cleaned physics tables, and scored timelines |
| `outputs/figures/*.png` | 10 labelled diagnostic and scored timeline charts |

---

## How to Run

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Provide the raw files** (not committed here for confidentiality):
   - Place `edfa_anomalies_f.csv`, `sfp_anomalies_f.csv`, and `Sensor_mapping_edfa_sfp.json` in `./data/` (or in `/kaggle/input/...` when running on Kaggle).
3. **Run the notebook top-to-bottom:**
   - Open `Assignment_1_Predictive_Maintenance.ipynb` and click **Run All**.
   - Measured runtime on CPU over the full `5.58M`-row dataset: **0.40 minutes (~24 seconds)**.

---

## Summary of Results & Outcomes

### 1. Equipment Issues Discovered (Actionable Maintenance Outcomes)
- **SFP Port `STM4-1-4-4` — Clear Early Laser Ageing (Priority Action):**  
  `Laser Bias` rose **+25.0%** (`33.40 mA` → `41.75 mA`) starting `2026-02-17`, running **`+5.89 mA` above** what its `Transmit Power` and `Laser Temperature` explain (`5.44%` of timeline flagged, `peak_bias_ewma_z = 66.76`).
- **EDFA `7a1d09b1` — 28.31% Pump Efficiency Drop & Frozen Current Sensor:**  
  `Pump1 Current` stayed completely frozen at `66.80 mA` across all `5,516` valid bins, while `Pump1 Power` stepped down from `26.0` to `18.64 mW` (`2026-02-22`–`2026-02-24`), causing a **`-28.31%`** efficiency drop (`3,203` bins flagged by the `10%` domain rule).
- **EDFA `010147e2` — Late-March Pump Drive Instability:**  
  After holding steady at `167.20 mA` in February, `Pump1 Current` dropped to `162.67 mA` and swung down to `156.7 mA` from `2026-03-25` to `2026-03-31` (**`57` flagged episodes**, longest `2.83 hours`, `peak_abs_z = 22.41`) at constant `15.0 dBm` `POUT`.

### 2. Monitoring Quirks Separated from Real Hardware Faults
- **January outages & blackouts:** `18–19%` of EDFA bins (`385–403` hours, `Jan 2–21`) were `ICMP = 100` network outages, followed by two ~`22`-day blackouts (`Jan 21–Feb 14`, `Mar 1–23`).
- **Midnight resets in SFP `Current Day`:** Drops to `0 mA` every night at `18:30 UTC` (`00:00 IST`) with `8,581` out-of-range sentinel readings; `Current` is clean and used for modelling.
- **Single-pump `Pump2` noise:** Verified and dropped on both EDFAs.
- **2:00 AM IST thermal cycle:** Enclosure temperatures peak around `02:00 IST` (`31.6–32.5 °C`) and cool at `17:00 IST` (`30.0–30.7 °C`), causing a predictable `~44.5 mA` swing in cooler current (`Pump1 Itec`).

### 3. Model Validation (Label-Free)
| Asset | Baseline False Alarm Rate | Synthetic `+15%` Pump Drift | Synthetic `+8 °C` Cooling Stress | Notes |
| :--- | :---: | :---: | :---: | :--- |
| EDFA `010147e2` | `0.00%` | Caught in **4.9 hrs** (`+0.75%` drift) | Caught (`True`) | `57` real drive-instability episodes in late March |
| EDFA `7a1d09b1` | `0.00%` | N/A (`Pump1 Current` frozen) | Caught (`True`) | `3,203` bins caught by `pump_efficiency` domain rule (`-28.31%`) |

*Key Figures:* [c2_diurnal_ist.png](outputs/figures/c2_diurnal_ist.png) | [c5_sfp_window_disagreement_STM4-1-4-4.png](outputs/figures/c5_sfp_window_disagreement_STM4-1-4-4.png) | [d4_edfa_scored_010147e2.png](outputs/figures/d4_edfa_scored_010147e2.png) | [d5_sfp_scored_STM4-1-4-4.png](outputs/figures/d5_sfp_scored_STM4-1-4-4.png)

---

## AI Assistant Disclosure

Per assessment guidelines, I used an AI coding assistant (**Antigravity / Gemini**) to:
- Speed up boilerplate Python/pandas data-wrangling code, Matplotlib plotting templates, and regex parsing helpers.
- Double-check edge cases in timestamp alignment, sentinel masking order, and label-free synthetic fault evaluation.

All analytical framing, threshold choices, data inspections, interpretations, and engineering decisions were verified directly against the telemetry outputs and plots.

---

## Confidentiality Note

Raw telemetry files (`edfa_anomalies_f.csv`, `sfp_anomalies_f.csv`, `Sensor_mapping_edfa_sfp.json`) are excluded via `.gitignore` and **must never** be committed or uploaded publicly. This repository is intended strictly for **private** submission or `.zip` delivery.

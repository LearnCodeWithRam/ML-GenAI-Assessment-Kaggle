# Part E — My Decision Log

## 1. Options I Considered and Rejected
1. **Lining Up Jittered Timestamps (`60s` align + `5min` resample vs raw timestamps vs `15min`):**
   - *Options:* (a) Pivot raw sub-second timestamps as-is, (b) Snap to `60s` buckets for wide tables and resample to `5min` for modelling, (c) Average straight to `15min`.
   - *My choice:* `60s` snap for wide tables + `5min` grid for modelling.
   - *Why:* Pivoting raw timestamps splits one polling cycle across multiple sparse rows (~80% empty). A 5-minute grid keeps sudden fibre drops visible while making 7-day trends fast on a laptop CPU.
2. **Choosing One SFP Reporting Window (`Current` vs `Current Day` vs `Previous 15min` vs `Previous Day`):**
   - *My choice:* `Current`.
   - *Why:* Checking raw ranges across all four windows showed unphysical negative values in `Current Day` (such as negative laser bias and negative supply voltage) and midnight reset jumps, while `Current` stayed within normal physical limits and matched `Previous 15min` closely.
3. **Choosing the Detection Model (`Physics Residual + EWMA + Isolation Forest` vs `Deep Autoencoder` vs `Supervised XGBoost`):**
   - *My choice:* Physics-informed Huber regression residuals + EWMA + Isolation Forest.
   - *Why:* This dataset has no failure labels (so supervised XGBoost cannot be trained honestly), and there are only 2 EDFAs and 1 SFP host—too small for deep learning, which also cannot explain *why* an alert fired in simple `mA` or `°C` terms.
4. **Handling Outages and Gaps (`ICMP = 100` masking vs forward-fill):**
   - *My choice:* Erase optical values during `ICMP loss = 100` outages and only fill tiny `<= 10 min` misses when the device is reachable.
   - *Why:* Forward-filling across outages or multi-week collection blackouts freezes stale readings and creates fake flatlines or sudden jumps when polling resumes.

## 2. My Assumptions
| Assumption | Confidence | Why I Think So / Check |
| :--- | :--- | :--- |
| The first `14` active days reflect mostly normal healthy operation | `plausible` | Used outlier-resistant Huber regression so occasional spikes inside that window do not skew the baseline. |
| SFP `Transmit Power` is in mW (~0.4–1.1) while `Received Power` is in dBm | `verified` | Checked raw min/median/max ranges before building `laser_efficiency` so linear mW and log dBm were never mixed. |
| `Pump2 *` readings on single-pump EDFAs are non-physical placeholders | `verified` | Confirmed per device that `Pump2` reports `0` or negative junk. |
| `ICMP loss = 100` means the monitoring server could not reach the device | `verified` | Documented in the primer and verified against simultaneous telemetry dropouts. |

## 3. Surprises I Found in the Data
- **Mixed timestamp formats in SFP:** Nearly `126k` valid SFP timestamps fail standard parsing unless `format="mixed"` is set.
- **Mislabeled config column (`Output Power Threshold (PIN)`):** Has `(PIN)` in its name even though it is an output power threshold config setting; classifying it under `config` kept it out of my optical power features.
- **One EDFA (`7a1d09b1`) has flatlined `Pump1 Current`:** Unlike `010147e2`, `Pump1 Current` did not vary, so I added a cooling (`Pump1 Itec`) residual check + `Isolation Forest` fallback so the unit is still monitored.
- **Multi-week collection blackouts:** Two ~3-week gaps mean rolling windows must be measured by calendar time (`24h`, `7D`), never by row count.

## 4. Where I Spent My Time (~9 Hours)
- Part A (Loading, unmapped ID check, SFP name parsing, alignment, sensor inventory): ~2.0h
- Part B (5-min grid, outage/sentinel cleanup, Pump2 & window audit, physics features): ~2.0h
- Part C (IST diurnal checks, correlations, outage & step diagnostics, insights): ~2.0h
- Part D (Physics residuals, Isolation Forest, synthetic fault tests, episode audit): ~2.0h
- Part E (Decision log, plain-English write-up, end-to-end verification): ~1.0h

## 5. What I Would Change With 10x More Data & Two More Weeks
1. **Peer comparison across all 25 assets:** Group EDFAs with the same output set-point so I can separate a hot equipment room from one failing cooling fan.
2. **Connect real maintenance tickets:** Measure true precision, recall, and warning lead-time against actual repair logs instead of synthetic injections.
3. **Predict days-to-limit (RUL):** Track the slope of rising current residuals to estimate how many weeks remain before hitting vendor limits.

## 6. How I Would Deploy This Offline On-Site
I would package this pipeline into a small offline Python container running on an on-premise CPU server (`<= 2` cores, `2 GB` RAM, no internet), scoring incoming 5-minute batches in a few seconds. Baselines would refresh monthly—or whenever a technician logs a part replacement—always skipping `ICMP = 100` outage periods. When an engineer marks an alert as a false alarm or benign maintenance test, that timestamp window gets added to an exclusion list so the system learns without manual code edits.

# Exploratory Insights & Operational Findings (Part C)

*All observations below come directly from my full end-to-end run (`0.40 minutes` CPU runtime) across `1,273,606` EDFA rows, `4,305,818` SFP rows, and `2,771` sensor mappings spanning `2026-01-02` to `2026-03-31`.*

---

## 1. Two EDFAs Run at Different Power Classes—and One Has a Frozen Current Sensor
- **Evidence:** EDFA `010147e2` boosts weak input (`PIN = 0.2 dBm`) to `15.0 dBm` (`gain = 14.8 dB`, `Pump1 Current = 167.2 mA`, `Pump1 Power = 143.0 mW`), whereas EDFA `7a1d09b1` boosts `1.7 dBm` to `7.1 dBm` (`gain = 5.4 dB`, `Pump1 Current = 66.8 mA`). Across all `5,516` valid 5-minute bins on `7a1d09b1`, `Pump1 Current` has `1` unique value (`66.80 mA`, `std = 0.0`). See [c1_edfa_correlations.png](outputs/figures/c1_edfa_correlations.png).
- **Why it matters:** A single global current threshold will not work across both amplifiers, and on `7a1d09b1` monitoring must rely on `Pump1 Power`, `pump_efficiency`, and `Pump1 Itec` instead of pump current.

## 2. EDFA `7a1d09b1` Lost 28.3% of Its Pump Efficiency in Late February
- **Evidence:** Between `2026-02-22` and `2026-02-24`, `7a1d09b1`'s `Pump1 Power` stepped down from `26.0 mW` to `18.64 mW` while `Pump1 Current` remained fixed at `66.8 mA` and `POUT` stayed at `7.1 dBm`. That reduced `pump_efficiency` by **`-28.31%`** (`0.389 -> 0.279 mW/mA`), triggering `3,203` five-minute bins under the `10%` efficiency-drop rule. See [c4_edfa_trend_7a1d09b1.png](outputs/figures/c4_edfa_trend_7a1d09b1.png).
- **Why it matters:** Either the pump laser's optical output degraded sharply or its internal power sensor/current telemetry requires recalibration before output light begins to sag.

## 3. EDFA `010147e2` Developed Pump Drive Instability in Late March
- **Evidence:** After holding steady at `167.20 mA` throughout `2026-02-16`–`2026-03-01`, `010147e2`'s `Pump1 Current` shifted down to `162.67 mA` and swung erratically down to `156.7 mA` between `2026-03-25` and `2026-03-31` (`57` flagged episodes, peak `22.41` MAD-z, longest episode `2.83 hours` on `2026-03-30`) while `POUT` stayed locked at `15.0 dBm` and `ICMP loss = 0`. See [c4_edfa_trend_010147e2.png](outputs/figures/c4_edfa_trend_010147e2.png) and [d4_edfa_scored_010147e2.png](outputs/figures/d4_edfa_scored_010147e2.png).
- **Why it matters:** Unstable pump current at constant output indicates pump-driver or control-loop instability that should be inspected during maintenance before it causes a traffic-impacting trip.

## 4. SFP Port `STM4-1-4-4` Shows Clear Laser Ageing (`+25.0%` Bias Rise)
- **Evidence:** Against its January healthy baseline (`33.40 mA`), `STM4-1-4-4`'s `Laser Bias` climbed steadily from `2026-02-17` through `2026-03-31` to `41.75 mA` (`+25.0%`), running **`+5.89 mA` above** the `35.86 mA` expected from its `Transmit Power` and `Laser Temperature` (`5.44%` of all bins flagged, `peak_bias_ewma_z = 66.76`). Meanwhile, sibling port `STM4-1-4-3` held steady until stepping down `-7.0%` (`33.60 -> 31.25 mA`) in late February, with `0` major `>= 2 dB` Rx drops on either port. See [d5_sfp_scored_STM4-1-4-4.png](outputs/figures/d5_sfp_scored_STM4-1-4-4.png) and [d5_sfp_scored_STM4-1-4-3.png](outputs/figures/d5_sfp_scored_STM4-1-4-3.png).
- **Why it matters:** `STM4-1-4-4` exhibits classic laser diode wear (needing progressively higher drive current to maintain light output) and should be prioritized for preventive SFP replacement.

## 5. Indian Site Enclosure Heat Peaks at 2:00 AM IST—Driving a 44 mA Cooler Swing
- **Evidence:** Converting timestamps to local Indian time (`IST = UTC+5:30`) shows both EDFAs are coolest at `17:00 IST` (`30.00 °C` on `010147e2`, `30.71 °C` on `7a1d09b1`) and warmest around `02:00 IST` (`31.60 °C` and `32.50 °C`). `Pump1 Itec` (thermoelectric cooler current) mirrors this `~1.7 °C` daily cycle, swinging **`44.4–44.5 mA`** (`147.4 -> 191.8 mA` on `010147e2`; `138.0 -> 182.5 mA` on `7a1d09b1`). See [c2_diurnal_ist.png](outputs/figures/c2_diurnal_ist.png).
- **Why it matters:** Night-time warmth (likely shelter HVAC scheduling) explains the daily cooler swing; adjusting `Itec` for `Case Temperature` prevents normal 2 AM warmth from triggering false cooling alarms.

## 6. SFP `Current Day` Resets at Midnight IST and Logs Corrupted Negative Values
- **Evidence:** Comparing all four SFP windows (`Current`, `Current Day`, `Previous 15min`, `Previous Day`) shows `Current Day` plunges vertically to `0 mA` every day around `18:30 UTC` (`00:00 IST` midnight) and logs `8,581` out-of-range values (e.g., `-33.89 mA` Laser Bias, `-3.01 V` Voltage, `+8.98 dBm` Rx), while `Previous Day` is a 24-hour lagged stair-step and `Previous 15min` diverges sharply on `2026-01-08`. `Current` stays physically valid (`3.26–3.35 V`, `29.3–43.4 mA`). See [c5_sfp_window_disagreement_STM4-1-4-4.png](outputs/figures/c5_sfp_window_disagreement_STM4-1-4-4.png).
- **Why it matters:** Using `Current Day` without filtering creates nightly midnight false alarms; choosing `Current` removes reset artefacts cleanly.

## 7. Half of the 90-Day Timeline Is Missing Due to January Outages & Two 3-Week Blackouts
- **Evidence:** Both EDFAs experienced `18–19%` `ICMP = 100` outage bins (`403.3` hours on `010147e2`, `385.2` hours on `7a1d09b1`) concentrated in `2026-01-02`–`2026-01-21`, followed by two ~`22`-day collection blackouts (`2026-01-21`–`2026-02-14` and `2026-03-01`–`2026-03-23`), leaving `43` active days out of `89.7`. In SFP, `41.25%` (`1,775,993` rows across `60` sensor IDs) were unmapped, and `ICMP loss` contained `1,115` out-of-range `<0` or `>100` readings (`-309.3` to `365.99`). See [c3_availability_outages.png](outputs/figures/c3_availability_outages.png).
- **Why it matters:** Separating network reachability dropouts and collection blackouts from optical telemetry stops false alarms when only the management network went down.

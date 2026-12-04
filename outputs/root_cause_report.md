# Plain-English Root-Cause Report (Part D)

## EDFA `010147e2-a40f-5bc9-9e67-87cba7615992`
- **Learned healthy baseline:** `Pump1 Current = 0.09 + (Output Power (POUT): +8.052, Input Power (PIN): -0.065, Pump1 Temperature: +1.849, EDFA Case Temperature: -0.002)` (MAD spread `0.25 mA`)

**CARD — EDFA `010147e2-a40` Flagged (57 episodes; longest 2.83 hrs: 2026-03-30 20:15:00+00:00 to 2026-03-30 23:00:00+00:00)**
- **Evidence:** `Pump1 Current` measured `162.67 mA` vs expected `167.18 mA` (-4.51 mA, peak `18.04` MAD-z), while `POUT` stayed steady at `15.0 dBm`, `PIN` at `0.2 dBm`, and `Case Temp` at `32.4 °C`.
- **Conclusion:** Pump drive instability / shift at constant optical output (network reachable, not an ICMP outage).
## EDFA `7a1d09b1-f212-55f9-98ab-2dc9b42acc98`
- **Baseline note:** `Pump1 Current` is frozen at `66.80 mA`; monitored via `Pump1 Itec` cooling baseline and `pump_efficiency`.

**CARD — EDFA `7a1d09b1-f21` Efficiency Audit (0 residual-controller alerts, but -28.31% efficiency shift)**
- **Evidence:** `Pump1 Current` stayed frozen at `66.80 mA`, while `Pump1 Power` / `pump_efficiency` shifted from `0.389` to `0.279 mW/mA` (-28.31%) at steady `POUT` (`7.1 dBm`).
- **Conclusion:** Optical pump output drop or frozen current-telemetry sensor; inspect unit physically.

## SFP Port `STM4-1-4-3`

**CARD — SFP `STM4-1-4-3` Flagged (2.58% of bins; active window 2026-02-20 15:15:00+00:00 to 2026-03-30 19:35:00+00:00)**
- **Learned baseline:** `Laser Bias = 20.607 + (Transmit Power: +0.009, Laser Temperature: +0.278)` (MAD `0.1 mA`)
- **Evidence:** `Laser Bias` shifted from `33.6 mA` (baseline) to `31.25 mA` (-7.0%), compared against `36.15 mA` expected from `TxPower` & `Laser Temp` (`-4.90 mA` excess; peak `81.82` MAD-z; `0` Rx step drops).
- **Conclusion:** Downward bias step change (check transceiver swap/re-tuning).

## SFP Port `STM4-1-4-4`

**CARD — SFP `STM4-1-4-4` Flagged (5.44% of bins; active window 2026-01-06 01:55:00+00:00 to 2026-03-31 23:15:00+00:00)**
- **Learned baseline:** `Laser Bias = 19.63 + (Transmit Power: -0.074, Laser Temperature: +0.302)` (MAD `0.1 mA`)
- **Evidence:** `Laser Bias` shifted from `33.4 mA` (baseline) to `41.75 mA` (+25.0%), compared against `35.86 mA` expected from `TxPower` & `Laser Temp` (`+5.89 mA` excess; peak `66.76` MAD-z; `0` Rx step drops).
- **Conclusion:** Likely early laser diode ageing (rising bias to maintain Tx light).

# Preprocessing Decision Log

| asset_type | step | action | rationale | affected |
| --- | --- | --- | --- | --- |
| SFP | A.2 Mapping Join | Exclude unmapped sensor IDs | Readings without a mapping entry have unknown units and physical meaning, so keeping them would corrupt analysis. | 1,775,993 rows (60 distinct IDs) excluded |
| EDFA | A.4 Timestamp Alignment | Snap timestamps to 60s buckets and take median | Polling happens sequentially within each minute; snapping aligns sensors of the same cycle onto one row. | 99,464 same-minute collisions merged |
| SFP | A.4 Timestamp Alignment | Snap timestamps to 60s buckets and take median | Polling happens sequentially within each minute; snapping aligns sensors of the same cycle onto one row. | 17,592 same-minute collisions merged |
| EDFA | B.1-B.2 Resample & Gaps | Resample to 5min; erase optical values during ICMP=100 outages; fill <= 10 min polling misses | Keeps real outages and multi-week blackouts untouched while smoothing tiny 1-2 poll misses. | 11 telemetry columns across 2 devices |
| SFP/e2493149 | B.3 Sentinel Cleanup | Mask physically impossible values to NaN before gap filling | Values such as 0V supply voltage, negative laser bias, or -309 dBm indicate unpowered ports or read errors, not real light/current. | 8,581 readings across 6 columns |
| SFP | B.1-B.2 Resample & Gaps | Resample to 5min; erase optical values during ICMP=100 outages; fill <= 10 min polling misses | Keeps real outages and multi-week blackouts untouched while smoothing tiny 1-2 poll misses. | 40 telemetry columns across 1 devices |
| EDFA | B.3 Remove Single-Pump Pump2 | Drop Pump2* readings for 010147e2 | Pump2 values are zero or negative junk because this unit has only one physical pump. | 4 Pump2 columns removed |
| EDFA | B.3 Remove Single-Pump Pump2 | Drop Pump2* readings for 7a1d09b1 | Pump2 values are zero or negative junk because this unit has only one physical pump. | 4 Pump2 columns removed |
| SFP | B.4 Window Selection | Keep 'Current' window only | All 4 windows track the same underlying signal; Current avoids daily reset spikes and 24h lag while showing the cleanest raw values. | Kept 10 columns, dropped 30 duplicate columns |
| EDFA | B.5 Physics Features | Add gain_db, pump_efficiency, control_reserve, delta_T, thermal_stress + 24h/7d rolling trends | Turns raw sensor numbers into physical health indicators using time-aware windows so blackouts are never bridged. | 27 total columns |
| SFP | B.5 Port Panel & Physics Features | Organize active SFP ports uniformly and add laser_efficiency, bias_per_kelvin, volt_dev_3v3, rx_step_diff | Keeps Tx (mW) and Rx (dBm) units consistent and prepares each optical port for per-port baseline monitoring. | 2 active ports, 10 features |

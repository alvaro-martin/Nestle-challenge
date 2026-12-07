# Shift report: Smart Circular Quality Inspection

> **Mode: rules** (no LLM, deterministic text from tool outputs). All line and sensor data is simulated; emission and spec values are assumptions.

**As of:** 2026-12-07 05:57 UTC · **Window:** last 24 h

## 1. Summary

500 lids were inspected and 32 rejected (6.4%). The strongest hot spot is **M2 night** with oval rate 18.2% vs 0.4% elsewhere (z=8.0).
Sensor drift detected: M3 press force +13.4 kN.

## 2. Key numbers

| Metric | Value |
|---|---|
| Lids inspected | 500 |
| Lids rejected | 32 (6.4%) |
| Metal inspected / rejected | 0.650 kg / 0.042 kg |
| Recovered / recycled | 0.041 kg / 0.039 kg (recovery rate 98.0%) |
| CO2e of rejected metal | 0.694 kg |
| CO2e avoided by recycling | 0.613 kg |

## 3. Evidence

**Groups significantly worse than the rest of the line**

| Group | Lids | Reject rate | Basis | Rate vs elsewhere | z |
|---|---|---|---|---|---|
| M2 night | 44 | 20.5% | oval rate | 18.2% vs 0.4% | 8.0 |
| night | 166 | 8.4% | oval rate | 6.0% vs 0.0% | 4.5 |
| COIL-B7 | 52 | 9.6% | scratch rate | 9.6% vs 0.9% | 4.5 |
| M2 afternoon | 52 | 9.6% | scratch rate | 9.6% vs 0.9% | 4.5 |
| M2 | 155 | 10.3% | oval rate | 5.2% vs 0.6% | 3.4 |
| M3 | 174 | 4.0% | oversize rate | 3.4% vs 0.3% | 2.8 |
| COIL-A2 | 285 | 6.7% | oval rate | 3.5% vs 0.0% | 2.8 |

**Sensor evidence for M2 night** (slice vs rest of line): die temperature 81.3 vs 72.0 °C (+4.6σ); vibration 3.0 vs 2.0 mm/s (+4.3σ).

**Sensor evidence for M3** (slice vs rest of line): press force 188.9 vs 180.2 kN (+2.8σ).

**Sensor drift** (trend after removing shift effects)

| Machine | Sensor | Change over window | t | Defect trend (first → last third) |
|---|---|---|---|---|
| M3 | press force | +13.4 kN over 72 h | 28.4 | oversize rate 0.6% → 3.4% |

## 4. Probable causes

- **Oval defects: M2 night** (confidence **high**). Overlapping groups also elevated: night, M2, COIL-A2.
- **Scratch defects: COIL-B7** (confidence **medium**). Overlapping groups also elevated: M2 afternoon.
- **Oversize defects: M3** (confidence **low**).
- **M3 press force drift** (t=28.4), early warning before tolerance is reached.

## 5. Recommended actions

1. **Inspect the die cooling circuit and die-temperature control on M2; recalibrate the setpoint**. die temperature 81.3 °C vs 72.0 elsewhere (effect +4.6σ) in M2 night. (confidence high)
2. **Check press mounting, bearings and tool wear on M2; schedule preventive maintenance**. vibration 3.0 mm/s vs 2.0 elsewhere (effect +4.3σ) in M2 night. (confidence high)
3. **Check die alignment and blank feed on M2**. M2 night oval rate is 18.2% vs 0.4% elsewhere (z=8.0). (confidence high)
4. **Verify press-force calibration and tool wear on M3; recalibrate before the drift reaches tolerance** [preventive]. press force 188.9 kN vs 180.2 elsewhere (effect +2.8σ) in M3. Also: M3 press force drifted +13.4 kN over 72 h (t=28.4); oversize rate 0.6% → 3.4%. (confidence high)
5. **Quarantine coil lot COIL-B7 and request a supplier quality check**. COIL-B7 scratch rate 9.6% vs 0.9% elsewhere (z=4.5); no sensor explanation, which points to material. (confidence medium)
6. **Check tool wear and press calibration on M3**. M3 oversize rate is 3.4% vs 0.3% elsewhere (z=2.8). (confidence low)

## 6. Circularity and CO2e impact

Rejected metal in the window: 0.042 kg, of which 0.039 kg is expected to return as secondary aluminium, avoiding 0.613 kg CO2e versus primary production. 
**Modelled estimate:** the hot spots above account for about 18 rejects beyond the rest-of-line rate, i.e. 0.023 kg of metal and 0.385 kg CO2e that fixing the causes would avoid. This is a model, not a measurement.

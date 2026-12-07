# Smart Circular Quality Inspection

POC for the Nestlé Brazil challenge: automated dimensional inspection of can lids,
framed as sustainability. Prevent defects at the source, then quantify and recover the
unavoidable metal waste.

> Work in progress. Done: spec config, synthetic lid generator, quality engine, circularity engine + SQLite storage, line simulator + MQTT, Streamlit dashboard, AI agent.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

## Generate synthetic lids

```bash
python -m lidinspect.generator --out data/samples
```

Writes labeled PNGs plus `labels.json` (ground-truth dimensions in mm) to `data/samples/`.

## Inspect lids (quality engine)

```bash
python -m lidinspect.quality data/samples/lid_11_dent.png --json   # one image, JSON result
python -m lidinspect.quality --dir data/samples                    # table for a folder
```

Pipeline: Otsu threshold, outer contour, `fitEllipse` on the convex hull, mm conversion,
then rules against `config/spec.yaml`:

| Defect | Rule |
|---|---|
| oversize | mean diameter outside nominal +/- tolerance |
| oval | major - minor axis > ovality tolerance |
| dent | contour sits inside the fitted ellipse by more than the dent tolerance |
| scratch | many thin bright pixels (vs. local median) on the central panel |

Calibration: the camera is fixed, so the scale is `imaging.pixels_per_mm` in the spec. For another
camera, `calibrate_from_reference(img, known_diameter_mm)` derives it from a disc of known size.

Accuracy on the 15 synthetic samples: pass/fail and defect class 15/15 correct; diameter within
0.20 mm (measured is ~0.1 mm high, from the synthetic edge rendering), ovality within 0.10 mm,
area within 1%, dent depth within 0.10 mm. Limitations: good lids read ~0.08 mm "dent" (pixel
quantisation) so the dent tolerance must stay well above that; scratch threshold is tuned on
synthetic images, real photos will need retuning.

## Circularity engine and storage

```bash
python -m lidinspect.pipeline --dir data/samples    # inspect, store in data/lidinspect.db, print KPIs
```

Each lid is inspected, stored in SQLite (`inspections`), and if rejected a traceable
`waste_records` row is added (lid uid, lot, machine, shift, defect class, mass, route, CO2e).
KPIs can be grouped by machine, shift, defect, lot, hour or day (`storage.kpis(db, spec, "machine")`).

Formulas:

- mass (kg) = area (mm2) x thickness (mm) / 1000 x density (g/cm3) / 1000
- kg_recovered = kg_rejected x collection_rate; kg_recycled = kg_recovered x remelt_yield
- recovery_rate = kg_recovered / kg_rejected; reject_rate = rejected lids / inspected lids
- CO2e wasted = kg_rejected x EF_primary; CO2e avoided = kg_recycled x (EF_primary - EF_secondary)
- avoided waste (MODELLED) = kg_rejected x early_detection_share

Assumptions (all in `config/spec.yaml`, none are Nestle data):

| Parameter | Value | Meaning |
|---|---|---|
| thickness | 0.21 mm | aluminium sheet |
| density | 2.70 g/cm3 | aluminium |
| collection_rate | 0.98 | rejected metal that is segregated and collected |
| remelt_yield | 0.95 | collected metal that returns after remelting |
| EF primary | 16.7 kg CO2e/kg | primary aluminium, typical global average |
| EF secondary | 0.84 kg CO2e/kg | recycled aluminium, ~5% of primary |
| early_detection_share | 0.30 | modelled share of rejects preventable by acting early |
| routes | oversize/oval: remelt; dent/scratch: rework_candidate | label only, same KPI treatment |

Limitations: mass uses the flat disc area (real blank is larger); the avoided-waste figure is a
model, not a measurement; the sample metadata (lot/machine/shift) is randomly simulated.

## Line simulator + MQTT

> **All sensor data is simulated.** The lids are synthetic images and the causal links below are
> planted on purpose so root causes can be discovered. Nothing here is real plant data.

```
 simulator --(JSON event per lid, MQTT)--> Mosquitto --> subscriber --> SQLite
  (sensors + synthetic image               nestle/line/<machine>/     inspections, sensor_readings,
   + real quality inspection)              inspection                 waste_records (circularity)
        \______ --no-mqtt: same ingest function called in-process ______/
```

Each event holds metadata (lot, machine, shift, coil batch, timestamp), the sensor readings
(die temperature, press force, vibration, line speed) and the inspection result
(`Result.to_dict()`). The measurement is real pipeline output on the rendered lid; the defect
class was sampled from the conditions, so ground truth is also kept in `simulated.true_defect`
(not stored in the DB).

Run without a broker (writes straight to `data/lidinspect.db`):

```bash
python -m lidinspect.simulator --lids 1500 --seed 42 --span-hours 72   # demo dataset (~12 min)
python -m lidinspect.simulator --lids 100 --seed 1                      # quick run
```

Run with a broker (install one with `sudo apt install mosquitto`, or run
`mosquitto -c docker/mosquitto.conf`; host/port from `MQTT_HOST` / `MQTT_PORT`, default localhost:1883):

```bash
python -m lidinspect.subscriber                       # terminal 1
python -m lidinspect.simulator --lids 500 --mqtt --speed 600   # terminal 2 (600x real time)
```

Planted causal relationships (`config/simulator.yaml`, probability = base + slope x excess over threshold):

| Condition | Sensor effect | Defect effect |
|---|---|---|
| M2 on night shift | die temperature +9 degC, vibration +1.0 mm/s | more oval (die temp > 76) and dent (vibration > 2.5) |
| coil COIL-B7 loaded | none | scratch probability 0.12 |
| M3 after sim hour 24 | press force creeps up 0.25 kN/hour | oversize rises once force > 190 kN (sensor trend comes first) |

## Dashboard (Streamlit)

```bash
python -m lidinspect.simulator --lids 1500 --seed 42 --span-hours 72   # demo data (~12 min), once
streamlit run src/lidinspect/dashboard.py
```

The DB path comes from `LIDINSPECT_DB` (default `data/lidinspect.db`). With no data the app shows the
command above instead of failing. Sidebar filters (date range, machine, shift) apply to the Quality and
Circularity tabs. Spec/emission values are assumptions and all line/sensor data is simulated; the page says so.

| Tab | What it shows |
|---|---|
| Inspect a lid | Upload images, pick a sample or generate a synthetic lid by defect type. Annotated overlay (detected contour, fitted ellipse, measured mm), PASS/FAIL badge with defect class, measured-vs-spec table, and the circularity output beside it (mass, route, CO2e, traceability record). "Save to database" makes it appear in the other tabs. |
| Quality | Reject rate, defect mix, machine x shift heatmap (M2-night stands out), defects by coil lot and machine, reject-rate trend, sensor trends per machine with a healthy band and alert threshold (die temperature, press force incl. the M3 drift, vibration, line speed), diameter control chart (mean +/- 3 sigma, spec limits). |
| Circularity | kg inspected / rejected / recovered / recycled, recovery rate, CO2e of waste and avoided, MODELLED avoidable waste, metal-flow Sankey, rejected kg by defect, route, machine and shift, filterable traceability table with CSV download. |

![Inspect a lid](docs/dashboard-inspect.png)
![Quality](docs/dashboard-quality.png)
![Circularity](docs/dashboard-circularity.png)

Limitations: uploaded images are assumed to use the fixed camera scale and the same lid type; the
dashboard reads the SQLite file directly (no API yet); no authentication, so do not expose it publicly.

## AI agent (LangGraph + LangChain, optional LLM)

An agent that watches the data, finds likely root causes and writes a shift report for the production head.
It works **without any API key** (rules mode); an LLM is optional.

```
 detect --alerts or --force--> investigate --> recommend --> report --> END
   |                            (tools)         (playbook)    (rules text, or LLM text
   +--no alerts--> quiet_report --> END                        checked against the tool numbers)
```

- **Tools** (`src/lidinspect/agent/tools.py`, plain deterministic functions, also exposed as LangChain tools):
  reject rate by machine/shift/coil/machine x shift, top offenders (two-proportion z-test against the rest of
  the line, per group and per defect class), sensor-vs-defect effect sizes, sensor drift (trend after removing
  shift effects), circularity KPIs, and a read-only SQL tool (one SELECT, read-only connection, row cap).
- **Rules mode**: the report and the Q&A answers are templated text from the same tool outputs; Q&A maps keywords
  (why / recover / drift / coil / machine / shift) to tools and is labelled "rules mode".
- **LLM mode** (OpenAI via `langchain-openai`): put `OPENAI_API_KEY=...` in a local `.env` file (copy
  `.env.example`; `.env` is git-ignored) or export it. The default model is `gpt-5.6-luna` (cheap, supports tool
  calling); change it with `LLM_MODEL=...` (model ids change, so check OpenAI's model list if the default is
  rejected). The model writes the report from the evidence JSON and answers questions with a tool-calling agent.
  Any number in its text that cannot be traced to tool outputs makes the report fall back to rules mode (with a
  note); Q&A answers get a warning. Prompts live in `src/lidinspect/agent/prompts.py`. Check your setup with
  `python -m lidinspect.agent llm-check` (one tiny call; prints only the reply or the error, never the key).
  **With a key, evidence derived from the database (simulated data here) is sent to OpenAI.** For Docker, pass the
  same variable to the containers (`env_file: .env` or `OPENAI_API_KEY` in the compose file), never bake it into an image.
- Thresholds and the corrective-action playbook are in `config/agent.yaml` (hand-written, generic).

```bash
python -m lidinspect.agent report                         # shift report (last 24 h of data)
python -m lidinspect.agent report --machine M2 --shift night --out reports/m2_night.md
python -m lidinspect.agent ask "why is M2 night rejecting so much?"
python -m lidinspect.agent alerts                         # threshold check only, no LLM
python -m lidinspect.agent llm-check                      # which provider/model, plus one test call
python -m lidinspect.subscriber --alert-every 100         # print alerts while ingesting MQTT events
```

The dashboard has an **AI Agent** tab: mode banner (LLM vs rules), "Generate shift report" with markdown
download, the list of tools called, and a chat box. A real rules-mode report generated from the demo
database is in [docs/sample_shift_report.md](docs/sample_shift_report.md): it finds the planted M2-night
oval/dent problem (die temperature and vibration up), the COIL-B7 scratches and the M3 press-force drift.

Limitations: the window is counted back from the newest record (the data is simulated, not live); statistics are
simple (z-tests, a linear trend) and groups overlap (e.g. "night" vs "M2 night"), so overlapping groups are
listed as secondary; confidence levels are heuristic; the LLM path is covered by tests with fake models only
(no real provider call has been made in this repo, so run `llm-check` once with your key).

## Tests

```bash
pytest
```

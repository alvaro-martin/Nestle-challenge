# Smart Circular Quality Inspection

**Automated dimensional inspection of can lids and bottoms, framed as sustainability.**
Prevent defects at the source, then quantify, classify and recover the aluminium waste that cannot be avoided.

A working proof of concept for the Nestlé Brazil open-innovation challenge *"Automatização da medição das dimensões de tampas e fundos de latas"* and its sustainability brief (Industry 4.0 for circular economy, lower emissions and smart resource management).

> **Everything here is a simulation.** The lid images are synthetic, all line and sensor data is simulated, and the specifications, tolerances and emission factors are assumptions. No Nestlé data is used. See [Limitations](#limitations-and-what-a-real-pilot-needs).

## The idea

| Pillar | What the POC does |
|---|---|
| **Quality** | Computer vision measures every lid in millimetres (diameter, ovality, dent depth, scratches), checks it against the specification and classifies the defect (oversize, oval, dent, scratch). |
| **Prevent** | Inspection data is joined with simulated line sensors (die temperature, press force, vibration, line speed). An AI agent finds *which machine, shift or coil lot* produces defects, spots sensor drift before defects rise, and recommends corrective actions. Fewer defective lots means less wasted metal, rework and energy. |
| **Recover** | Each rejected lid becomes a traceable waste record (lot, machine, shift, defect class, mass, recovery route). A circularity dashboard shows kg rejected, recovered and recycled, recovery rate, and CO2e wasted versus avoided by recycling instead of primary production. |

Context from the challenge research (verify the sources before quoting): Brazil recycles about 97.3% of its beverage cans, and secondary aluminium needs roughly 5% of the energy of primary aluminium. That is why *avoiding* defective lids is better than recycling them, and recycling is still the right route for the unavoidable rest.

## Quick start (Docker)

Requires Docker with Compose. No API key needed.

```bash
docker compose up --build
```

Open **http://localhost:8502** (the dashboard container listens on 8501; the host port is 8502 so it does not clash with other Streamlit apps; change it with `DASHBOARD_PORT=8501 docker compose up --build`).

The dashboard is populated immediately: a one-shot `seed` service copies a committed demo database (1500 simulated lids over 3 days) into a shared volume. On a clean volume the dashboard is healthy about 45 seconds after start (image already built).

To also stream new simulated lids through the MQTT broker into the same database:

```bash
docker compose --profile live up --build               # adds the simulator (300 lids by default)
LIDS=100 SPEED=0 docker compose --profile live up      # options: LIDS, SEED, SPAN_HOURS, SPEED
docker compose down -v                                 # stop and delete the demo volume
```

Run the agent from the command line inside the stack:

```bash
docker compose exec dashboard python -m lidinspect.agent report
docker compose exec dashboard python -m lidinspect.agent ask "why is M2 night rejecting so much?"
```

Optional LLM: copy `.env.example` to `.env`, set `OPENAI_API_KEY`, and restart. Without it the agent runs in deterministic *rules mode*.

## Architecture

```mermaid
flowchart LR
    subgraph Line["Simulated line"]
        SIM["Line simulator<br/>3 machines, 3 shifts, coil lots<br/>sensors + defects (causal)"]
        GEN["Synthetic lid image<br/>(OpenCV)"]
    end
    SIM --> GEN --> QE
    subgraph Edge["Inspection"]
        QE["Quality engine<br/>threshold, contour, ellipse fit<br/>mm measurement, rules"]
    end
    QE -- "JSON event per lid" --> MQ[("Mosquitto<br/>MQTT")]
    MQ --> SUB["Subscriber"]
    SUB --> CE["Circularity engine<br/>mass, route, traceability, CO2e"]
    CE --> DB[("SQLite<br/>inspections, sensor_readings,<br/>waste_records")]
    DB --> DASH["Streamlit dashboard<br/>Inspect, Quality, Circularity"]
    DB --> AG["AI agent (LangGraph)<br/>tools, root causes, report, Q&A"]
    AG --> DASH
    UP["Upload / generate a lid"] --> QE
    QE --> DASH
```

```
 simulator --(MQTT: nestle/line/<machine>/inspection)--> Mosquitto --> subscriber --> SQLite
                                                                                        |
                              dashboard (Inspect | Quality | Circularity | AI Agent) <-+-> agent (LangGraph)
```

### Technologies demonstrated

| Industry 4.0 area | In this POC |
|---|---|
| Computer vision | OpenCV: Otsu threshold, contours, `fitEllipse`, calibration to mm, rule-based defect classes (no deep learning, on purpose: see below) |
| Industrial IoT | Simulated line sensors, MQTT (Mosquitto, paho-mqtt), event schema, SQLite store, optional alert hook |
| AI agents | LangGraph workflow (detect, investigate, recommend, report), LangChain tools, optional OpenAI LLM with a deterministic rules fallback |
| Data analytics | z-tests of each group against the rest of the line, sensor effect sizes, drift detection, control charts, circularity KPIs |
| Sustainability | Metal mass, recovery routes, CO2e wasted vs avoided, modelled avoidable waste |

Stack: Python, OpenCV, NumPy, pandas, SQLite, paho-mqtt, Streamlit, Plotly, LangGraph, LangChain, Docker Compose.

## Screenshots

| Inspect a lid | Quality |
|---|---|
| ![Inspect a lid](docs/dashboard-inspect.png) | ![Quality](docs/dashboard-quality.png) |

| Circularity | AI Agent |
|---|---|
| ![Circularity](docs/dashboard-circularity.png) | ![AI Agent](docs/dashboard-agent.png) |

A sample report written by the agent from the demo database: [docs/sample_shift_report.md](docs/sample_shift_report.md).

## The demo story (planted on purpose)

The simulator links defects to conditions so a root cause exists to be found. The agent finds all three from the data alone:

| Planted cause | What the data shows | What the agent recommends |
|---|---|---|
| **M2 on the night shift** runs hot and vibrates | Reject rate 20.0% (others 2 to 11%), mostly oval and dent; die temperature 81 vs 72 °C, vibration 3.0 vs 2.0 mm/s | Inspect the die cooling circuit and setpoint, check press mounting and bearings |
| **Coil lot COIL-B7** | Scratch rate about 10% vs about 1% on other coils, no sensor explanation | Quarantine the coil lot and ask the supplier for a quality check |
| **M3 press force drifts up** | Press force +13 kN over 72 h before oversize defects rise (0.6% to 3.4%) | Recalibrate the press force before it reaches tolerance (preventive) |

## How it works

### Quality engine (`src/lidinspect/quality.py`)
Otsu threshold, outer contour, ellipse fit on the convex hull (so a dent does not bias the fit), conversion to mm with the camera scale from the spec (`calibrate_from_reference()` derives it from a disc of known size), then rules against `config/spec.yaml`:

| Defect | Rule |
|---|---|
| oversize | mean diameter outside nominal ± tolerance |
| oval | major minus minor axis above the ovality tolerance |
| dent | contour sits inside the fitted ellipse by more than the dent tolerance |
| scratch | many thin bright pixels (versus the local median) on the central panel |

Accuracy on the 15 synthetic sample lids (ground truth known): **pass/fail and defect class 15/15 correct**; ovality within 0.10 mm, dent depth within 0.10 mm, area within 1%. Measured diameter reads about 0.1 mm high, which is within the 0.20 mm test tolerance and is most likely the synthetic edge rendering. Classical CV was chosen over YOLO because the challenge asks for measured dimensions and specification compliance, which need repeatable sub-millimetre numbers; there is also no labelled data to train a detector.

### Circularity engine (`src/lidinspect/circularity.py`)

- mass (kg) = area (mm²) × thickness (mm) / 1000 × density (g/cm³) / 1000
- kg recovered = kg rejected × collection rate; kg recycled = kg recovered × remelt yield
- recovery rate = recovered / rejected; reject rate = rejected lids / inspected lids
- CO2e wasted = kg rejected × EF primary; CO2e avoided = kg recycled × (EF primary − EF secondary)
- avoidable waste (**modelled**) = kg rejected × early-detection share

| Assumption (`config/spec.yaml`) | Value |
|---|---|
| Lid | 54.0 mm outer diameter, ±0.30 mm, ovality ≤ 0.30 mm, dent ≤ 0.25 mm |
| Sheet thickness / density | 0.21 mm / 2.70 g/cm³ |
| Collection rate / remelt yield | 0.98 / 0.95 |
| Emission factor primary / secondary aluminium | 16.7 / 0.84 kg CO2e per kg (secondary is about 5% of primary) |
| Early-detection share (modelled) | 0.30 |

### AI agent (`src/lidinspect/agent/`)

```
 detect --alerts or forced--> investigate --> recommend --> report --> END
   |                           (tools)         (playbook)    (rules text, or LLM text
   +--no alerts--> quiet_report --> END                       checked against the tool numbers)
```

- **Tools**: reject rate by machine, shift, coil and machine × shift; top offenders (two-proportion z-test against the rest of the line, per group and per defect class); sensor-versus-defect effect sizes; sensor drift (trend after removing shift effects, so the normal night-versus-day difference is not flagged); circularity KPIs; a read-only SQL tool (one SELECT, read-only connection, row cap).
- **Rules mode** (default, no key): the report and the Q&A answers are templated text from the same tool outputs; every figure comes from tools. Q&A maps keywords (why, recover, drift, coil, machine, shift) to tools; "status of M1 at morning" (also Portuguese: manhã/tarde/noite) gives lids, reject rate and defect mix vs the rest of the line, sensor means, top coil lots and a normal/watch/alert verdict and is labelled "rules mode".
- **LLM mode** (optional): set `OPENAI_API_KEY` in `.env` (see `.env.example`). Default model `gpt-5.6-luna`, override with `LLM_MODEL` in `.env` (also passed through `docker compose`; model ids change, list yours with the OpenAI models endpoint). `gpt-5*`/`o*` models are called through the Responses API (they reject function tools on chat completions while reasoning), other OpenAI models use chat completions. If a call fails, the provider's own (key-masked) error message is shown and the agent answers in rules mode. The model writes the report and answers questions with a tool-calling agent; any number it states that cannot be traced to tool output makes the report fall back to the rules text, with a note. `python -m lidinspect.agent llm-check` tests your setup with two tiny calls (plain and tool calling). With a key, evidence derived from the database (simulated data here) is sent to OpenAI.
- Thresholds and the corrective-action playbook (generic, hand-written) are in `config/agent.yaml`.

## Local development (without Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

```bash
python -m lidinspect.generator --out data/samples                  # 15 labelled synthetic lids + labels.json
python -m lidinspect.quality --dir data/samples                    # inspect a folder (table); add a file path and --json for one lid
python -m lidinspect.pipeline --dir data/samples                   # inspect + store + print circularity KPIs
python -m lidinspect.simulator --lids 1500 --seed 42 --span-hours 72   # demo database (data/lidinspect.db)
streamlit run src/lidinspect/dashboard.py                          # http://localhost:8501
python -m lidinspect.agent report                                  # shift report (see also: ask, alerts, llm-check)
pytest                                                             # 57 pass offline, no API key needed; +1 broker test runs when Mosquitto is up
```

With an MQTT broker (for example `mosquitto -c docker/mosquitto.conf`; host and port from `MQTT_HOST` / `MQTT_PORT`):

```bash
python -m lidinspect.subscriber --alert-every 100                  # terminal 1: MQTT -> SQLite, prints alerts
python -m lidinspect.simulator --lids 500 --mqtt --speed 600       # terminal 2: publish lids
```

The database path comes from `LIDINSPECT_DB` (default `data/lidinspect.db`, git-ignored).

## Project structure

```
config/        spec.yaml (lid spec, tolerances, circularity assumptions), simulator.yaml (causal scenarios), agent.yaml
src/lidinspect/
  generator.py     synthetic lids with ground truth        quality.py     measurement + defect rules
  circularity.py   mass, routes, KPIs, CO2e                storage.py     SQLite schema (WAL), KPI queries
  simulator.py     causal line simulator                   mqtt_io.py     MQTT publish/subscribe + ingest
  subscriber.py    MQTT -> SQLite service                  pipeline.py    inspect + store CLI
  analytics.py     DataFrame helpers for the dashboard     dashboard.py   Streamlit app (4 tabs)
  agent/           tools, rules, LLM layer, LangGraph workflow, CLI
data/samples/  15 generated lids + labels.json             data/demo/     committed demo database (simulated)
docker/        mosquitto.conf                              docs/          screenshots and a sample agent report
tests/         58 tests (1 needs a broker) (generator, quality, circularity, simulator, dashboard, agent)
Dockerfile, docker-compose.yml
```

## Limitations and what a real pilot needs

What this POC is not:
- **Synthetic data only.** Images, line sensors and causal links are simulated. The root causes the agent finds were planted by the simulator; this shows the method works, not that these causes exist in a real plant.
- **Assumed numbers.** Specification, tolerances, thickness, collection and remelt rates and emission factors are placeholders, not Nestlé data. The avoided-waste figure is a model with one assumption.
- **One lid type**, flat-disc mass (the real blank is larger), fixed camera scale, and uploaded photos must match that scale.
- **Simple statistics** (z-tests, a linear trend); overlapping groups (for example "night" and "M2 night") are listed as secondary; confidence levels are heuristic.
- **LLM path:** the OpenAI integration is tested offline with fake models and by building the agent with the real client class; the live path (report, Q&A, tool calling) was checked once by hand with `gpt-5.6-luna`; run `python -m lidinspect.agent llm-check` with your own key.
- **Demo-grade deployment:** SQLite, anonymous MQTT, no authentication or TLS. Do not expose it publicly.

What a pilot on a real line would need:
1. Real cameras, lighting and optics with a proper calibration target and a measurement-system study (gauge R&R) against a reference gauge.
2. The real drawing specification and tolerances for each lid and bottom type, and labelled images of real defects (then a learned detector for visual defects can be added next to the dimensional measurement).
3. Integration with the line: PLC or OPC UA for sensor data, a reject gate, and MES/traceability identifiers instead of simulated ones.
4. Sampling plan and statistical validation (representative sampling per lot, false-reject and false-accept rates, SPC rules agreed with quality engineers).
5. Measured scrap, recovery and energy data to replace the circularity assumptions, and security, availability and data-governance review.

## Next steps

- Pilot on one line with real images and specs; compare the vision measurement with the lab gauge.
- Add a defect detector (anomaly detection or YOLO) once labelled data exists.
- Replace the simulator with real sensor feeds; move storage to a time-series or relational server.
- Closed loop: let the agent propose setpoint changes that an engineer approves.

## Licence

Apache License 2.0, see [LICENSE](LICENSE).

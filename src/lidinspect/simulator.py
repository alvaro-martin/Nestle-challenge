"""Line simulator: produces lid inspection events with causally linked sensor data.

ALL SENSOR DATA AND CAUSAL EFFECTS ARE SIMULATED (see config/simulator.yaml).
For every lid: sample machine/time -> sensors -> defect class (probabilities depend on the
sensors and coil) -> render the lid with the generator -> run the real quality inspection ->
publish one JSON event (MQTT, or in-process with --no-mqtt behaviour by default).

Run: python -m lidinspect.simulator --lids 500 --seed 42 [--mqtt] [--speed N]
"""
import argparse
import random
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import yaml

from . import storage
from .circularity import new_lid_uid
from .config import load_spec
from .generator import render
from .mqtt_io import DirectPublisher, MqttPublisher
from .quality import inspect

DEFAULT_CFG = Path(__file__).resolve().parents[2] / "config" / "simulator.yaml"
CLASSES = ["oversize", "oval", "dent", "scratch"]


def load_config(path=DEFAULT_CFG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


class LineModel:
    """Pure sampling model (no images): conditions -> sensors -> defect probabilities."""

    def __init__(self, cfg: dict, seed: int, start: datetime):
        self.cfg, self.seed, self.start = cfg, seed, start
        self.rng = random.Random(seed)

    def shift_of(self, ts: datetime) -> str:
        h = ts.hour
        for name, (a, b) in self.cfg["shifts"].items():
            if (a <= h < b) if a < b else (h >= a or h < b):
                return name
        raise ValueError(h)

    def coil_for(self, machine: str, ts: datetime) -> str:
        """Coil batch loaded on a machine; changes every coil_change_hours (deterministic)."""
        hours = (ts - self.start).total_seconds() / 3600
        block = int(hours // self.cfg["coil_change_hours"])
        r = random.Random(f"{self.seed}-{machine}-{block}")
        names, weights = zip(*self.cfg["coil_batches"].items())
        return r.choices(names, weights)[0]

    def sensors(self, machine: str, shift: str, ts: datetime) -> dict:
        c, sc = self.cfg["sensors"], self.cfg["scenarios"]
        s = {k: self.rng.gauss(v["mean"], v["sd"]) for k, v in c.items()}
        hot = sc["hot_night_m2"]
        if machine == hot["machine"] and shift == hot["shift"]:
            s["die_temp_c"] += hot["die_temp_delta_c"]
            s["vibration_mm_s"] += hot["vibration_delta_mm_s"]
        d = sc["drift_m3"]
        hours = (ts - self.start).total_seconds() / 3600
        if machine == d["machine"] and hours > d["start_hour"]:
            s["press_force_kn"] += d["press_force_kn_per_hour"] * (hours - d["start_hour"])
        return {k: round(v, 2) for k, v in s.items()}

    def defect_probs(self, sensors: dict, coil: str) -> dict:
        p = dict(self.cfg["base_defect_probs"])
        for cls, rule in self.cfg["causal_rules"].items():
            p[cls] += rule["slope"] * max(0.0, sensors[rule["sensor"]] - rule["threshold"])
        p["scratch"] = max(p["scratch"], self.cfg["scratch_coil_prob"].get(coil, 0.0))
        return {k: min(v, self.cfg["max_prob"]) for k, v in p.items()}

    def sample_defect(self, probs: dict) -> str:
        u, acc = self.rng.random(), 0.0
        for cls in CLASSES:
            acc += probs[cls]
            if u < acc:
                return cls
        return "good"

    def events(self, n: int, span_hours: float):
        """Yield n pre-render events spread evenly over span_hours from start."""
        step = timedelta(hours=span_hours / n)
        for i in range(n):
            ts = self.start + step * i
            machine = self.rng.choice(self.cfg["machines"])
            shift = self.shift_of(ts)
            coil = self.coil_for(machine, ts)
            sensors = self.sensors(machine, shift, ts)
            label = self.sample_defect(self.defect_probs(sensors, coil))
            yield {"ts": ts, "machine_id": machine, "shift": shift, "coil_batch": coil,
                   "lot_id": f"LOT-{ts:%Y%m%d}-{shift[:3].upper()}", "sensors": sensors,
                   "true_defect": label}


def run(n, seed, publisher, start=None, span_hours=24.0, speed=0.0, cfg=None, spec=None,
        progress=True):
    """Simulate n lids: render, inspect with the real engine, publish one event each."""
    cfg, spec = cfg or load_config(), spec or load_spec()
    start = start or (datetime.now(timezone.utc) - timedelta(hours=span_hours)).replace(
        minute=0, second=0, microsecond=0)
    model = LineModel(cfg, seed, start)
    np_rng = np.random.default_rng(seed)
    step_s = span_hours * 3600 / n
    for i, ev in enumerate(model.events(n, span_hours)):
        img, _truth = render(spec, ev["true_defect"], np_rng)
        result = inspect(img, spec)
        event = {
            "schema": 1,
            "lid_uid": new_lid_uid(),
            "ts": ev["ts"].isoformat(),
            "machine_id": ev["machine_id"], "lot_id": ev["lot_id"], "shift": ev["shift"],
            "coil_batch": ev["coil_batch"], "sensors": ev["sensors"],
            "inspection": result.to_dict(),
            "simulated": {"true_defect": ev["true_defect"], "note": "all data simulated"},
        }
        publisher.publish(event)
        if speed:
            time.sleep(step_s / speed)
        if progress and (i + 1) % 100 == 0:
            print(f"[simulator] {i + 1}/{n} lids")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lids", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--span-hours", type=float, default=72.0, help="simulated time window")
    ap.add_argument("--start", help="ISO start time (UTC); default: now minus span")
    ap.add_argument("--mqtt", action="store_true", help="publish to the broker (else write to DB directly)")
    ap.add_argument("--speed", type=float, default=0.0,
                    help="N x real time between lids (0 = as fast as possible)")
    ap.add_argument("--db", default=None, help="DB for the no-broker mode")
    ap.add_argument("--config", default=DEFAULT_CFG)
    args = ap.parse_args()
    spec, cfg = load_spec(), load_config(args.config)
    start = datetime.fromisoformat(args.start).astimezone(timezone.utc) if args.start else None
    pub = MqttPublisher() if args.mqtt else DirectPublisher(storage.connect(args.db), spec)
    try:
        run(args.lids, args.seed, pub, start, args.span_hours, args.speed, cfg, spec)
    finally:
        pub.close()
    print("done")


if __name__ == "__main__":
    main()

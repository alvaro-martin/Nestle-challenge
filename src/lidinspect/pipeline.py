"""Quality + circularity in one step: inspect an image, compute mass/route, store it.

Run: python -m lidinspect.pipeline --dir data/samples --db data/lidinspect.db
"""
import argparse
import random
from pathlib import Path

import cv2

from . import storage
from .config import load_spec
from .quality import inspect


def process_image(path, db, lot, machine, shift, spec=None, ts=None) -> dict:
    """Inspect an image file, compute circularity, store. Returns inspection+waste summary."""
    spec = spec or load_spec()
    path = Path(path)
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    result = inspect(img, spec)
    w = storage.record(db, result, spec, image=path.name, ts=ts,
                       meta={"lot_id": lot, "machine_id": machine, "shift": shift})
    return {"result": result, "waste": w}


def print_kpis(db, spec, group_by=None):
    rows = storage.kpis(db, spec, group_by)
    print(f"\n== KPIs{' by ' + group_by if group_by else ''} ==")
    print(f"{'group':12}{'lids':>5}{'rej':>5}{'rej%':>7}{'kg_insp':>9}{'kg_rej':>9}"
          f"{'kg_rec':>9}{'kg_recy':>9}{'recov%':>8}{'CO2e_waste':>11}{'CO2e_avoid':>11}")
    for k in rows:
        print(f"{str(k['group']):12}{k['lids_inspected']:5d}{k['lids_rejected']:5d}"
              f"{k['reject_rate']*100:7.1f}{k['kg_inspected']:9.4f}{k['kg_rejected']:9.4f}"
              f"{k['kg_recovered']:9.4f}{k['kg_recycled']:9.4f}{k['recovery_rate']*100:8.1f}"
              f"{k['co2e_wasted_kg']:11.4f}{k['co2e_avoided_kg']:11.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dir", default="data/samples")
    ap.add_argument("--db", default=None, help="default data/lidinspect.db")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    spec, db = load_spec(), storage.connect(args.db)
    rng = random.Random(args.seed)  # simulated traceability metadata
    for f in sorted(Path(args.dir).glob("*.png")):
        process_image(f, db, lot=rng.choice(["LOT-001", "LOT-002"]),
                      machine=rng.choice(["M1", "M2"]), shift=rng.choice(["day", "night"]),
                      spec=spec)
    print_kpis(db, spec)
    print_kpis(db, spec, "defect")
    print_kpis(db, spec, "machine")
    print_kpis(db, spec, "shift")
    k = storage.kpis(db, spec)[0]
    print(f"\nModelled (assumption early_detection_share={spec.early_detection_share}): "
          f"{k['avoided_waste_kg_modelled']:.4f} kg / "
          f"{k['avoided_waste_co2e_kg_modelled']:.3f} kg CO2e avoidable by catching defects early")


if __name__ == "__main__":
    main()

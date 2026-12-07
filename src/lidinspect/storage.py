"""SQLite storage (stdlib): inspections + waste_records, with KPI queries.

Default DB: data/lidinspect.db (gitignored).
"""
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from . import circularity
from .config import Spec

DEFAULT_DB = Path(__file__).resolve().parents[2] / "data" / "lidinspect.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS inspections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lid_uid TEXT NOT NULL UNIQUE,
    ts TEXT NOT NULL,
    image TEXT,
    lot_id TEXT, machine_id TEXT, shift TEXT,
    passed INTEGER NOT NULL,
    defect_class TEXT NOT NULL,
    defects TEXT NOT NULL,
    diameter_mm REAL, ovality_mm REAL, area_mm2 REAL,
    dent_depth_mm REAL, scratch_pixels INTEGER,
    mass_kg REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS waste_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    inspection_id INTEGER NOT NULL REFERENCES inspections(id),
    lid_uid TEXT NOT NULL,
    ts TEXT NOT NULL,
    lot_id TEXT, machine_id TEXT, shift TEXT,
    defect_class TEXT NOT NULL,
    mass_kg REAL NOT NULL,
    route TEXT NOT NULL,
    co2e_wasted_kg REAL NOT NULL,
    co2e_avoided_kg REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_insp_ts ON inspections(ts);
CREATE INDEX IF NOT EXISTS idx_waste_ts ON waste_records(ts);
"""
# group_by name -> SQL expression valid on both tables
GROUPS = {"machine": "machine_id", "shift": "shift", "defect": "defect_class",
          "lot": "lot_id", "hour": "substr(ts,1,13)", "day": "substr(ts,1,10)"}


def connect(path=None) -> sqlite3.Connection:
    path = str(path or DEFAULT_DB)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.row_factory = sqlite3.Row
    db.executescript(SCHEMA)
    return db


def record(db, result, spec: Spec, image=None, meta=None, ts=None) -> dict:
    """Store one inspection (+ waste record if rejected). Returns the waste record or None."""
    meta = meta or {}
    ts = ts or datetime.now(timezone.utc).isoformat()
    m = result.measurement
    uid = circularity.new_lid_uid()
    mass = circularity.lid_mass_kg(m.area_mm2, spec)
    cur = db.execute(
        "INSERT INTO inspections (lid_uid, ts, image, lot_id, machine_id, shift, passed,"
        " defect_class, defects, diameter_mm, ovality_mm, area_mm2, dent_depth_mm,"
        " scratch_pixels, mass_kg) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (uid, ts, image, meta.get("lot_id"), meta.get("machine_id"), meta.get("shift"),
         int(result.passed), result.primary_defect, json.dumps(result.defects),
         m.mean_diameter_mm, m.ovality_mm, m.area_mm2, m.dent_depth_mm,
         m.scratch_pixels, mass))
    w = circularity.waste_record(result, spec, uid, meta, ts)
    if w:
        db.execute(
            "INSERT INTO waste_records (inspection_id, lid_uid, ts, lot_id, machine_id, shift,"
            " defect_class, mass_kg, route, co2e_wasted_kg, co2e_avoided_kg)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (cur.lastrowid, uid, ts, w["lot_id"], w["machine_id"], w["shift"],
             w["defect_class"], w["mass_kg"], w["route"], w["co2e_wasted_kg"],
             w["co2e_avoided_kg"]))
    db.commit()
    return w


def kpis(db, spec: Spec, group_by: str = None, since: str = None) -> list:
    """KPI dicts overall (group_by=None) or per group: machine|shift|defect|lot|hour|day.

    `since` is an ISO timestamp lower bound. Each dict has a 'group' key.
    """
    expr = GROUPS[group_by] if group_by else "'all'"
    where, params = ("WHERE ts >= ?", (since,)) if since else ("", ())
    insp = {r["g"]: r for r in db.execute(
        f"SELECT {expr} AS g, COUNT(*) n, SUM(mass_kg) kg FROM inspections {where} GROUP BY g",
        params)}
    waste = {r["g"]: r for r in db.execute(
        f"SELECT {expr} AS g, COUNT(*) n, SUM(mass_kg) kg FROM waste_records {where} GROUP BY g",
        params)}
    out = []
    for g in sorted(insp, key=str):
        w = waste.get(g)
        k = circularity.derive_kpis(insp[g]["n"], insp[g]["kg"],
                                    w["n"] if w else 0, w["kg"] if w else 0.0, spec)
        out.append({"group": g, **k})
    return out

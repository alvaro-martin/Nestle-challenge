"""Data helpers for the dashboard: load the DB into DataFrames, filter, aggregate.

KPI maths is NOT repeated here: it goes through circularity.derive_kpis().
"""
import os

import pandas as pd

from . import circularity, storage
from .config import Spec

DEFECT_ORDER = ["oversize", "oval", "dent", "scratch"]


def db_path() -> str:
    return os.environ.get("LIDINSPECT_DB", str(storage.DEFAULT_DB))


def load_data(path: str):
    """Return (inspections_df, waste_df). inspections include the sensor readings."""
    db = storage.connect(path)
    insp = pd.read_sql_query(
        "SELECT i.*, s.die_temp_c, s.press_force_kn, s.vibration_mm_s, s.line_speed_cpm"
        " FROM inspections i LEFT JOIN sensor_readings s ON s.inspection_id = i.id ORDER BY i.ts",
        db)
    waste = pd.read_sql_query("SELECT * FROM waste_records ORDER BY ts", db)
    db.close()
    for df in (insp, waste):
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    insp["rejected"] = ~insp["passed"].astype(bool)
    return insp, waste


def apply_filters(df, start=None, end=None, machines=None, shifts=None):
    m = pd.Series(True, index=df.index)
    if start is not None:
        m &= df["ts"] >= pd.Timestamp(start, tz="UTC")
    if end is not None:
        m &= df["ts"] < pd.Timestamp(end, tz="UTC") + pd.Timedelta(days=1)
    if machines:
        m &= df["machine_id"].isin(machines)
    if shifts:
        m &= df["shift"].isin(shifts)
    return df[m]


def kpis_from_df(insp: pd.DataFrame, spec: Spec) -> dict:
    rej = insp[insp["rejected"]]
    return circularity.derive_kpis(len(insp), float(insp["mass_kg"].sum()),
                                   len(rej), float(rej["mass_kg"].sum()), spec)


def reject_heatmap(insp: pd.DataFrame) -> pd.DataFrame:
    """Reject rate (%) machine x shift."""
    t = insp.groupby(["machine_id", "shift"])["rejected"].mean().mul(100).unstack()
    order = [s for s in ("morning", "afternoon", "night") if s in t.columns]
    return t[order].round(1)


def defect_counts(insp: pd.DataFrame, by: str) -> pd.DataFrame:
    """Rejected lid counts by `by` column and defect class."""
    r = insp[insp["rejected"]]
    return r.groupby([by, "defect_class"]).size().rename("lids").reset_index()


def reject_trend(insp: pd.DataFrame, freq="6h") -> pd.DataFrame:
    g = insp.set_index("ts").groupby([pd.Grouper(freq=freq), "machine_id"])["rejected"]
    return g.agg(["mean", "size"]).rename(columns={"mean": "reject_rate"}).reset_index() \
        .assign(reject_rate=lambda d: d["reject_rate"] * 100)


def sensor_trend(insp: pd.DataFrame, sensor: str, freq="6h") -> pd.DataFrame:
    d = insp.dropna(subset=[sensor]).set_index("ts")
    return d.groupby([pd.Grouper(freq=freq), "machine_id"])[sensor].mean().reset_index()


def spc_limits(insp: pd.DataFrame, col="diameter_mm"):
    """Centre line and +/- 3 sigma of the measured diameter in the selection."""
    mu, sd = insp[col].mean(), insp[col].std()
    return mu, mu - 3 * sd, mu + 3 * sd


def grouped_kpis(insp: pd.DataFrame, by: str, spec: Spec) -> pd.DataFrame:
    rows = [{by: k, **kpis_from_df(g, spec)} for k, g in insp.groupby(by)]
    return pd.DataFrame(rows)


def flow(k: dict, focus_rejected: bool = False) -> list:
    """(source, target, kg) links: inspected -> accepted/rejected -> recovered/uncollected ->
    recycled/melt loss. focus_rejected drops the (much larger) accepted branch for legibility."""
    acc = k["kg_inspected"] - k["kg_rejected"]
    head = [] if focus_rejected else [("Inspected", "Accepted", acc), ("Inspected", "Rejected", k["kg_rejected"])]
    return head + [
            ("Rejected", "Recovered", k["kg_recovered"]),
            ("Rejected", "Not collected", k["kg_rejected"] - k["kg_recovered"]),
            ("Recovered", "Recycled", k["kg_recycled"]),
            ("Recovered", "Melt loss", k["kg_recovered"] - k["kg_recycled"])]

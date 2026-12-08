"""Deterministic analysis tools. Plain functions: (ctx, **args) -> JSON-serialisable result.

Every number the agent reports (rules or LLM) comes from these functions.
"""
import math
import re
import sqlite3

import numpy as np
import pandas as pd

from .. import analytics
from .context import Context

SENSORS = ["die_temp_c", "press_force_kn", "vibration_mm_s", "line_speed_cpm"]
DIMS = {"machine": ["machine_id"], "shift": ["shift"], "coil": ["coil_batch"],
        "machine_shift": ["machine_id", "shift"]}


def _label(key, cols):
    return " ".join(str(k) for k in (key if isinstance(key, tuple) else (key,)))


def _group_stats(df, cols, key, sub):
    rej = sub[sub["rejected"]]
    mix = rej["defect_class"].value_counts()
    return {"group": _label(key, cols), "n": int(len(sub)), "rejected": int(len(rej)),
            "reject_rate": float(len(rej) / len(sub)) if len(sub) else 0.0,
            "top_defect": mix.index[0] if len(mix) else None,
            "defect_mix": {k: int(v) for k, v in mix.items()}}


def rate_by(ctx: Context, dimension: str, hours: float = None) -> list:
    """Reject rate per machine | shift | coil | machine_shift in the window, worst first."""
    df, _, h = ctx.window(hours)
    cols = DIMS[dimension]
    rows = [_group_stats(df, cols, k, g) for k, g in df.groupby(cols if len(cols) > 1 else cols[0])]
    rows.sort(key=lambda r: -r["reject_rate"])
    ctx.log("rate_by", {"dimension": dimension, "hours": h},
            f"worst: {rows[0]['group']} {rows[0]['reject_rate']:.1%}" if rows else "no data")
    return rows


def _z_test(k1, n1, k2, n2):
    if n1 == 0 or n2 == 0:
        return 0.0
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return (k1 / n1 - k2 / n2) / se if se > 0 else 0.0


def top_offenders(ctx: Context, hours: float = None) -> list:
    """Groups (machine, shift, coil, machine x shift) that are significantly worse than the rest.

    Two tests per group (two-proportion z vs the rest of the line): the overall reject rate and
    the rate of each single defect class (a coil causing only scratches is diluted in the overall
    rate). The stronger one is reported as the 'basis'.
    """
    df, _, h = ctx.window(hours)
    cfg, out = ctx.cfg, []
    classes = analytics.DEFECT_ORDER
    for dim, cols in DIMS.items():
        for key, sub in df.groupby(cols if len(cols) > 1 else cols[0]):
            if len(sub) < cfg["min_lids_per_group"]:
                continue
            rest = df.drop(sub.index)
            s = _group_stats(df, cols, key, sub)
            tests = [("reject rate", s["rejected"], int((rest["rejected"]).sum()))]
            tests += [(f"{c} rate", int((sub["defect_class"] == c).sum()),
                       int((rest["defect_class"] == c).sum())) for c in classes]
            best = None
            class_z = {c: _z_test(k1, s["n"], k2, len(rest)) for c, (_, k1, k2) in zip(classes, tests[1:])}
            driver = max(class_z, key=class_z.get)
            for basis, k1, k2 in tests:
                p2 = k2 / len(rest) if len(rest) else 0.0
                z = _z_test(k1, s["n"], k2, len(rest))
                lift = (k1 / s["n"]) / p2 if p2 > 0 else float("inf")
                if k1 >= 5 and z >= cfg["z_threshold"] and lift >= cfg["lift_threshold"]:
                    if best is None or z > best[1]:
                        best = (basis, z, lift, p2, k1)
            if best:
                basis, z, lift, p2, k1 = best
                excess = max(0.0, k1 - p2 * s["n"])
                mean_kg = float(sub[sub["rejected"]]["mass_kg"].mean()) if s["rejected"] else 0.0
                attrs = dict(zip(cols, key if isinstance(key, tuple) else (key,)))
                out.append({**s, "dimension": dim, "attrs": attrs, "basis": basis, "z": float(z),
                            "lift": float(lift) if lift != float("inf") else None,
                            "driver_defect": driver, "basis_rate": float(k1 / s["n"]), "rest_rate_basis": float(p2),
                            "rest_reject_rate": float(rest["rejected"].mean()) if len(rest) else 0.0,
                            "excess_rejects": float(excess), "excess_kg": float(excess * mean_kg),
                            "excess_co2e_kg": float(excess * mean_kg * ctx.spec.ef_primary)})
    out.sort(key=lambda r: -r["z"])
    ctx.log("top_offenders", {"hours": h}, f"{len(out)} flagged" + (f", top: {out[0]['group']} (z={out[0]['z']:.1f})" if out else ""))
    return out


def sensor_defect_correlation(ctx: Context, machine: str = None, shift: str = None,
                              hours: float = None) -> dict:
    """Sensor means in a slice (machine/shift) vs the rest of the line, with effect size (Cohen d),
    plus sensor means of defective vs good lids inside the slice."""
    df, _, h = ctx.window(hours)
    mask = pd.Series(True, index=df.index)
    if machine:
        mask &= df["machine_id"] == machine
    if shift:
        mask &= df["shift"] == shift
    sl, rest = df[mask], df[~mask]
    rows = []
    for s in SENSORS:
        a, b = sl[s].dropna(), rest[s].dropna()
        if len(a) < 5 or len(b) < 5:
            continue
        sd = math.sqrt((a.var() + b.var()) / 2) or 1.0
        rows.append({"sensor": s, "mean_slice": float(a.mean()), "mean_rest": float(b.mean()),
                     "effect_d": float((a.mean() - b.mean()) / sd)})
    rows.sort(key=lambda r: -abs(r["effect_d"]))
    by_class = []
    good = sl[~sl["rejected"]]
    for cls, g in sl[sl["rejected"]].groupby("defect_class"):
        if len(g) >= 3 and len(good) >= 3:
            by_class.append({"defect_class": cls, "n": int(len(g)),
                             **{f"{s}_defective": float(g[s].mean()) for s in SENSORS},
                             **{f"{s}_good": float(good[s].mean()) for s in SENSORS}})
    res = {"machine": machine, "shift": shift, "n_slice": int(len(sl)), "sensors": rows,
           "by_defect_class": by_class}
    ctx.log("sensor_defect_correlation", {"machine": machine, "shift": shift, "hours": h},
            ", ".join(f"{r['sensor']} d={r['effect_d']:+.1f}" for r in rows[:2]) or "no data")
    return res


def sensor_drift(ctx: Context, machine: str = None) -> list:
    """Trend of each sensor per machine over the lookback window, after removing shift effects
    (so the normal night-vs-day difference is not mistaken for drift). Flags |t| and size of change."""
    insp = ctx.data()
    df, _, h = ctx.window(ctx.cfg["drift_lookback_hours"], insp)
    cfg, out = ctx.cfg, []
    for m, g in df.groupby("machine_id"):
        if machine and m != machine:
            continue
        t = (g["ts"] - g["ts"].min()).dt.total_seconds().to_numpy() / 3600
        if len(g) < 3 * cfg["min_lids_per_group"] or t.max() < 6:
            continue
        third = len(g) // 3
        first, last = g.iloc[:third], g.iloc[-third:]
        rises = [(c, float((first["defect_class"] == c).mean()), float((last["defect_class"] == c).mean()))
                 for c in analytics.DEFECT_ORDER]
        c_best = max(rises, key=lambda r: r[2] - r[1])
        class_rise = ({"defect_class": c_best[0], "first": c_best[1], "last": c_best[2]}
                      if c_best[2] - c_best[1] > 0.01 else None)
        for s in SENSORS:
            y = g[s].to_numpy(dtype=float)
            ok = ~np.isnan(y)
            if ok.sum() < 3 * cfg["min_lids_per_group"]:
                continue
            dummies = pd.get_dummies(g["shift"], drop_first=True).to_numpy(dtype=float)
            X = np.column_stack([np.ones(len(g)), dummies, t])[ok]
            beta, *_ = np.linalg.lstsq(X, y[ok], rcond=None)
            resid = y[ok] - X @ beta
            dof = max(len(resid) - X.shape[1], 1)
            sd = math.sqrt((resid ** 2).sum() / dof)
            cov = sd ** 2 * np.linalg.pinv(X.T @ X)
            slope, se = float(beta[-1]), math.sqrt(max(cov[-1, -1], 1e-18))
            change = slope * float(t.max())
            tstat = slope / se
            flagged = abs(tstat) >= cfg["drift_t_threshold"] and abs(change) >= cfg["drift_sigma_threshold"] * sd
            out.append({"machine": m, "sensor": s, "slope_per_hour": slope,
                        "change_over_window": float(change), "t_stat": float(tstat),
                        "change_in_sigma": float(change / sd) if sd else 0.0,
                        "window_hours": float(t.max()), "flagged": bool(flagged),
                        "class_rise": class_rise,
                        "reject_rate_first_third": float(first["rejected"].mean()),
                        "reject_rate_last_third": float(last["rejected"].mean())})
    out.sort(key=lambda r: -abs(r["t_stat"]))
    fl = [r for r in out if r["flagged"]]
    ctx.log("sensor_drift", {"machine": machine}, ", ".join(f"{r['machine']} {r['sensor']} {r['change_over_window']:+.1f}" for r in fl) or "no drift")
    return out


def circularity_kpis(ctx: Context, hours: float = None, machine: str = None, shift: str = None) -> dict:
    """Mass/recovery/CO2e KPIs for the window (optionally one machine/shift)."""
    df, _, h = ctx.window(hours)
    if machine:
        df = df[df["machine_id"] == machine]
    if shift:
        df = df[df["shift"] == shift]
    k = analytics.kpis_from_df(df, ctx.spec) if len(df) else {}
    ctx.log("circularity_kpis", {"hours": h, "machine": machine, "shift": shift},
            f"{k.get('kg_rejected', 0):.4f} kg rejected" if k else "no data")
    return k


def machine_shift_status(ctx: Context, machine: str = None, shift: str = None, hours: float = None) -> dict:
    """Status snapshot of a machine and/or shift slice versus the rest of the line.

    Lids, rejects, reject rate and defect mix of the slice and of the rest, sensor means vs the rest
    (sensor_defect_correlation), the worst coil lots inside the slice, and a verdict using the agent
    thresholds: alert = the slice is a statistically significant offender AND its reject rate is above
    reject_rate_threshold; watch = significant offender, or rate above the threshold, or flagged sensor
    drift on the machine, or a sensor effect >= effect_threshold; otherwise normal.
    """
    df, _, h = ctx.window(hours)
    machines, shifts = sorted(df["machine_id"].dropna().unique()), sorted(df["shift"].dropna().unique())
    if machine and machine not in machines:
        return {"error": f"unknown machine {machine!r}", "known_machines": machines}
    if shift and shift not in shifts:
        return {"error": f"unknown shift {shift!r}", "known_shifts": shifts}
    mask = pd.Series(True, index=df.index)
    if machine:
        mask &= df["machine_id"] == machine
    if shift:
        mask &= df["shift"] == shift
    sl, rest = df[mask], df[~mask]
    label = " ".join(x for x in (machine, shift) if x) or "whole line"
    if not len(sl):
        return {"slice": label, "hours": h, "n": 0, "verdict": "no data", "reasons": ["no lids in the window"]}

    def mix(d):
        return {c: int((d["defect_class"] == c).sum()) for c in analytics.DEFECT_ORDER if (d["defect_class"] == c).any()}

    def rate_mix(d):
        return {c: float(n / len(d)) for c, n in mix(d).items()} if len(d) else {}

    corr = sensor_defect_correlation(ctx, machine, shift, hours)
    coils = []
    for k, g in sl.groupby("coil_batch"):
        if len(g) >= 5:
            coils.append({"coil": str(k), "n": int(len(g)), "rejected": int(g["rejected"].sum()),
                          "reject_rate": float(g["rejected"].mean())})
    coils.sort(key=lambda r: (-r["reject_rate"], -r["n"]))
    rate = float(sl["rejected"].mean())
    cfg, reasons, level = ctx.cfg, [], 0
    off = next((o for o in top_offenders(ctx, hours) if o["group"] == label), None)
    if off:
        level = 2 if rate > cfg["reject_rate_threshold"] else 1
        reasons.append(f"significantly worse than the rest of the line on {off['basis']} (z={off['z']:.1f})")
    elif rate > cfg["reject_rate_threshold"]:
        level = max(level, 1)
        reasons.append(f"reject rate {rate:.1%} above the {cfg['reject_rate_threshold']:.0%} threshold")
    drifts = [d for d in sensor_drift(ctx, machine) if d["flagged"]] if machine else \
        [d for d in sensor_drift(ctx) if d["flagged"]]
    for d in drifts:
        level = max(level, 1)
        reasons.append(f"{d['machine']} {d['sensor']} drifting {d['change_over_window']:+.1f} over {d['window_hours']:.0f} h")
    strong = [r for r in corr["sensors"] if abs(r["effect_d"]) >= cfg["effect_threshold"]]
    for r in strong:
        level = max(level, 1)
        reasons.append(f"{r['sensor']} differs from the rest of the line (effect {r['effect_d']:+.1f}σ)")
    if not reasons:
        reasons.append("no threshold breached")
    verdict = ["normal", "watch", "alert"][level]
    ctx.log("machine_shift_status", {"machine": machine, "shift": shift, "hours": h}, f"{label}: {verdict}")
    return {"slice": label, "machine": machine, "shift": shift, "hours": h, "n": int(len(sl)),
            "rejected": int(sl["rejected"].sum()), "reject_rate": rate, "defect_mix": mix(sl),
            "defect_rate_mix": rate_mix(sl), "rest_n": int(len(rest)),
            "rest_reject_rate": float(rest["rejected"].mean()) if len(rest) else None,
            "rest_defect_rate_mix": rate_mix(rest), "sensors": corr["sensors"], "top_coils": coils[:3],
            "verdict": verdict, "reasons": reasons, "threshold": cfg["reject_rate_threshold"]}


_FORBIDDEN = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum)\b", re.I)


def run_sql(ctx: Context, query: str, limit: int = None) -> dict:
    """Read-only ad-hoc SQL. Only a single SELECT/WITH statement is accepted; the connection is
    opened read-only and results are capped."""
    limit = min(limit or ctx.cfg["sql_row_limit"], ctx.cfg["sql_row_limit"])
    q = query.strip().rstrip(";").strip()
    if ";" in q or not re.match(r"^(select|with)\b", q, re.I) or _FORBIDDEN.search(q):
        raise ValueError("only a single read-only SELECT statement is allowed")
    con = sqlite3.connect(f"file:{ctx.db_path}?mode=ro", uri=True)
    try:
        con.execute("PRAGMA query_only = ON")
        cur = con.execute(f"SELECT * FROM ({q}) LIMIT {int(limit)}")
        cols = [c[0] for c in cur.description]
        rows = [list(r) for r in cur.fetchall()]
    finally:
        con.close()
    ctx.log("run_sql", {"query": q}, f"{len(rows)} rows")
    return {"columns": cols, "rows": rows, "row_limit": limit}


def check_alerts(ctx: Context) -> list:
    """Cheap threshold check: line reject rate, significant offenders, flagged sensor drift.
    No LLM involved, safe to call from the MQTT subscriber."""
    df, _, h = ctx.window()
    alerts = []
    if len(df) >= ctx.cfg["min_lids_per_group"]:
        rate = float(df["rejected"].mean())
        if rate > ctx.cfg["reject_rate_threshold"]:
            alerts.append({"type": "line_reject_rate", "severity": "warning", "value": rate,
                           "message": f"Line reject rate {rate:.1%} over the last {h:g} h exceeds "
                                      f"{ctx.cfg['reject_rate_threshold']:.0%}"})
    for o in top_offenders(ctx):
        if o["reject_rate"] > ctx.cfg["reject_rate_threshold"]:
            alerts.append({"type": "group_reject_rate", "severity": "warning", "group": o["group"],
                           "value": o["reject_rate"],
                           "message": f"{o['group']}: reject rate {o['reject_rate']:.1%} vs "
                                      f"{o['rest_reject_rate']:.1%} elsewhere (z={o['z']:.1f})"})
    for d in sensor_drift(ctx):
        if d["flagged"]:
            alerts.append({"type": "sensor_drift", "severity": "warning", "group": d["machine"],
                           "message": f"{d['machine']} {d['sensor']} drifting {d['change_over_window']:+.1f} "
                                      f"over {d['window_hours']:.0f} h (t={d['t_stat']:.1f})"})
    return alerts

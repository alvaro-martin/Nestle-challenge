"""Rules path: investigate -> recommend -> templated report, and keyword Q&A.

Everything here is deterministic and uses only tool outputs, so it is also the source of truth
for the LLM path (the LLM only rewrites this evidence).
"""
from . import tools as T
from .context import Context

LEVELS = ["low", "medium", "high"]
SENSOR_NAMES = {"die_temp_c": "die temperature", "press_force_kn": "press force",
                "vibration_mm_s": "vibration", "line_speed_cpm": "line speed"}
SENSOR_UNITS = {"die_temp_c": "°C", "press_force_kn": "kN", "vibration_mm_s": "mm/s", "line_speed_cpm": "lids/min"}


def investigate(ctx: Context) -> dict:
    """Gather evidence with the tools. Returns a JSON-serialisable dict."""
    df, end, hours = ctx.window()
    kpis = T.circularity_kpis(ctx)
    offenders = T.top_offenders(ctx)
    drift_all = T.sensor_drift(ctx)
    drift = [d for d in drift_all if d["flagged"]]

    # one primary cause per defect class (highest z); the rest are listed as overlapping groups
    causes, seen = [], {}
    for o in offenders:
        cls = o["driver_defect"]  # defect class with the strongest excess in this group
        if cls in seen:
            seen[cls]["secondary"].append(o["group"])
            continue
        sensors = []
        a = o["attrs"]
        if o["dimension"] != "coil":
            corr = T.sensor_defect_correlation(ctx, a.get("machine_id"), a.get("shift"))
            sensors = [r for r in corr["sensors"] if abs(r["effect_d"]) >= ctx.cfg["effect_threshold"]]
        level = 2 if o["z"] >= 5 else 1 if o["z"] >= 3.5 else 0
        if sensors and level == 1:
            level = 2
        cause = {"defect_class": cls, "primary": o, "sensors": sensors, "secondary": [],
                 "confidence": LEVELS[level]}
        seen[cls] = cause
        causes.append(cause)

    focus = None
    if ctx.machine or ctx.shift:
        fdf = df
        if ctx.machine:
            fdf = fdf[fdf["machine_id"] == ctx.machine]
        if ctx.shift:
            fdf = fdf[fdf["shift"] == ctx.shift]
        focus = {"machine": ctx.machine, "shift": ctx.shift, "n": int(len(fdf)),
                 "rejected": int(fdf["rejected"].sum()),
                 "reject_rate": float(fdf["rejected"].mean()) if len(fdf) else 0.0,
                 "mix": {k: int(v) for k, v in fdf[fdf["rejected"]]["defect_class"].value_counts().items()},
                 "correlation": T.sensor_defect_correlation(ctx, ctx.machine, ctx.shift)}
    return {"as_of": end.isoformat(), "window_hours": hours,
            "line": {"n": int(len(df)), "rejected": int(df["rejected"].sum()),
                     "reject_rate": float(df["rejected"].mean()) if len(df) else 0.0},
            "kpis": kpis, "alerts": T.check_alerts(ctx), "offenders": offenders, "causes": causes,
            "drift": drift, "focus": focus,
            "excess": {"rejects": sum(c["primary"]["excess_rejects"] for c in causes),
                       "kg": sum(c["primary"]["excess_kg"] for c in causes),
                       "co2e_kg": sum(c["primary"]["excess_co2e_kg"] for c in causes)}}


def recommend(ctx: Context, ev: dict) -> list:
    """Corrective actions from the playbook (config/agent.yaml), ordered by priority."""
    pb, recs = ctx.cfg["playbook"], []
    for c in ev["causes"]:
        o = c["primary"]
        a = o["attrs"]
        machine = a.get("machine_id") or "the affected machine"
        if o["dimension"] == "coil":
            recs.append({"action": pb["coil"].format(coil=a["coil_batch"]),
                         "reason": f"{o['group']} {o['basis']} {_pct(o['basis_rate'])} "
                                   f"vs {_pct(o['rest_rate_basis'])} elsewhere (z={o['z']:.1f}); no sensor explanation, "
                                   "which points to material",
                         "confidence": c["confidence"]})
            continue
        for s in c["sensors"]:
            side = "high" if s["effect_d"] > 0 else "low"
            txt = pb["sensors"].get(s["sensor"], {}).get(side)
            if txt:
                recs.append({"action": txt.format(machine=machine),
                             "reason": f"{SENSOR_NAMES[s['sensor']]} {s['mean_slice']:.1f} {SENSOR_UNITS[s['sensor']]} "
                                       f"vs {s['mean_rest']:.1f} elsewhere (effect {s['effect_d']:+.1f}σ) in {o['group']}",
                             "confidence": c["confidence"]})
        recs.append({"action": f"{pb['defects'][c['defect_class']]} on {machine}",
                     "reason": f"{o['group']} {o['basis']} is {_pct(o['basis_rate'])} "
                               f"vs {_pct(o['rest_rate_basis'])} elsewhere (z={o['z']:.1f})",
                     "confidence": c["confidence"]})
    for d in ev["drift"]:
        side = "high" if d["change_over_window"] > 0 else "low"
        txt = ctx.cfg["playbook"]["sensors"].get(d["sensor"], {}).get(side, "Inspect {machine}").format(machine=d["machine"])
        recs.append({"action": txt,
                     "reason": f"{d['machine']} {SENSOR_NAMES[d['sensor']]} drifted {d['change_over_window']:+.1f} "
                               f"{SENSOR_UNITS[d['sensor']]} over {d['window_hours']:.0f} h (t={d['t_stat']:.1f}); "
                               + _rise_text(d),
                     "confidence": "high" if abs(d["t_stat"]) >= 6 else "medium", "preventive": True})
    return _finalise(recs)


def _rise_text(d):
    r = d["class_rise"]
    return (f"{r['defect_class']} rate {_pct(r['first'])} → {_pct(r['last'])}" if r
            else "no defect class is rising yet (early warning)")


def _finalise(recs):
    """Merge duplicate actions (keep the reasons), order by confidence, number them."""
    merged = {}
    for r in recs:
        m = merged.get(r["action"])
        if m is None:
            merged[r["action"]] = dict(r)
        else:
            m["reason"] += ". Also: " + r["reason"]
            if LEVELS.index(r["confidence"]) > LEVELS.index(m["confidence"]):
                m["confidence"] = r["confidence"]
            m["preventive"] = m.get("preventive") or r.get("preventive")
    out = sorted(merged.values(), key=lambda r: -LEVELS.index(r["confidence"]))
    for i, r in enumerate(out, 1):
        r["priority"] = i
        r.setdefault("preventive", False)
    return out


def _pct(x):
    return f"{x * 100:.1f}%"


def render_report(ev: dict, recs: list, mode: str = "rules", note: str = "") -> str:
    """Templated markdown shift report. Every figure comes from `ev` / `recs`."""
    L, k, ln = [], ev["kpis"], ev["line"]
    scope = ev.get("focus")
    L += ["# Shift report: Smart Circular Quality Inspection", "",
          f"> **Mode: {mode}**" + (" (no LLM, deterministic text from tool outputs)" if mode == "rules" else " (LLM-written text, numbers verified against tool outputs)")
          + ". All line and sensor data is simulated; emission and spec values are assumptions."
          + (f" {note}" if note else ""), "",
          f"**As of:** {ev['as_of'][:16].replace('T', ' ')} UTC · **Window:** last {ev['window_hours']:g} h", ""]
    L += ["## 1. Summary", ""]
    top = ev["causes"][0] if ev["causes"] else None
    L.append(f"{ln['n']} lids were inspected and {ln['rejected']} rejected ({_pct(ln['reject_rate'])}). "
             + (f"The strongest hot spot is **{top['primary']['group']}** with {top['primary']['basis']} "
                f"{_pct(top['primary']['basis_rate'])} "
                f"vs {_pct(top['primary']['rest_rate_basis'])} elsewhere (z={top['primary']['z']:.1f})."
                if top else "No group is significantly worse than the rest of the line."))
    if ev["drift"]:
        L.append("Sensor drift detected: " + "; ".join(
            f"{d['machine']} {SENSOR_NAMES[d['sensor']]} {d['change_over_window']:+.1f} {SENSOR_UNITS[d['sensor']]}" for d in ev["drift"]) + ".")
    L += ["", "## 2. Key numbers", "", "| Metric | Value |", "|---|---|",
          f"| Lids inspected | {ln['n']} |", f"| Lids rejected | {ln['rejected']} ({_pct(ln['reject_rate'])}) |"]
    if k:
        L += [f"| Metal inspected / rejected | {k['kg_inspected']:.3f} kg / {k['kg_rejected']:.3f} kg |",
              f"| Recovered / recycled | {k['kg_recovered']:.3f} kg / {k['kg_recycled']:.3f} kg (recovery rate {_pct(k['recovery_rate'])}) |",
              f"| CO2e of rejected metal | {k['co2e_wasted_kg']:.3f} kg |",
              f"| CO2e avoided by recycling | {k['co2e_avoided_kg']:.3f} kg |"]
    L += ["", "## 3. Evidence", ""]
    if ev["offenders"]:
        L += ["**Groups significantly worse than the rest of the line**", "",
              "| Group | Lids | Reject rate | Basis | Rate vs elsewhere | z |", "|---|---|---|---|---|---|"]
        for o in ev["offenders"]:
            L.append(f"| {o['group']} | {o['n']} | {_pct(o['reject_rate'])} | {o['basis']} | "
                     f"{_pct(o['basis_rate'])} vs {_pct(o['rest_rate_basis'])} | {o['z']:.1f} |")
        L.append("")
    for c in ev["causes"]:
        if c["sensors"]:
            L.append(f"**Sensor evidence for {c['primary']['group']}** (slice vs rest of line): " + "; ".join(
                f"{SENSOR_NAMES[s['sensor']]} {s['mean_slice']:.1f} vs {s['mean_rest']:.1f} {SENSOR_UNITS[s['sensor']]} "
                f"({s['effect_d']:+.1f}σ)" for s in c["sensors"]) + ".")
            L.append("")
    if ev["drift"]:
        L += ["**Sensor drift** (trend after removing shift effects)", "",
              "| Machine | Sensor | Change over window | t | Defect trend (first → last third) |", "|---|---|---|---|---|"]
        for d in ev["drift"]:
            L.append(f"| {d['machine']} | {SENSOR_NAMES[d['sensor']]} | {d['change_over_window']:+.1f} {SENSOR_UNITS[d['sensor']]} "
                     f"over {d['window_hours']:.0f} h | {d['t_stat']:.1f} | {_rise_text(d)} |")
        L.append("")
    if scope:
        L += [f"**Focus: {' '.join(x for x in (scope['machine'], scope['shift']) if x)}**: {scope['n']} lids, "
              f"{scope['rejected']} rejected ({_pct(scope['reject_rate'])}); mix: "
              + (", ".join(f"{c} {n}" for c, n in scope["mix"].items()) or "none"), ""]
    L += ["## 4. Probable causes", ""]
    if not ev["causes"] and not ev["drift"]:
        L.append("No statistically significant cause found in this window.")
    for c in ev["causes"]:
        o = c["primary"]
        sec = f" Overlapping groups also elevated: {', '.join(c['secondary'])}." if c["secondary"] else ""
        L.append(f"- **{c['defect_class'].capitalize()} defects: {o['group']}** (confidence **{c['confidence']}**).{sec}")
    for d in ev["drift"]:
        L.append(f"- **{d['machine']} {SENSOR_NAMES[d['sensor']]} drift** (t={d['t_stat']:.1f}), early warning before tolerance is reached.")
    L += ["", "## 5. Recommended actions", ""]
    for r in recs:
        tag = " [preventive]" if r["preventive"] else ""
        L.append(f"{r['priority']}. **{r['action']}**{tag}. {r['reason']}. (confidence {r['confidence']})")
    if not recs:
        L.append("No corrective action needed; keep monitoring.")
    L += ["", "## 6. Circularity and CO2e impact", ""]
    if k:
        L.append(f"Rejected metal in the window: {k['kg_rejected']:.3f} kg, of which {k['kg_recycled']:.3f} kg is expected to return "
                 f"as secondary aluminium, avoiding {k['co2e_avoided_kg']:.3f} kg CO2e versus primary production. ")
    e = ev["excess"]
    if e["rejects"]:
        L.append(f"**Modelled estimate:** the hot spots above account for about {e['rejects']:.0f} rejects beyond the rest-of-line "
                 f"rate, i.e. {e['kg']:.3f} kg of metal and {e['co2e_kg']:.3f} kg CO2e that fixing the causes would avoid. "
                 "This is a model, not a measurement.")
    return "\n".join(L) + "\n"


# ---- rules-mode Q&A ---------------------------------------------------------

_SHIFT_WORDS = {"morning": "morning", "manhã": "morning", "manha": "morning", "afternoon": "afternoon",
                "tarde": "afternoon", "night": "night", "noite": "night"}
_STATUS_WORDS = ("status", "how is", "how are", "how's", "state of", "condition", "health", "estado", "situação",
                 "situacao", "como está", "como esta")
_OTHER_INTENT = ("why", "cause", "drift", "trend", "recover", "recycl", "co2", "carbon", "emission", "waste",
                 "alumin", "coil", "sensor", "kg", "por que", "porque")


def parse_slice(q: str):
    """(machine, shift, unknown_machine) from a question. Machine ids look like M1; shifts may be English or Portuguese."""
    import re
    machine = unknown = None
    m = re.search(r"\bm\s?-?(\d+)\b", q)
    if m:
        machine = f"M{int(m.group(1))}"
    shift = next((v for w, v in _SHIFT_WORDS.items() if re.search(rf"(?<!\w){w}(?!\w)", q)), None)
    return machine, shift


def render_status(st: dict) -> str:
    if st.get("error"):
        known = st.get("known_machines") or st.get("known_shifts")
        return f"{st['error'][0].upper()}{st['error'][1:]}. Known: {', '.join(known)}."
    if not st["n"]:
        return f"No lids for {st['slice']} in the window."
    mix = ", ".join(f"{c} {n}" for c, n in st["defect_mix"].items()) or "no defects"
    rest_mix = ", ".join(f"{c} {_pct(r)}" for c, r in st["rest_defect_rate_mix"].items()) or "none"
    L = [f"**Status of {st['slice']}: {st['verdict'].upper()}** (last {st['hours']:g} h)", "",
         f"- Lids inspected: {st['n']}; rejected {st['rejected']} ({_pct(st['reject_rate'])}), "
         + (f"rest of the line {_pct(st['rest_reject_rate'])} ({st['rest_n']} lids)" if st["rest_n"] else "no other lids to compare")
         + f"; alert threshold {_pct(st['threshold'])}.",
         f"- Defect mix of the slice: {mix}. Rest of the line (share of lids): {rest_mix}."]
    if st["sensors"]:
        L.append("- Sensors, slice vs rest of the line: " + "; ".join(
            f"{SENSOR_NAMES[s['sensor']]} {s['mean_slice']:.1f} vs {s['mean_rest']:.1f} {SENSOR_UNITS[s['sensor']]} ({s['effect_d']:+.1f}σ)"
            for s in st["sensors"]) + ".")
    if st["top_coils"]:
        L.append("- Top coil lots in this slice: " + "; ".join(
            f"{c['coil']} {_pct(c['reject_rate'])} ({c['rejected']}/{c['n']})" for c in st["top_coils"]) + ".")
    L.append("- Verdict basis: " + "; ".join(st["reasons"]) + ".")
    return "\n".join(L)


def answer_rules(ctx: Context, question: str) -> str:
    """Keyword intents mapped to tools. Labelled as rules mode."""
    q = question.lower()
    head = "*Rules mode (keyword intents, no LLM)*\n\n"
    machine, shift = parse_slice(q)
    has_status_word = any(w in q for w in _STATUS_WORDS)
    if has_status_word or ((machine or shift) and not any(w in q for w in _OTHER_INTENT)):
        if machine or shift:
            return head + render_status(T.machine_shift_status(ctx, machine, shift))
        alerts = T.check_alerts(ctx)
        df, _, h = ctx.window()
        return head + (f"Line status (last {h:g} h): {len(df)} lids, {_pct(df['rejected'].mean())} rejected. "
                       + (f"{len(alerts)} alert(s): " + "; ".join(a["message"] for a in alerts) + "."
                          if alerts else "No threshold breached."))
    if any(w in q for w in ("recover", "recycl", "kg", "alumin", "co2", "carbon", "emission", "waste")):
        k = T.circularity_kpis(ctx)
        if not k:
            return head + "No data in the window."
        return head + (f"In the last {ctx.hours or ctx.cfg['window_hours']:g} h: {k['kg_rejected']:.3f} kg rejected, "
                       f"{k['kg_recovered']:.3f} kg recovered, {k['kg_recycled']:.3f} kg recycled "
                       f"(recovery rate {_pct(k['recovery_rate'])}). CO2e of rejected metal {k['co2e_wasted_kg']:.3f} kg; "
                       f"avoided by recycling {k['co2e_avoided_kg']:.3f} kg.")
    if any(w in q for w in ("drift", "trend", "sensor", "temperature", "press", "vibration")):
        d = [x for x in T.sensor_drift(ctx) if x["flagged"]]
        if not d:
            return head + "No sensor is drifting beyond the thresholds."
        return head + "Sensor drift flagged: " + "; ".join(
            f"{x['machine']} {SENSOR_NAMES[x['sensor']]} {x['change_over_window']:+.1f} {SENSOR_UNITS[x['sensor']]} "
            f"over {x['window_hours']:.0f} h (t={x['t_stat']:.1f})" for x in d) + "."
    if "coil" in q:
        rows = T.rate_by(ctx, "coil")
        return head + "Reject rate by coil lot: " + "; ".join(f"{r['group']} {_pct(r['reject_rate'])} (n={r['n']}, top defect {r['top_defect']})" for r in rows) + "."
    for dim in ("machine", "shift"):
        if dim in q and not any(w in q for w in ("why", "cause")):
            rows = T.rate_by(ctx, dim)
            return head + f"Reject rate by {dim}: " + "; ".join(f"{r['group']} {_pct(r['reject_rate'])} (n={r['n']})" for r in rows) + "."
    if any(w in q for w in ("why", "cause", "reject", "defect", "worst", "problem", "offender")):
        ev = investigate(ctx)
        if not ev["causes"]:
            return head + "No group is significantly worse than the rest of the line."
        c = ev["causes"][0]
        o = c["primary"]
        txt = (f"The strongest hot spot is {o['group']}: {o['basis']} "
               f"{_pct(o['basis_rate'])} vs {_pct(o['rest_rate_basis'])} elsewhere (z={o['z']:.1f}, confidence {c['confidence']}).")
        if c["sensors"]:
            txt += " Sensor evidence: " + "; ".join(
                f"{SENSOR_NAMES[s['sensor']]} {s['mean_slice']:.1f} vs {s['mean_rest']:.1f} {SENSOR_UNITS[s['sensor']]}" for s in c["sensors"]) + "."
        return head + txt
    return head + ("I can answer in rules mode about: reject rates by machine/shift/coil, root causes (\"why\"), "
                   "sensor drift, kg recovered/recycled/CO2e, and the status of a machine/shift (e.g. \"status of M1 at morning\"). Set an API key for free-form questions.")

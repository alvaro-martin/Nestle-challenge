"""Streamlit dashboard: Smart Circular Quality Inspection.

Run: streamlit run src/lidinspect/dashboard.py     (DB path: env LIDINSPECT_DB)
Tabs: Inspect a lid | Quality | Circularity.
"""
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from lidinspect import analytics, circularity, storage
from lidinspect.config import load_spec
from lidinspect.generator import render
from lidinspect.quality import inspect, locate
from lidinspect.simulator import load_config

ROOT = Path(__file__).resolve().parents[2]
SAMPLES = ROOT / "data" / "samples"
SPEC = load_spec()
# Okabe-Ito colour-blind-safe palette, one colour per defect class
COLORS = {"oversize": "#E69F00", "oval": "#56B4E9", "dent": "#CC79A7", "scratch": "#009E73"}
SENSORS = {"die_temp_c": "Die temperature (°C)", "press_force_kn": "Press force (kN)",
           "vibration_mm_s": "Vibration (mm/s)", "line_speed_cpm": "Line speed (lids/min)"}

st.set_page_config(page_title="Smart Circular Quality Inspection", layout="wide", page_icon="♻️")


@st.cache_data(show_spinner=False)
def cached_load(path: str, mtime: float):
    return analytics.load_data(path)


def annotate(img, result) -> np.ndarray:
    """Overlay: detected contour, fitted ellipse and the measurements, RGB for display."""
    out = img.copy()
    c, ell = locate(img)
    col = (0, 170, 0) if result.passed else (0, 0, 220)
    cv2.drawContours(out, [c], -1, col, 3)
    cv2.ellipse(out, ell, (255, 200, 0), 2)
    m = result.measurement
    for i, t in enumerate([f"diameter {m.mean_diameter_mm:.2f} mm", f"ovality {m.ovality_mm:.2f} mm",
                           f"dent depth {m.dent_depth_mm:.2f} mm"]):
        cv2.putText(out, t, (30, 60 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
        cv2.putText(out, t, (30, 60 + 50 * i), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2)
    return cv2.cvtColor(cv2.resize(out, (700, 700)), cv2.COLOR_BGR2RGB)


def spec_table(m) -> pd.DataFrame:
    from lidinspect.quality import SCRATCH_MIN_PIXELS
    nom, rows = SPEC.outer_diameter_mm, []

    def row(name, value, limit, ok):
        rows.append({"Check": name, "Measured": value, "Limit": limit, "Status": "✅ OK" if ok else "❌ OUT"})

    row("Diameter (mm)", f"{m.mean_diameter_mm:.3f}", f"{nom - SPEC.tol_diameter_mm:.2f} – {nom + SPEC.tol_diameter_mm:.2f}",
        abs(m.mean_diameter_mm - nom) <= SPEC.tol_diameter_mm)
    row("Ovality (mm)", f"{m.ovality_mm:.3f}", f"≤ {SPEC.tol_ovality_mm}", m.ovality_mm <= SPEC.tol_ovality_mm)
    row("Dent depth (mm)", f"{m.dent_depth_mm:.3f}", f"≤ {SPEC.tol_dent_depth_mm}", m.dent_depth_mm <= SPEC.tol_dent_depth_mm)
    row("Scratch pixels", f"{m.scratch_pixels}", f"≤ {SCRATCH_MIN_PIXELS}", m.scratch_pixels <= SCRATCH_MIN_PIXELS)
    return pd.DataFrame(rows)


def show_lid(key, name, img, meta):
    """One lid: image + verdict + measured vs spec | circularity output + save."""
    result = inspect(img, SPEC)
    uid = st.session_state.setdefault(f"uid_{key}", circularity.new_lid_uid())
    mass_g = circularity.lid_mass_kg(result.measurement.area_mm2, SPEC) * 1000
    ts = datetime.now(timezone.utc).isoformat()
    w = circularity.waste_record(result, SPEC, uid, meta, ts)
    st.subheader(name)
    left, right = st.columns(2)
    with left:
        st.image(annotate(img, result), caption="Green/red: detected contour · Yellow: fitted ellipse")
        if result.passed:
            st.success("PASS — within specification")
        else:
            st.error(f"FAIL — defect class: {result.primary_defect.upper()}"
                     + (f" (also: {', '.join(result.defects[1:])})" if len(result.defects) > 1 else ""))
        st.markdown("**Measured vs specification**")
        st.dataframe(spec_table(result.measurement), hide_index=True, width="stretch")
        st.caption(f"Area {result.measurement.area_mm2:.1f} mm² · scale {SPEC.pixels_per_mm} px/mm (fixed camera)")
    with right:
        st.markdown("**Circularity output**")
        c1, c2 = st.columns(2)
        c1.metric("Lid mass", f"{mass_g:.3f} g")
        route = "ship" if result.passed else circularity.route_for(result.primary_defect, SPEC)
        c2.markdown(f"Route\n\n### {route.replace('_', ' ').capitalize()}")
        if w:
            c1.metric("CO₂e of wasted metal", f"{w['co2e_wasted_kg'] * 1000:.1f} g")
            c2.metric("CO₂e avoided by recycling", f"{w['co2e_avoided_kg'] * 1000:.1f} g")
            st.markdown("**Traceability record**")
            st.json({"lid_uid": uid, "timestamp": ts, **meta, "defect_class": w["defect_class"],
                     "mass_kg": round(w["mass_kg"], 6), "route": w["route"]})
        else:
            st.info("Accepted lid: no waste record.")
        if st.button("💾 Save to database", key=f"save_{key}"):
            db = storage.connect(analytics.db_path())
            storage.record(db, result, SPEC, image=name, meta=meta, ts=ts, lid_uid=uid)
            db.close()
            cached_load.clear()
            st.success("Saved — it now appears in the Quality and Circularity tabs.")


def tab_inspect():
    st.markdown("Upload lid images, pick a sample, or generate a synthetic lid with a chosen defect.")
    with st.sidebar:
        st.subheader("Metadata for new inspections")
        cfg = load_config()
        meta = {"machine_id": st.selectbox("Machine (new lid)", cfg["machines"]),
                "shift": st.selectbox("Shift (new lid)", list(cfg["shifts"])),
                "lot_id": st.text_input("Lot (new lid)", f"LOT-{datetime.now():%Y%m%d}-DEMO"),
                "coil_batch": st.selectbox("Coil batch (new lid)", list(cfg["coil_batches"]))}
    src = st.radio("Source", ["Upload", "Sample image", "Generate synthetic"], horizontal=True)
    items = []
    if src == "Upload":
        for f in st.file_uploader("Lid images (PNG/JPG)", ["png", "jpg", "jpeg"], accept_multiple_files=True):
            img = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                st.warning(f"{f.name}: not a readable image")
                continue
            items.append((f"up_{f.file_id}", f.name, img))
        st.caption("Uploads are assumed to use the fixed camera scale of the spec "
                   f"({SPEC.pixels_per_mm} px/mm) and the same lid type.")
    elif src == "Sample image":
        names = sorted(p.name for p in SAMPLES.glob("*.png"))
        if names:
            n = st.selectbox("Sample", names)
            items.append((f"sample_{n}", n, cv2.imread(str(SAMPLES / n))))
        else:
            st.warning("No samples found. Run: python -m lidinspect.generator --out data/samples")
    else:
        c1, c2 = st.columns(2)
        label = c1.selectbox("Defect type", ["good", "oversize", "oval", "dent", "scratch"])
        seed = int(c2.number_input("Seed", 0, 9999, 1))
        img, _ = render(SPEC, label, np.random.default_rng(seed))
        items.append((f"gen_{label}_{seed}", f"synthetic_{label}_{seed}.png", img))
    for key, name, img in items:
        show_lid(key, name, img, meta)


def plot(fig, **kw):
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), **kw)
    st.plotly_chart(fig, width="stretch")


def tab_quality(insp):
    k = analytics.kpis_from_df(insp, SPEC)
    c = st.columns(4)
    c[0].metric("Lids inspected", f"{k['lids_inspected']:,}")
    c[1].metric("Reject rate", f"{k['reject_rate'] * 100:.1f}%")
    c[2].metric("Mean diameter", f"{insp['diameter_mm'].mean():.2f} mm")
    mix = insp[insp["rejected"]]["defect_class"].value_counts()
    c[3].metric("Top defect", mix.index[0] if len(mix) else "–")

    a, b = st.columns(2)
    with a:
        hm = analytics.reject_heatmap(insp)
        fig = px.imshow(hm, text_auto=".1f", aspect="auto", color_continuous_scale="OrRd",
                        labels=dict(color="Reject %", x="Shift", y="Machine"),
                        title="Reject rate (%) by machine × shift")
        plot(fig)
    with b:
        dm = insp[insp["rejected"]]["defect_class"].value_counts().reindex(analytics.DEFECT_ORDER).fillna(0)
        plot(px.bar(dm, color=dm.index, color_discrete_map=COLORS, title="Defect mix (rejected lids)",
                    labels=dict(value="lids", index="defect")), showlegend=False)
    a, b = st.columns(2)
    with a:
        d = analytics.defect_counts(insp, "coil_batch")
        plot(px.bar(d, x="coil_batch", y="lids", color="defect_class", color_discrete_map=COLORS,
                    title="Defects by coil lot"))
    with b:
        d = analytics.defect_counts(insp, "machine_id")
        plot(px.bar(d, x="machine_id", y="lids", color="defect_class", color_discrete_map=COLORS,
                    title="Defects by machine"))

    t = analytics.reject_trend(insp)
    plot(px.line(t, x="ts", y="reject_rate", color="machine_id", markers=True,
                 title="Reject rate (%) over time, 6-hour buckets", labels=dict(reject_rate="reject %", ts="")))

    st.markdown("#### Process sensors (simulated)")
    sensor = st.selectbox("Sensor", list(SENSORS), format_func=SENSORS.get)
    s = analytics.sensor_trend(insp, sensor)
    fig = px.line(s, x="ts", y=sensor, color="machine_id", title=f"{SENSORS[sensor]}, 6-hour mean per machine")
    sim = load_config()
    h = sim["sensors"][sensor]
    fig.add_hrect(y0=h["mean"] - 2 * h["sd"], y1=h["mean"] + 2 * h["sd"], fillcolor="grey", opacity=0.15,
                  line_width=0, annotation_text="healthy band (mean ± 2σ)")
    rule = next((r for r in sim["causal_rules"].values() if r["sensor"] == sensor), None)
    if rule:
        fig.add_hline(y=rule["threshold"], line_dash="dash", line_color="crimson",
                      annotation_text="alert threshold")
    plot(fig)

    st.markdown("#### Control chart: measured diameter")
    mu, lo, hi = analytics.spc_limits(insp)
    fig = px.scatter(insp, x="ts", y="diameter_mm", color="defect_class", opacity=0.6,
                     color_discrete_map={**COLORS, "good": "#999999"},
                     title="Diameter per lid with mean ± 3σ (solid) and spec limits (dashed)")
    for y, dash in ((mu, "solid"), (lo, "solid"), (hi, "solid")):
        fig.add_hline(y=y, line_dash=dash, line_color="black", line_width=1)
    nom, tol = SPEC.outer_diameter_mm, SPEC.tol_diameter_mm
    for y in (nom - tol, nom + tol):
        fig.add_hline(y=y, line_dash="dash", line_color="crimson")
    plot(fig)


def tab_circularity(insp, waste):
    k = analytics.kpis_from_df(insp, SPEC)
    c = st.columns(4)
    c[0].metric("kg inspected", f"{k['kg_inspected']:.3f}")
    c[1].metric("kg rejected", f"{k['kg_rejected']:.3f}")
    c[2].metric("kg recovered", f"{k['kg_recovered']:.3f}")
    c[3].metric("kg recycled", f"{k['kg_recycled']:.3f}")
    c = st.columns(4)
    c[0].metric("Recovery rate", f"{k['recovery_rate'] * 100:.1f}%")
    c[1].metric("CO₂e of waste (kg)", f"{k['co2e_wasted_kg']:.3f}")
    c[2].metric("CO₂e avoided by recycling (kg)", f"{k['co2e_avoided_kg']:.3f}")
    c[3].metric("Avoidable waste, MODELLED (kg)", f"{k['avoided_waste_kg_modelled']:.3f}",
                help=f"Model, not a measurement: {SPEC.early_detection_share:.0%} of rejected metal "
                     "would not be produced if inspection data triggered a corrective action early. "
                     f"Equivalent to {k['avoided_waste_co2e_kg_modelled']:.3f} kg CO₂e.")
    st.caption("Spec and emission values are assumptions, not Nestlé data. The avoidable-waste figure "
               "is a model driven by one assumption (early_detection_share).")

    focus = st.checkbox("Focus on rejected metal (hide the accepted branch)", value=True)
    links = analytics.flow(k, focus)
    labels = list(dict.fromkeys([x for s, t, _ in links for x in (s, t)]))
    fig = go.Figure(go.Sankey(
        node=dict(label=labels, pad=20),
        link=dict(source=[labels.index(s) for s, _, _ in links], target=[labels.index(t) for _, t, _ in links],
                  value=[max(v, 1e-9) for _, _, v in links])))
    fig.update_layout(title="Metal flow (kg): inspected → accepted / rejected → recovered → recycled")
    plot(fig, height=380)

    a, b = st.columns(2)
    rej = insp[insp["rejected"]]
    with a:
        d = rej.groupby("defect_class")["mass_kg"].sum().reindex(analytics.DEFECT_ORDER).fillna(0).reset_index()
        plot(px.bar(d, x="defect_class", y="mass_kg", color="defect_class", color_discrete_map=COLORS,
                    title="Rejected kg by defect class"), showlegend=False)
    with b:
        r = waste.groupby("route")["mass_kg"].sum().reset_index()
        plot(px.pie(r, names="route", values="mass_kg", title="Rejected kg by recovery route (remelt vs rework)"))
    a, b = st.columns(2)
    with a:
        g = rej.groupby("machine_id")["mass_kg"].sum().reset_index()
        plot(px.bar(g, x="machine_id", y="mass_kg", title="Rejected kg by machine"))
    with b:
        g = rej.groupby("shift")["mass_kg"].sum().reset_index()
        plot(px.bar(g, x="shift", y="mass_kg", title="Rejected kg by shift"))

    st.markdown("#### Traceability records")
    f = st.columns(3)
    lots = f[0].multiselect("Lot", sorted(waste["lot_id"].dropna().unique()))
    defs = f[1].multiselect("Defect class", analytics.DEFECT_ORDER)
    w = waste
    if lots:
        w = w[w["lot_id"].isin(lots)]
    if defs:
        w = w[w["defect_class"].isin(defs)]
    st.dataframe(w.drop(columns=["id", "inspection_id"]), hide_index=True, width="stretch")
    st.download_button("Download CSV", w.to_csv(index=False), "waste_records.csv", "text/csv")


def tab_agent(path):
    from lidinspect.agent import graph
    from lidinspect.agent.context import Context
    from lidinspect.agent.llm import get_llm, llm_settings

    llm = get_llm()
    if llm is None:
        st.warning("**Rules mode**: no LLM key configured (set `OPENAI_API_KEY` in the environment or a `.env` file). "
                   "Reports and answers are deterministic text built from the same tool outputs.")
    else:
        cfg = llm_settings()
        st.success(f"**LLM mode** ({cfg['provider']}: `{cfg['model']}`): the model writes the text; every number "
                   "is checked against tool outputs, otherwise the rules text is shown.")
    ctx_args = dict(db_path=path)
    c1, c2, c3 = st.columns([1, 1, 2])
    machine = c1.selectbox("Report focus: machine", ["(all)"] + load_config()["machines"])
    shift = c2.selectbox("Report focus: shift", ["(all)"] + list(load_config()["shifts"]))
    if c3.button("📝 Generate shift report"):
        ctx = Context(machine=None if machine == "(all)" else machine,
                      shift=None if shift == "(all)" else shift, **ctx_args)
        with st.spinner("Detect → investigate → recommend → report"):
            st.session_state["report"] = graph.run_report(ctx, llm if llm is not None else None, force=True)
    rep = st.session_state.get("report")
    if rep:
        st.caption(f"Mode: {rep['mode']}" + (f" · {rep['note']}" if rep["note"] else ""))
        st.markdown(rep["report"])
        st.download_button("Download report (markdown)", rep["report"], "shift_report.md", "text/markdown")
        with st.expander("Tools called (transparency)"):
            st.dataframe(pd.DataFrame([{"tool": t["tool"], "args": str(t["args"]), "result": t["result"]}
                                       for t in rep["trace"]]), hide_index=True, width="stretch")
    st.markdown("#### Ask the agent")
    st.caption("Try: *Why is M2 night rejecting so much?* · *How much aluminium did we recover?* · "
               "*Is any sensor drifting?*")
    hist = st.session_state.setdefault("chat", [])
    for m in hist:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("tools"):
                st.caption("Tools called: " + ", ".join(m["tools"]) + f" · mode: {m['mode']}")
    q = st.chat_input("Ask about quality, root causes, sensors or circularity")
    if q:
        hist.append({"role": "user", "content": q})
        res = graph.ask(Context(**ctx_args), q, llm if llm is not None else None)
        hist.append({"role": "assistant", "content": res["answer"], "mode": res["mode"],
                     "tools": [t["tool"] for t in graph.unique_trace(res["trace"])]})
        st.rerun()


def main():
    st.title("♻️ Smart Circular Quality Inspection")
    st.caption("Prevent defects first, then quantify and recover the unavoidable metal waste. "
               "POC: lids are synthetic and all line/sensor data is SIMULATED; spec and emission values "
               "are assumptions.")
    path = analytics.db_path()
    insp = waste = None
    if Path(path).exists():
        insp, waste = cached_load(path, Path(path).stat().st_mtime)
    has_data = insp is not None and len(insp) > 0

    with st.sidebar:
        st.header("Filters (dashboards)")
        if has_data:
            lo, hi = insp["ts"].min().date(), insp["ts"].max().date()
            rng = st.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
            start, end = (rng if len(rng) == 2 else (lo, hi))
            machines = st.multiselect("Machine", sorted(insp["machine_id"].dropna().unique()))
            shifts = st.multiselect("Shift", ["morning", "afternoon", "night"])
            fi = analytics.apply_filters(insp, start, end, machines, shifts)
            fw = analytics.apply_filters(waste, start, end, machines, shifts)
        st.caption(f"DB: `{path}`")

    t1, t2, t3, t4 = st.tabs(["Inspect a lid", "Quality", "Circularity", "AI Agent"])
    with t1:
        tab_inspect()
    with t4:
        if has_data:
            tab_agent(path)
        else:
            st.info("No data yet. Fill the database first (see the Quality tab for the command).")
    for tab, fn in ((t2, "q"), (t3, "c")):
        with tab:
            if not has_data:
                st.info("No data yet. Fill the database with demo data:\n\n"
                        "`python -m lidinspect.simulator --lids 1500 --seed 42 --span-hours 72`\n\n"
                        "or save inspections from the 'Inspect a lid' tab.")
            elif fi.empty:
                st.warning("No inspections match the filters.")
            elif fn == "q":
                tab_quality(fi)
            else:
                tab_circularity(fi, fw)


main()

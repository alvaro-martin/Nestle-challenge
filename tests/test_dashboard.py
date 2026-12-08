from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from lidinspect import analytics, storage
from lidinspect.config import load_spec
from lidinspect.quality import Measurement, Result

SPEC = load_spec()
APP = str(Path(__file__).resolve().parents[1] / "src" / "lidinspect" / "dashboard.py")
T0 = datetime(2026, 12, 1, 6, tzinfo=timezone.utc)


def result(defect):
    m = Measurement(54, 54, 54.0, 0.0, 2300.0, 0.0, 0)
    return Result(defect == "good", [] if defect == "good" else [defect], defect, m)


@pytest.fixture
def seeded_db(tmp_path):
    """24 lids: M1 all good; M2 night rejects 4 of 6 (oval); others reject none."""
    path = tmp_path / "t.db"
    db = storage.connect(path)
    i = 0
    for machine in ("M1", "M2"):
        for shift, hour in (("morning", 6), ("night", 22)):
            for j in range(6):
                bad = machine == "M2" and shift == "night" and j < 4
                storage.record(db, result("oval" if bad else "good"), SPEC,
                               meta={"machine_id": machine, "shift": shift, "lot_id": "L1",
                                     "coil_batch": "COIL-A1"},
                               ts=(T0 + timedelta(hours=hour - 6, minutes=i)).isoformat(),
                               sensors={"die_temp_c": 80.0 if bad else 72.0, "press_force_kn": 180.0,
                                        "vibration_mm_s": 2.0, "line_speed_cpm": 600.0})
                i += 1
    db.close()
    return path


def test_load_and_filters(seeded_db):
    insp, waste = analytics.load_data(str(seeded_db))
    assert len(insp) == 24 and len(waste) == 4
    assert insp["die_temp_c"].notna().all()
    assert len(analytics.apply_filters(insp, machines=["M2"])) == 12
    assert len(analytics.apply_filters(insp, shifts=["night"])) == 12
    assert len(analytics.apply_filters(insp, start=T0.date(), end=T0.date())) == 24


def test_heatmap_makes_m2_night_obvious(seeded_db):
    insp, _ = analytics.load_data(str(seeded_db))
    hm = analytics.reject_heatmap(insp)
    assert hm.loc["M2", "night"] == pytest.approx(66.7, abs=0.1)
    assert hm.drop(index="M2").to_numpy().max() == 0
    assert hm.loc["M2", "morning"] == 0


def test_kpis_from_df_match_engine(seeded_db):
    insp, waste = analytics.load_data(str(seeded_db))
    k = analytics.kpis_from_df(insp, SPEC)
    assert k["lids_rejected"] == 4 and k["reject_rate"] == pytest.approx(4 / 24)
    assert k["kg_rejected"] == pytest.approx(waste["mass_kg"].sum())
    g = analytics.grouped_kpis(insp, "machine_id", SPEC).set_index("machine_id")
    assert g.loc["M1", "lids_rejected"] == 0 and g.loc["M2", "lids_rejected"] == 4


def test_flow_balances(seeded_db):
    insp, _ = analytics.load_data(str(seeded_db))
    k = analytics.kpis_from_df(insp, SPEC)
    links = {(s, t): v for s, t, v in analytics.flow(k)}
    assert links[("Inspected", "Accepted")] + links[("Inspected", "Rejected")] == pytest.approx(k["kg_inspected"])
    assert ("Inspected", "Accepted") not in {(s, t) for s, t, _ in analytics.flow(k, True)}


def test_sensor_and_spc(seeded_db):
    insp, _ = analytics.load_data(str(seeded_db))
    assert {"ts", "machine_id", "die_temp_c"} <= set(analytics.sensor_trend(insp, "die_temp_c").columns)
    mu, lo, hi = analytics.spc_limits(insp)
    assert lo <= mu <= hi


def test_app_renders_with_data(seeded_db, monkeypatch):
    monkeypatch.setenv("LIDINSPECT_DB", str(seeded_db))
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception
    assert [t.label for t in at.tabs] == ["Inspect a lid", "Quality", "Circularity", "AI Agent"]
    labels = {m.label: m.value for m in at.metric}
    assert labels["Lids inspected"] == "24" and labels["kg rejected"] == "0.005"


def test_app_empty_db_shows_hint(tmp_path, monkeypatch):
    monkeypatch.setenv("LIDINSPECT_DB", str(tmp_path / "missing.db"))
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception
    assert any("lidinspect.simulator" in i.value for i in at.info)


def test_app_inspects_generated_lid(tmp_path, monkeypatch):
    monkeypatch.setenv("LIDINSPECT_DB", str(tmp_path / "x.db"))
    at = AppTest.from_file(APP, default_timeout=90).run()
    at.radio[0].set_value("Generate synthetic").run()
    sel = [s for s in at.selectbox if s.label == "Defect type"][0]
    sel.set_value("oval").run()
    assert not at.exception
    assert any("OVAL" in e.value for e in at.error)
    next(b for b in at.button if "Save" in b.label).click().run()
    db = storage.connect(tmp_path / "x.db")
    assert db.execute("SELECT COUNT(*) FROM waste_records").fetchone()[0] == 1


# --- control chart regression: blank rectangle when the browser has no WebGL -------------------
import json  # noqa: E402
import shutil  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from lidinspect import charts  # noqa: E402

DEMO_DB = Path(__file__).resolve().parents[1] / "data" / "demo" / "lidinspect_demo.db"


def _lids(n):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"ts": pd.date_range("2026-12-04", periods=n, freq="3min", tz="UTC"),
                         "diameter_mm": rng.normal(54.1, 0.07, n),
                         "defect_class": rng.choice(["good", "good", "good", "oversize", "oval"], n)})


def test_control_chart_never_uses_webgl_even_with_many_points():
    """px.scatter auto-switches to scattergl above 1000 points; without WebGL that is a blank box."""
    fig = charts.control_chart(_lids(1500), SPEC)
    assert fig is not None
    assert {t.type for t in fig.data} == {"scatter"}, "WebGL traces render blank without WebGL"
    assert sum(len(t.x) for t in fig.data) == 1500 and all(len(t.y) for t in fig.data)
    # mean, -3σ, +3σ and the two spec limits are all drawn
    assert len(fig.layout.shapes) == 5


def test_control_chart_empty_selection_returns_none():
    assert charts.control_chart(_lids(0), SPEC) is None
    assert charts.control_chart(_lids(5).assign(diameter_mm=np.nan), SPEC) is None


def test_control_chart_single_lid_has_no_nan_limits():
    fig = charts.control_chart(_lids(1), SPEC)
    assert len(fig.data[0].x) == 1
    assert len(fig.layout.shapes) == 2 and all(pd.notna(s.y0) for s in fig.layout.shapes)  # spec limits only


@pytest.fixture
def demo_db(tmp_path):
    """Copy of the committed demo DB: opening it may touch the file, the original must stay pristine."""
    dst = tmp_path / "demo.db"
    shutil.copy(DEMO_DB, dst)
    return dst


def test_quality_tab_renders_demo_sized_data_without_webgl(demo_db, monkeypatch):
    monkeypatch.setenv("LIDINSPECT_DB", str(demo_db))
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    figs = [json.loads(c.proto.spec) for c in at.get("plotly_chart")]
    assert len(figs) >= 8
    types = {t["type"] for f in figs for t in f["data"]}
    assert not {t for t in types if t.endswith("gl")}, types
    ctl = next(f for f in figs if "Diameter per lid" in f["layout"]["title"]["text"])
    assert sum(len(t["x"]) for t in ctl["data"]) > 1000


def test_quality_tab_narrow_filter_still_draws_control_chart(demo_db, monkeypatch):
    monkeypatch.setenv("LIDINSPECT_DB", str(demo_db))
    at = AppTest.from_file(APP, default_timeout=120).run()
    at.multiselect[0].set_value(["M1"]).run()
    assert not at.exception
    assert any("Diameter per lid" in c.proto.spec for c in at.get("plotly_chart"))

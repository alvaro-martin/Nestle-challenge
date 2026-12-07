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

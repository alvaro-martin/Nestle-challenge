from pathlib import Path

import pytest

from lidinspect import circularity, storage
from lidinspect.config import load_spec
from lidinspect.pipeline import process_image
from lidinspect.quality import Measurement, Result

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
SPEC = load_spec()


def fake_result(defect="oval", area=2300.0):
    m = Measurement(54, 54, 54, 0, area, 0, 0)
    return Result(passed=defect == "good", defects=[] if defect == "good" else [defect],
                  primary_defect=defect, measurement=m)


def test_mass_by_hand():
    # 2300 mm2 x 0.21 mm = 483 mm3 = 0.483 cm3; x 2.70 g/cm3 = 1.3041 g = 0.0013041 kg
    assert circularity.lid_mass_kg(2300, SPEC) == pytest.approx(0.0013041)


def test_waste_record_and_routes():
    assert circularity.waste_record(fake_result("good"), SPEC, "X") is None
    w = circularity.waste_record(fake_result("oval"), SPEC, "LID-1", {"machine_id": "M2"})
    assert w["route"] == "remelt" and w["machine_id"] == "M2"
    assert w["co2e_wasted_kg"] == pytest.approx(0.0013041 * 16.7)
    assert circularity.route_for("dent", SPEC) == "rework_candidate"


def test_kpi_math():
    k = circularity.derive_kpis(10, 0.013, 2, 0.002, SPEC)
    assert k["reject_rate"] == 0.2
    assert k["kg_recovered"] == pytest.approx(0.002 * 0.98)
    assert k["kg_recycled"] == pytest.approx(0.002 * 0.98 * 0.95)
    assert k["recovery_rate"] == pytest.approx(0.98)
    assert k["co2e_avoided_kg"] == pytest.approx(0.002 * 0.98 * 0.95 * (16.7 - 0.84))
    assert k["avoided_waste_kg_modelled"] == pytest.approx(0.002 * 0.30)


@pytest.fixture
def db(tmp_path):
    db = storage.connect(tmp_path / "t.db")
    plan = [("lid_00_good.png", "M1", "day"), ("lid_05_oversize.png", "M1", "day"),
            ("lid_08_oval.png", "M2", "night"), ("lid_09_oval.png", "M2", "night"),
            ("lid_11_dent.png", "M2", "day")]
    for name, mach, shift in plan:
        process_image(SAMPLES / name, db, "LOT-1", mach, shift, SPEC)
    return db


def test_storage_tables(db):
    assert db.execute("SELECT COUNT(*) FROM inspections").fetchone()[0] == 5
    assert db.execute("SELECT COUNT(*) FROM waste_records").fetchone()[0] == 4  # good has none
    r = db.execute("SELECT * FROM waste_records WHERE defect_class='dent'").fetchone()
    assert r["route"] == "rework_candidate" and r["lot_id"] == "LOT-1"


def test_overall_and_grouped_kpis(db):
    overall = storage.kpis(db, SPEC)[0]
    assert overall["lids_inspected"] == 5 and overall["lids_rejected"] == 4
    by_machine = {k["group"]: k for k in storage.kpis(db, SPEC, "machine")}
    assert by_machine["M1"]["lids_rejected"] == 1 and by_machine["M2"]["lids_rejected"] == 3
    by_defect = {k["group"]: k for k in storage.kpis(db, SPEC, "defect")}
    assert by_defect["oval"]["lids_rejected"] == 2 and by_defect["good"]["lids_rejected"] == 0
    assert sum(k["kg_rejected"] for k in by_machine.values()) == pytest.approx(overall["kg_rejected"])
    assert {k["group"] for k in storage.kpis(db, SPEC, "shift")} == {"day", "night"}
    assert storage.kpis(db, SPEC, "day")[0]["lids_inspected"] == 5

import json
import socket
from collections import Counter
from datetime import datetime, timezone

import pytest

from lidinspect import mqtt_io, simulator, storage
from lidinspect.config import load_spec

SPEC = load_spec()
CFG = simulator.load_config()
START = datetime(2026, 12, 1, 6, tzinfo=timezone.utc)


def model_events(seed=7, n=9000, hours=72):
    m = simulator.LineModel(CFG, seed, START)
    return list(m.events(n, hours))


def rate(evs, cls=None):
    bad = [e for e in evs if e["true_defect"] != "good" and (cls is None or e["true_defect"] == cls)]
    return len(bad) / len(evs) if evs else 0


def test_deterministic_with_seed():
    a, b = model_events(seed=3, n=300), model_events(seed=3, n=300)
    assert a == b
    assert a != model_events(seed=4, n=300)


def test_machine_shift_and_coil_coverage():
    evs = model_events()
    assert {e["machine_id"] for e in evs} == {"M1", "M2", "M3"}
    assert {e["shift"] for e in evs} == {"morning", "afternoon", "night"}
    assert "COIL-B7" in {e["coil_batch"] for e in evs}


def test_planted_correlation_m2_night():
    evs = model_events()
    hot = [e for e in evs if e["machine_id"] == "M2" and e["shift"] == "night"]
    rest = [e for e in evs if not (e["machine_id"] == "M2" and e["shift"] == "night")]
    assert rate(hot) > 2 * rate(rest)
    assert rate(hot, "oval") > 3 * rate(rest, "oval")
    assert rate(hot, "dent") > 3 * rate(rest, "dent")
    assert sum(e["sensors"]["die_temp_c"] for e in hot) / len(hot) > 78


def test_bad_coil_scratches():
    evs = model_events()
    b7 = [e for e in evs if e["coil_batch"] == "COIL-B7"]
    other = [e for e in evs if e["coil_batch"] != "COIL-B7"]
    assert rate(b7, "scratch") > 5 * rate(other, "scratch")


def test_drift_sensor_trends_before_defects_rise():
    m3 = [e for e in model_events(n=12000) if e["machine_id"] == "M3"]
    first, last = m3[: len(m3) // 3], m3[-len(m3) // 3:]
    f = lambda evs: sum(e["sensors"]["press_force_kn"] for e in evs) / len(evs)
    assert f(last) > f(first) + 5  # clear trend up
    assert rate(last, "oversize") > 3 * rate(first, "oversize")


def test_event_schema_and_roundtrip_no_broker(tmp_path):
    db = storage.connect(tmp_path / "t.db")
    events = []

    class Capture(mqtt_io.DirectPublisher):
        def publish(self, event):
            events.append(event)
            super().publish(event)

    simulator.run(8, 5, Capture(db, SPEC), start=START, span_hours=24, spec=SPEC, progress=False)
    e = events[0]
    for key in mqtt_io.REQUIRED:
        assert key in e
    assert set(e["sensors"]) == {"die_temp_c", "press_force_kn", "vibration_mm_s", "line_speed_cpm"}
    json.dumps(e)  # must be JSON serialisable
    rows = [dict(r) for r in db.execute("SELECT * FROM inspections ORDER BY id")]
    assert len(rows) == 8 and rows[0]["lid_uid"] == e["lid_uid"]
    assert db.execute("SELECT COUNT(*) FROM sensor_readings").fetchone()[0] == 8
    assert sum(1 for r in rows if not r["passed"]) == db.execute(
        "SELECT COUNT(*) FROM waste_records").fetchone()[0]


def test_subscriber_handler_accepts_valid_and_skips_invalid(tmp_path):
    db = storage.connect(tmp_path / "t.db")
    events = []

    class Capture(mqtt_io.DirectPublisher):
        def publish(self, event):
            events.append(event)

    simulator.run(1, 2, Capture(db, SPEC), start=START, span_hours=1, spec=SPEC, progress=False)
    assert mqtt_io.handle_message(db, SPEC, json.dumps(events[0]).encode()) is True
    assert mqtt_io.handle_message(db, SPEC, b"not json") is False
    assert mqtt_io.handle_message(db, SPEC, b'{"lid_uid": "x"}') is False
    assert db.execute("SELECT COUNT(*) FROM inspections").fetchone()[0] == 1


def _broker_up():
    try:
        socket.create_connection(mqtt_io.broker_from_env(), timeout=0.5).close()
        return True
    except OSError:
        return False


@pytest.mark.skipif(not _broker_up(), reason="no MQTT broker running")
def test_mqtt_publish_reaches_broker():
    pub = mqtt_io.MqttPublisher()
    simulator.run(1, 2, pub, start=START, span_hours=1, spec=SPEC, progress=False)
    pub.close()

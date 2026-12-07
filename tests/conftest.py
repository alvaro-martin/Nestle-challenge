from datetime import datetime, timezone

import pytest

from lidinspect import simulator, storage
from lidinspect.config import load_spec
from lidinspect.quality import Measurement, Result

START = datetime(2026, 12, 1, 6, tzinfo=timezone.utc)


@pytest.fixture(scope="session")
def demo_db(tmp_path_factory):
    """3000 lids over 72 h from the simulator's causal model (no image rendering, so it is fast).
    Plants: M2-night oval/dent, COIL-B7 scratch, M3 press-force drift."""
    path = tmp_path_factory.mktemp("agent") / "demo.db"
    spec, cfg = load_spec(), simulator.load_config()
    db = storage.connect(path)
    model = simulator.LineModel(cfg, 11, START)
    for ev in model.events(3000, 72):
        d = ev["true_defect"]
        m = Measurement(54, 54, 54.0 + (0.8 if d == "oversize" else 0), 0.5 if d == "oval" else 0.0,
                        2300.0, 0.5 if d == "dent" else 0.0, 400 if d == "scratch" else 20)
        res = Result(d == "good", [] if d == "good" else [d], d, m)
        storage.record(db, res, spec, ts=ev["ts"].isoformat(), sensors=ev["sensors"],
                       meta={k: ev[k] for k in ("lot_id", "machine_id", "shift", "coil_batch")})
    db.close()
    return str(path)


@pytest.fixture(autouse=True)
def no_real_llm(monkeypatch):
    """Tests must never use a real key or .env: no network calls and rules mode by default."""
    for k in ("OPENAI_API_KEY", "LLM_PROVIDER", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr("lidinspect.agent.llm._load_dotenv", lambda: None)

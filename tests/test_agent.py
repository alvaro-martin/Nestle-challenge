import copy
import json
import sqlite3

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from streamlit.testing.v1 import AppTest
from pathlib import Path

from lidinspect.agent import graph, rules, tools as T
from lidinspect.agent.context import Context, load_agent_config
from lidinspect.agent.llm import (DEFAULT_MODELS, failure_note, get_llm, llm_settings, model_kwargs, sanitize_error,
                                  unverified_numbers)


@pytest.fixture
def ctx(demo_db):
    return Context(db_path=demo_db)


# ---- tools: the planted effects must be found ----------------------------------------------

def test_m2_night_is_top_offender_with_oval(ctx):
    top = T.top_offenders(ctx)[0]
    assert top["group"] == "M2 night" and top["driver_defect"] in ("oval", "dent") and top["z"] > 5
    assert top["basis"] in ("reject rate", "oval rate")


def test_bad_coil_found_as_scratch_offender(ctx):
    coil = [o for o in T.top_offenders(ctx, hours=72) if o["dimension"] == "coil"]
    assert coil and coil[0]["group"] == "COIL-B7" and coil[0]["basis"] == "scratch rate"


def test_sensor_evidence_for_m2_night(ctx):
    rows = {r["sensor"]: r for r in T.sensor_defect_correlation(ctx, "M2", "night")["sensors"]}
    assert rows["die_temp_c"]["effect_d"] > 1.5 and rows["vibration_mm_s"]["effect_d"] > 1.5
    assert rows["die_temp_c"]["mean_slice"] > rows["die_temp_c"]["mean_rest"] + 5


def test_drift_flags_m3_press_force_not_m2_die_temp(ctx):
    flagged = {(d["machine"], d["sensor"]) for d in T.sensor_drift(ctx) if d["flagged"]}
    assert ("M3", "press_force_kn") in flagged
    assert ("M2", "die_temp_c") not in flagged  # night/day difference is not drift


def test_rate_by_matches_db(ctx, demo_db):
    row = next(r for r in T.rate_by(ctx, "machine_shift") if r["group"] == "M2 night")
    df, _, _ = ctx.window()
    sub = df[(df["machine_id"] == "M2") & (df["shift"] == "night")]
    assert row["n"] == len(sub) and row["rejected"] == int(sub["rejected"].sum())


def test_circularity_kpis_consistent(ctx):
    k = T.circularity_kpis(ctx)
    assert k["kg_recycled"] == pytest.approx(k["kg_rejected"] * ctx.spec.collection_rate * ctx.spec.remelt_yield)


def test_check_alerts(ctx):
    msgs = " ".join(a["message"] for a in T.check_alerts(ctx))
    assert "M2 night" in msgs and "M3 press_force_kn" in msgs


# ---- SQL guard ----------------------------------------------------------------------------

def test_sql_select_ok_and_row_limit(ctx):
    r = T.run_sql(ctx, "SELECT machine_id, COUNT(*) n FROM inspections GROUP BY machine_id")
    assert r["columns"] == ["machine_id", "n"] and len(r["rows"]) == 3
    assert len(T.run_sql(ctx, "SELECT * FROM inspections", limit=5000)["rows"]) == ctx.cfg["sql_row_limit"]


@pytest.mark.parametrize("q", ["DELETE FROM inspections", "DROP TABLE inspections",
                               "SELECT 1; DELETE FROM inspections", "INSERT INTO inspections VALUES (1)",
                               "PRAGMA table_info(inspections)", "UPDATE inspections SET passed=1"])
def test_sql_rejects_non_select(ctx, demo_db, q):
    with pytest.raises(ValueError):
        T.run_sql(ctx, q)
    n = sqlite3.connect(demo_db).execute("SELECT COUNT(*) FROM inspections").fetchone()[0]
    assert n == 3000


# ---- rules report ------------------------------------------------------------------------

def test_rules_report_content_matches_db(ctx):
    res = graph.run_report(ctx, llm=None)
    text = res["report"]
    assert res["mode"] == "rules" and "Mode: rules" in text
    for needle in ("M2 night", "COIL-B7", "M3 press force", "die temperature", "simulated"):
        assert needle in text
    ln = res["evidence"]["line"]
    df, _, _ = ctx.window()
    assert ln["n"] == len(df) and ln["rejected"] == int(df["rejected"].sum())
    assert f"{ln['n']} lids were inspected and {ln['rejected']} rejected" in text
    assert [t["tool"] for t in res["trace"]][:1] and {"top_offenders", "sensor_drift"} <= {t["tool"] for t in res["trace"]}


def test_every_report_number_traces_to_evidence(ctx):
    res = graph.run_report(ctx, llm=None)
    assert unverified_numbers(res["report"], {"e": res["evidence"], "r": res["recs"]}) == []


def test_focus_section(demo_db):
    c = Context(db_path=demo_db, machine="M2", shift="night")
    assert "Focus: M2 night" in graph.run_report(c, llm=None)["report"]


def test_quiet_path_when_no_alerts(demo_db):
    cfg = copy.deepcopy(load_agent_config())
    cfg.update(reject_rate_threshold=0.9, z_threshold=99, drift_t_threshold=999)
    res = graph.run_report(Context(db_path=demo_db, cfg=cfg), llm=None, force=False)
    assert not res["triggered"] and "No threshold was breached" in res["report"]


def test_ask_rules_mode(ctx):
    a = graph.ask(ctx, "why is M2 night rejecting so much?", llm=None)
    assert a["mode"] == "rules" and "M2 night" in a["answer"] and "Rules mode" in a["answer"]
    assert "recovered" in graph.ask(ctx, "how much aluminium did we recover?", llm=None)["answer"]
    assert "drift" in graph.ask(ctx, "is any sensor drifting?", llm=None)["answer"].lower()


# ---- LLM path with fake models (no network, no key) -------------------------------------------

def fake(text):
    return GenericFakeChatModel(messages=iter([AIMessage(content=text)]))


def test_llm_report_accepted_when_numbers_verified(ctx):
    res = graph.run_report(ctx, fake("# Shift report: Smart Circular Quality Inspection\n## 1. Summary\n"
                                     "M2 night is the main problem; line data is simulated."))
    assert res["mode"] == "llm" and "M2 night" in res["report"]


def test_llm_report_rejected_when_numbers_invented(ctx):
    res = graph.run_report(ctx, fake("# Report\nM2 night rejects 73.41% of lids and wasted 999.5 kg."))
    assert res["mode"] == "rules" and "rejected" in res["note"] and "Mode: rules" in res["report"]


def test_llm_failure_falls_back_to_rules(ctx):
    class Boom(GenericFakeChatModel):
        def invoke(self, *a, **k):
            raise RuntimeError("network down")
    res = graph.run_report(ctx, Boom(messages=iter([])))
    assert res["mode"] == "rules" and "failed" in res["note"]


def test_qa_llm_uses_tools_via_fake_tool_calling_model(ctx):
    class ToolFake(GenericFakeChatModel):
        def bind_tools(self, tools, **kw):
            return self
    llm = ToolFake(messages=iter([
        AIMessage(content="", tool_calls=[{"name": "circularity_summary", "args": {}, "id": "c1"}]),
        AIMessage(content="Recovery figures are in the tool output."),
    ]))
    a = graph.ask(ctx, "how much did we recover?", llm)
    assert a["mode"] == "llm" and any(t["tool"] == "circularity_kpis" and t.get("output") for t in a["trace"])


def test_unverified_numbers_helper():
    ev = {"rate": 0.1823, "n": 44, "kg": 0.0419}
    assert unverified_numbers("rate 18.2%, 44 lids, 41.9 g, 0.042 kg", ev) == []
    assert unverified_numbers("rate 25.5%", ev) == ["25.5"]


def test_get_llm_rules_mode_without_key():
    assert get_llm({}) is None
    assert get_llm({"LLM_PROVIDER": "openai"}) is None  # explicit provider, still no key
    assert llm_settings({})["has_key"] is False


def test_get_llm_picks_openai_when_key_set():
    """Provider selection only: constructing ChatOpenAI makes no network call."""
    from langchain_openai import ChatOpenAI
    m = get_llm({"OPENAI_API_KEY": "sk-test-not-a-real-key"})
    assert isinstance(m, ChatOpenAI) and m.model_name == DEFAULT_MODELS["openai"]
    assert llm_settings({"OPENAI_API_KEY": "x"}) == {"provider": "openai", "model": DEFAULT_MODELS["openai"],
                                                      "has_key": True}


def test_get_llm_model_override():
    m = get_llm({"OPENAI_API_KEY": "sk-test-not-a-real-key", "LLM_MODEL": "my-custom-model"})
    assert m.model_name == "my-custom-model"


def test_get_llm_ignores_real_environment_when_env_given(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-real-env")
    assert get_llm({}) is None


def test_openai_model_class_wires_into_tool_calling_agent(ctx):
    """The real ChatOpenAI class builds the LangChain agent with our tools (no request is sent)."""
    from langchain.agents import create_agent
    from lidinspect.agent.lc_tools import make_tools
    m = get_llm({"OPENAI_API_KEY": "sk-test-not-a-real-key"})
    assert create_agent(m, make_tools(ctx)) is not None


def test_text_of_handles_block_content():
    from lidinspect.agent.llm import text_of
    assert text_of("hi") == "hi"
    assert text_of([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]) == "ab"


# ---- model-family parameters and provider error handling ---------------------------------------

def test_model_kwargs_per_family():
    assert model_kwargs("openai", "gpt-5.6-luna") == {"use_responses_api": True}
    assert model_kwargs("openai", "gpt-5-mini") == {"use_responses_api": True}
    assert model_kwargs("openai", "o3") == {"use_responses_api": True}
    assert model_kwargs("openai", "gpt-4.1-mini") == {"temperature": 0}
    assert model_kwargs("anthropic", "claude-x") == {}


def test_get_llm_uses_responses_api_for_reasoning_models():
    m = get_llm({"OPENAI_API_KEY": "sk-test-not-a-real-key"})
    assert m.use_responses_api is True
    m = get_llm({"OPENAI_API_KEY": "sk-test-not-a-real-key", "LLM_MODEL": "gpt-4.1-mini"})
    assert not m.use_responses_api and m.temperature == 0


class ProviderError(Exception):
    def __init__(self, message):
        super().__init__("Error code: 400 - " + message)
        self.message = message


def test_sanitize_error_shows_message_and_masks_keys():
    secret = "sk-proj-SECRETSECRET1234567890"
    e = ProviderError(f"Function tools with reasoning_effort are not supported; key {secret} Bearer abc.def " + "x" * 500)
    out = sanitize_error(e, {"OPENAI_API_KEY": secret})
    assert out.startswith("ProviderError: Function tools with reasoning_effort")
    assert "SECRET" not in out and "abc.def" not in out and len(out) < 400 and out.endswith("…")
    assert "Check LLM_MODEL" in failure_note(ProviderError("The model `bad` does not exist"), {})
    assert "Check LLM_MODEL" not in failure_note(ProviderError("rate limit"), {})


class _Boom(GenericFakeChatModel):
    def invoke(self, *a, **k):
        raise ProviderError("The model `bad-id` does not exist, key sk-abcdefghijklmnop")

    def bind_tools(self, tools, **kw):
        return self


def test_report_failure_shows_sanitized_message_and_falls_back(ctx):
    res = graph.run_report(ctx, _Boom(messages=iter([])))
    assert res["mode"] == "rules" and "bad-id" in res["note"] and "does not exist" in res["note"]
    assert "sk-abcdefghijklmnop" not in res["note"] and "Mode: rules" in res["report"]


def test_ask_failure_shows_sanitized_message_and_falls_back(ctx):
    a = graph.ask(ctx, "status of M2 night", _Boom(messages=iter([])))
    assert a["mode"] == "rules" and "LLM call failed" in a["answer"] and "bad-id" in a["answer"]
    assert "sk-abcdefghijklmnop" not in a["answer"] and "Status of M2 night" in a["answer"]


# ---- status intent ------------------------------------------------------------------------------

def test_status_tool_m2_night_is_alert_and_m1_morning_normal(ctx):
    m2 = T.machine_shift_status(ctx, "M2", "night")
    assert m2["verdict"] == "alert" and m2["reject_rate"] > ctx.cfg["reject_rate_threshold"]
    assert m2["defect_mix"]["oval"] >= 5 and any(s["sensor"] == "die_temp_c" for s in m2["sensors"])
    m1 = T.machine_shift_status(ctx, "M1", "afternoon")
    assert m1["verdict"] == "normal" and m1["n"] > 0 and m1["rest_n"] > 0
    m1m = T.machine_shift_status(ctx, "M1", "morning")  # planted COIL-B7 scratch lot runs on M1 morning
    assert m1m["verdict"] == "alert" and m1m["top_coils"][0]["coil"] == "COIL-B7"
    assert T.machine_shift_status(ctx, "M3", None)["verdict"] in ("watch", "alert")  # press-force drift


def test_rules_status_m1_morning(ctx):
    a = graph.ask(ctx, "What is the status of M1 at morning?", llm=None)["answer"]
    st = T.machine_shift_status(ctx, "M1", "morning")
    assert f"Status of M1 morning: {st['verdict'].upper()}" in a and "COIL-B7" in a and f"Lids inspected: {st['n']}" in a
    assert f"{st['reject_rate'] * 100:.1f}%" in a and "rest of the line" in a and "die temperature" in a
    assert unverified_numbers(a, st) == []


def test_rules_status_m2_night_and_portuguese(ctx):
    a = graph.ask(ctx, "status of M2 night", llm=None)["answer"]
    assert "ALERT" in a and "oval" in a
    assert "Status of M3 afternoon" in graph.ask(ctx, "estado da M3 de tarde", llm=None)["answer"]
    assert "Status of M1 night" in graph.ask(ctx, "como está a M1 de noite?", llm=None)["answer"]


def test_rules_status_unknown_machine(ctx):
    a = graph.ask(ctx, "what is the status of M7?", llm=None)["answer"]
    assert "Unknown machine 'M7'" in a and "M1, M2, M3" in a


def test_why_question_still_uses_root_cause_intent(ctx):
    assert "strongest hot spot is M2 night" in graph.ask(ctx, "Why is M2 night rejecting so much?", llm=None)["answer"]


def test_status_tool_exposed_to_llm_agent(ctx):
    from lidinspect.agent.lc_tools import make_tools
    assert "machine_shift_status" in [t.name for t in make_tools(ctx)]


# ---- dashboard tab ----------------------------------------------------------------------------

APP = str(Path(__file__).resolve().parents[1] / "src" / "lidinspect" / "dashboard.py")


def test_dashboard_agent_tab_rules_mode(demo_db, monkeypatch):
    monkeypatch.setenv("LIDINSPECT_DB", demo_db)
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception and "AI Agent" in [t.label for t in at.tabs]
    assert any("Rules mode" in w.value for w in at.warning)
    next(b for b in at.button if "Generate" in b.label).click().run()
    assert not at.exception and "M2 night" in at.session_state["report"]["report"]
    at.chat_input[0].set_value("why is M2 night rejecting so much?").run()
    assert not at.exception and at.session_state["chat"][-1]["mode"] == "rules"

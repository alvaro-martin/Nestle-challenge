"""LangGraph workflow and Q&A entry points.

detect -> (alerts or forced) -> investigate -> recommend -> report -> END
          (no alerts)        -> quiet_report -> END
"""
import json
from typing import Any, TypedDict

from . import prompts, rules, tools as T
from .context import Context
from .llm import failure_note, get_llm, text_of, unverified_numbers


class State(TypedDict, total=False):
    ctx: Any
    force: bool
    llm: Any
    alerts: list
    triggered: bool
    evidence: dict
    recs: list
    report: str
    mode: str
    note: str


def detect(s: State) -> State:
    alerts = T.check_alerts(s["ctx"])
    return {"alerts": alerts, "triggered": bool(alerts) or s.get("force", False)}


def investigate(s: State) -> State:
    return {"evidence": rules.investigate(s["ctx"])}


def recommend(s: State) -> State:
    return {"recs": rules.recommend(s["ctx"], s["evidence"])}


def report(s: State) -> State:
    ev, recs, llm = s["evidence"], s["recs"], s.get("llm")
    if llm is not None:
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            payload = json.dumps({"evidence": ev, "recommended_actions": recs}, default=str)
            msg = llm.invoke([SystemMessage(prompts.REPORT_SYSTEM), HumanMessage("EVIDENCE:\n" + payload)])
            text = text_of(msg.content).strip()
            bad = unverified_numbers(text, {"evidence": ev, "recs": recs})
            if text and not bad:
                return {"report": text + "\n", "mode": "llm", "note": ""}
            note = (f"LLM text rejected: unverified numbers {bad[:5]}; showing the rules report."
                    if bad else "LLM returned an empty report; showing the rules report.")
        except Exception as e:
            note = f"LLM call failed ({failure_note(e)}); showing the rules report."
        return {"report": rules.render_report(ev, recs, "rules", note), "mode": "rules", "note": note}
    return {"report": rules.render_report(ev, recs, "rules"), "mode": "rules", "note": ""}


def quiet_report(s: State) -> State:
    ctx = s["ctx"]
    k = T.circularity_kpis(ctx)
    df, end, h = ctx.window()
    txt = (f"# Shift report: Smart Circular Quality Inspection\n\n> **Mode: rules**. Simulated data.\n\n"
           f"No threshold was breached in the last {h:g} h (as of {end.isoformat()[:16].replace('T', ' ')} UTC). "
           f"{len(df)} lids inspected, {int(df['rejected'].sum())} rejected "
           f"({df['rejected'].mean() * 100:.1f}%). No action needed.\n")
    return {"report": txt, "mode": "rules", "note": "", "evidence": {"kpis": k}, "recs": []}


def build_graph():
    from langgraph.graph import END, START, StateGraph
    g = StateGraph(State)
    for name, fn in (("detect", detect), ("investigate", investigate), ("recommend", recommend),
                     ("report", report), ("quiet_report", quiet_report)):
        g.add_node(name, fn)
    g.add_edge(START, "detect")
    g.add_conditional_edges("detect", lambda s: "investigate" if s["triggered"] else "quiet_report",
                            {"investigate": "investigate", "quiet_report": "quiet_report"})
    g.add_edge("investigate", "recommend")
    g.add_edge("recommend", "report")
    g.add_edge("report", END)
    g.add_edge("quiet_report", END)
    return g.compile()


def unique_trace(trace: list) -> list:
    """Drop repeated identical calls (several steps reuse the same tool) for display."""
    seen, out = set(), []
    for t in trace:
        k = (t["tool"], json.dumps(t["args"], sort_keys=True, default=str))
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


def run_report(ctx: Context, llm="auto", force: bool = True) -> dict:
    """Run the workflow. llm='auto' resolves from the environment, None forces rules mode."""
    llm = get_llm() if llm == "auto" else llm
    out = build_graph().invoke({"ctx": ctx, "force": force, "llm": llm})
    ctx.trace = unique_trace(ctx.trace)
    return {"report": out["report"], "mode": out["mode"], "note": out.get("note", ""),
            "alerts": out.get("alerts", []), "evidence": out.get("evidence"), "recs": out.get("recs", []),
            "trace": ctx.trace, "triggered": out.get("triggered", False)}


def ask(ctx: Context, question: str, llm="auto") -> dict:
    """Natural-language Q&A. With an LLM: tool-calling agent. Without: keyword intents (rules mode)."""
    llm = get_llm() if llm == "auto" else llm
    if llm is not None:
        try:
            from langchain.agents import create_agent
            from .lc_tools import make_tools
            agent = create_agent(llm, make_tools(ctx), system_prompt=prompts.QA_SYSTEM)
            res = agent.invoke({"messages": [{"role": "user", "content": question}]})
            text = text_of(res["messages"][-1].content).strip()
            outputs = [json.loads(t["output"]) for t in ctx.trace if t.get("output", "").startswith(("{", "["))]
            bad = unverified_numbers(text, outputs)
            if bad:
                text += f"\n\n⚠ Some numbers could not be verified against tool outputs: {', '.join(bad[:5])}."
            return {"answer": text, "mode": "llm", "trace": ctx.trace}
        except Exception as e:
            note = f"\n\n(LLM call failed: {failure_note(e)}; answered in rules mode.)"
            return {"answer": rules.answer_rules(ctx, question) + note, "mode": "rules", "trace": ctx.trace}
    return {"answer": rules.answer_rules(ctx, question), "mode": "rules", "trace": ctx.trace}

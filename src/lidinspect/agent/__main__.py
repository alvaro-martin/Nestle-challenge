"""CLI: python -m lidinspect.agent report|ask|alerts [options]"""
import argparse
import json
from pathlib import Path

from . import graph, tools
from .context import Context


def main():
    ap = argparse.ArgumentParser(prog="python -m lidinspect.agent", description=__doc__)
    ap.add_argument("--db", default=None)
    ap.add_argument("--no-llm", action="store_true", help="force rules mode")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="generate a shift report")
    r.add_argument("--machine")
    r.add_argument("--shift")
    r.add_argument("--hours", type=float)
    r.add_argument("--out", help="write markdown to this file")
    r.add_argument("--only-if-alert", action="store_true", help="skip the investigation when no threshold is breached")
    a = sub.add_parser("ask", help="ask a question in natural language")
    a.add_argument("question")
    a.add_argument("--hours", type=float)
    sub.add_parser("alerts", help="print threshold alerts (no LLM)")
    args = ap.parse_args()
    ctx = Context(db_path=args.db, machine=getattr(args, "machine", None), shift=getattr(args, "shift", None),
                  hours=getattr(args, "hours", None))
    llm = None if args.no_llm else "auto"
    if args.cmd == "report":
        res = graph.run_report(ctx, llm, force=not args.only_if_alert)
        print(res["report"])
        print(f"[mode: {res['mode']}; tools called: {', '.join(t['tool'] for t in res['trace'])}]")
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(res["report"])
    elif args.cmd == "ask":
        res = graph.ask(ctx, args.question, llm)
        print(res["answer"])
        print(f"\n[mode: {res['mode']}; tools called: {', '.join(t['tool'] for t in res['trace'])}]")
    else:
        print(json.dumps(tools.check_alerts(ctx), indent=2))


if __name__ == "__main__":
    main()

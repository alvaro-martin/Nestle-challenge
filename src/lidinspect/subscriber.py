"""Subscriber service: MQTT inspection events -> SQLite.

Run: python -m lidinspect.subscriber [--db PATH]   (broker from MQTT_HOST / MQTT_PORT)
"""
import argparse

from . import storage
from .config import load_spec
from .mqtt_io import run_subscriber


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db", default=None, help="default data/lidinspect.db")
    ap.add_argument("--alert-every", type=int, default=0,
                    help="every N stored events, check thresholds and print alerts (rules only, no LLM)")
    args = ap.parse_args()
    db, spec, hook = storage.connect(args.db), load_spec(), None
    if args.alert_every:
        from .agent.context import Context
        from .agent.tools import check_alerts
        ctx = Context(db_path=args.db)

        def hook(n):
            if n % args.alert_every == 0:
                for a in check_alerts(ctx):
                    print(f"[ALERT] {a['message']}")
    run_subscriber(db, spec, on_stored=hook)


if __name__ == "__main__":
    main()

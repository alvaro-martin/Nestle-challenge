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
    args = ap.parse_args()
    run_subscriber(storage.connect(args.db), load_spec())


if __name__ == "__main__":
    main()

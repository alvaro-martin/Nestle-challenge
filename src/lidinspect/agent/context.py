"""Shared agent context: DB path, spec, thresholds, scope, and a trace of tool calls."""
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import yaml

from .. import analytics
from ..config import Spec, load_spec

AGENT_CFG = Path(__file__).resolve().parents[3] / "config" / "agent.yaml"


def load_agent_config(path=AGENT_CFG) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


@dataclass
class Context:
    db_path: str = None
    spec: Spec = field(default_factory=load_spec)
    cfg: dict = field(default_factory=load_agent_config)
    machine: str = None     # optional focus of a report
    shift: str = None
    hours: float = None     # window override
    trace: list = field(default_factory=list)   # tool calls, for transparency

    def __post_init__(self):
        self.db_path = self.db_path or analytics.db_path()

    def data(self) -> pd.DataFrame:
        insp, _ = analytics.load_data(self.db_path)
        return insp

    def window(self, hours=None, insp=None):
        """Rows of the last `hours` hours before the newest record. Returns (df, end, hours)."""
        insp = self.data() if insp is None else insp
        hours = hours or self.hours or self.cfg["window_hours"]
        end = insp["ts"].max()
        return insp[insp["ts"] > end - pd.Timedelta(hours=hours)], end, hours

    def log(self, tool, args, summary):
        self.trace.append({"tool": tool, "args": {k: v for k, v in args.items() if v is not None},
                           "result": summary})

"""LangChain tool wrappers around the deterministic tools (imported lazily)."""
import json
from typing import Literal, Optional

from . import tools as T
from .context import Context


def make_tools(ctx: Context) -> list:
    from langchain_core.tools import tool

    def call(fn, name, args, **kw):
        n = len(ctx.trace)
        try:
            out = fn(ctx, **kw)
            text = json.dumps(out, default=str)
        except Exception as e:  # tool errors go back to the model as text
            text = json.dumps({"error": str(e)})
        if len(ctx.trace) > n:
            ctx.trace[-1]["output"] = text
        else:
            ctx.trace.append({"tool": name, "args": args, "result": "error" if "error" in text[:12] else "ok",
                              "output": text})
        return text

    @tool
    def rate_by_group(dimension: Literal["machine", "shift", "coil", "machine_shift"],
                      hours: Optional[float] = None) -> str:
        """Reject rate, lids, rejected count and defect mix per machine, shift, coil lot or machine x shift
        over the last `hours` hours (default: the configured window), worst first."""
        return call(T.rate_by, "rate_by", {"dimension": dimension, "hours": hours}, dimension=dimension, hours=hours)

    @tool
    def find_top_offenders(hours: Optional[float] = None) -> str:
        """Groups (machine, shift, coil, machine x shift) that are statistically worse than the rest of the
        line, with z-score, defect basis and the excess rejects/kg/CO2e."""
        return call(T.top_offenders, "top_offenders", {"hours": hours}, hours=hours)

    @tool
    def sensor_vs_defects(machine: Optional[str] = None, shift: Optional[str] = None,
                          hours: Optional[float] = None) -> str:
        """Compare sensor readings (die temperature, press force, vibration, line speed) of a machine/shift
        slice against the rest of the line, with effect sizes, and of defective vs good lids."""
        return call(T.sensor_defect_correlation, "sensor_defect_correlation",
                    {"machine": machine, "shift": shift, "hours": hours}, machine=machine, shift=shift, hours=hours)

    @tool
    def detect_sensor_drift(machine: Optional[str] = None) -> str:
        """Trend of each sensor per machine over the drift lookback window (shift effects removed), with a
        flag when the drift is significant and the defect-rate trend."""
        return call(T.sensor_drift, "sensor_drift", {"machine": machine}, machine=machine)

    @tool
    def circularity_summary(hours: Optional[float] = None, machine: Optional[str] = None,
                            shift: Optional[str] = None) -> str:
        """Metal KPIs: kg inspected/rejected/recovered/recycled, recovery rate, CO2e of waste, CO2e avoided
        by recycling, optionally for one machine or shift."""
        return call(T.circularity_kpis, "circularity_kpis", {"hours": hours, "machine": machine, "shift": shift},
                    hours=hours, machine=machine, shift=shift)

    @tool
    def machine_shift_status(machine: Optional[Literal["M1", "M2", "M3"]] = None,
                             shift: Optional[Literal["morning", "afternoon", "night"]] = None,
                             hours: Optional[float] = None) -> str:
        """Status snapshot of one machine and/or shift: lids, reject rate and defect mix vs the rest of the
        line, sensor means vs the rest, worst coil lots, and a verdict (normal / watch / alert). Use this for
        "what is the status of M1 at morning?" style questions."""
        return call(T.machine_shift_status, "machine_shift_status", {"machine": machine, "shift": shift, "hours": hours},
                    machine=machine, shift=shift, hours=hours)

    @tool
    def sql_query(query: str) -> str:
        """Run ONE read-only SELECT on the SQLite database (tables: inspections, sensor_readings,
        waste_records). Rows are capped."""
        return call(T.run_sql, "run_sql", {"query": query}, query=query)

    return [rate_by_group, find_top_offenders, sensor_vs_defects, detect_sensor_drift,
            circularity_summary, machine_shift_status, sql_query]

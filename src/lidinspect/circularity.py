"""Circularity engine: mass of rejected metal, recovery route, traceability and CO2e KPIs.

Every rate and emission factor comes from config/spec.yaml and is an ASSUMPTION.
Mass = lid disc area x sheet thickness x aluminium density (the real blank is a bit
larger than the finished end, so this slightly under-estimates).
"""
import uuid

from .config import Spec


def lid_mass_kg(area_mm2: float, spec: Spec) -> float:
    """mm2 x mm = mm3; /1000 = cm3; x g/cm3 = g; /1000 = kg."""
    return area_mm2 * spec.thickness_mm / 1000.0 * spec.aluminium_density_g_cm3 / 1000.0


def route_for(defect_class: str, spec: Spec) -> str:
    return spec.routes.get(defect_class, "remelt")


def new_lid_uid() -> str:
    return "LID-" + uuid.uuid4().hex[:12].upper()


def waste_record(result, spec: Spec, lid_uid: str, meta: dict = None, ts: str = None):
    """Traceable waste record for a REJECTED lid; None when the lid passed.

    CO2e: wasted = embodied emissions of the metal (primary route);
    avoided = saved by recycling the recycled share instead of making primary metal.
    """
    if result.passed:
        return None
    meta = meta or {}
    mass = lid_mass_kg(result.measurement.area_mm2, spec)
    recycled = mass * spec.collection_rate * spec.remelt_yield
    return {
        "lid_uid": lid_uid, "ts": ts,
        "lot_id": meta.get("lot_id"), "machine_id": meta.get("machine_id"),
        "shift": meta.get("shift"), "coil_batch": meta.get("coil_batch"),
        "defect_class": result.primary_defect, "mass_kg": mass,
        "route": route_for(result.primary_defect, spec),
        "co2e_wasted_kg": mass * spec.ef_primary,
        "co2e_avoided_kg": recycled * (spec.ef_primary - spec.ef_secondary),
    }


def derive_kpis(n_inspected, kg_inspected, n_rejected, kg_rejected, spec: Spec) -> dict:
    """KPIs from four aggregates (used for overall and per-group views).

    kg_recovered  = kg_rejected x collection_rate
    kg_recycled   = kg_recovered x remelt_yield
    recovery_rate = kg_recovered / kg_rejected
    co2e_wasted   = kg_rejected x primary EF
    co2e_avoided  = kg_recycled x (primary EF - secondary EF)
    avoided_waste_* = MODELLED estimate: early_detection_share of the rejected metal
                      would not have been produced had inspection data triggered a
                      corrective action in time. Not a measurement.
    """
    kg_recovered = kg_rejected * spec.collection_rate
    kg_recycled = kg_recovered * spec.remelt_yield
    avoided_kg = kg_rejected * spec.early_detection_share
    return {
        "lids_inspected": n_inspected, "lids_rejected": n_rejected,
        "reject_rate": n_rejected / n_inspected if n_inspected else 0.0,
        "kg_inspected": kg_inspected, "kg_rejected": kg_rejected,
        "kg_recovered": kg_recovered, "kg_recycled": kg_recycled,
        "recovery_rate": kg_recovered / kg_rejected if kg_rejected else 0.0,
        "co2e_wasted_kg": kg_rejected * spec.ef_primary,
        "co2e_avoided_kg": kg_recycled * (spec.ef_primary - spec.ef_secondary),
        "avoided_waste_kg_modelled": avoided_kg,
        "avoided_waste_co2e_kg_modelled": avoided_kg * spec.ef_primary,
    }

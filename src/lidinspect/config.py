"""Loads the lid spec, tolerances and constants from config/spec.yaml."""
from dataclasses import dataclass
from pathlib import Path

import yaml

DEFAULT_SPEC = Path(__file__).resolve().parents[2] / "config" / "spec.yaml"


@dataclass(frozen=True)
class Spec:
    outer_diameter_mm: float
    thickness_mm: float
    tol_diameter_mm: float
    tol_ovality_mm: float
    tol_dent_depth_mm: float
    pixels_per_mm: float
    image_size_px: tuple
    aluminium_density_g_cm3: float
    collection_rate: float
    remelt_yield: float
    ef_primary: float
    ef_secondary: float
    early_detection_share: float
    routes: dict


def load_spec(path=DEFAULT_SPEC) -> Spec:
    with open(path) as f:
        c = yaml.safe_load(f)
    return Spec(
        outer_diameter_mm=c["lid"]["outer_diameter_mm"],
        thickness_mm=c["lid"]["thickness_mm"],
        tol_diameter_mm=c["tolerance"]["diameter_mm"],
        tol_ovality_mm=c["tolerance"]["ovality_mm"],
        tol_dent_depth_mm=c["tolerance"]["dent_depth_mm"],
        pixels_per_mm=c["imaging"]["pixels_per_mm"],
        image_size_px=tuple(c["imaging"]["image_size_px"]),
        aluminium_density_g_cm3=c["material"]["aluminium_density_g_cm3"],
        collection_rate=c["circularity"]["collection_rate"],
        remelt_yield=c["circularity"]["remelt_yield"],
        ef_primary=c["circularity"]["emission_factor_primary_kg_co2e_per_kg"],
        ef_secondary=c["circularity"]["emission_factor_secondary_kg_co2e_per_kg"],
        early_detection_share=c["circularity"]["early_detection_share"],
        routes=c["circularity"]["routes"],
    )

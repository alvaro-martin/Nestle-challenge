"""Quality engine: measure a lid image in mm and classify it against the spec.

Classical CV only: Otsu threshold -> outer contour -> ellipse fit -> mm via calibration.
"""
import argparse
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .config import Spec, load_spec

# Scratch detector: pixels brighter than their local median by this much (grey levels).
SCRATCH_CONTRAST = 12
# Minimum bright-pixel count inside the panel to call it a scratch.
SCRATCH_MIN_PIXELS = 120


@dataclass
class Measurement:
    major_mm: float
    minor_mm: float
    mean_diameter_mm: float
    ovality_mm: float
    area_mm2: float
    dent_depth_mm: float
    scratch_pixels: int

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Result:
    passed: bool
    defects: list = field(default_factory=list)  # ordered by priority
    primary_defect: str = "good"
    measurement: Measurement = None

    @classmethod
    def from_dict(cls, d: dict) -> "Result":
        return cls(passed=d["passed"], defects=list(d["defects"]),
                   primary_defect=d["primary_defect"],
                   measurement=Measurement(**d["measurement"]))

    def to_dict(self) -> dict:
        """JSON-serialisable form, ready to store (SQLite) or publish (MQTT)."""
        return {"passed": self.passed, "defects": list(self.defects),
                "primary_defect": self.primary_defect,
                "measurement": self.measurement.to_dict()}


def calibrate_from_reference(img, known_diameter_mm: float) -> float:
    """Pixels-per-mm from an image of a reference disc of known diameter.

    Calibration: the production camera is fixed, so spec.imaging.pixels_per_mm is used.
    With a different camera, shoot a disc of known diameter (e.g. a coin) and pass the
    returned scale to measure()/inspect() via pixels_per_mm.
    """
    c = _outer_contour(img)
    (_, (d1, d2), _) = cv2.fitEllipse(c)
    return (d1 + d2) / 2 / known_diameter_mm


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _mask(gray):
    gray = cv2.GaussianBlur(gray, (0, 0), 1.0)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return bw


def _outer_contour(img):
    cnts, _ = cv2.findContours(_mask(_gray(img)), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        raise ValueError("no lid found in image")
    return max(cnts, key=cv2.contourArea)


def locate(img):
    """Outer contour and fitted ellipse ((cx, cy), (d1, d2), angle) of the lid, in pixels.

    The ellipse is fitted on the convex hull so a local dent does not bias it.
    """
    c = _outer_contour(_gray(img))
    return c, cv2.fitEllipse(cv2.convexHull(c))


def measure(img, pixels_per_mm: float) -> Measurement:
    gray = _gray(img)
    c, ((ex, ey), (d1, d2), ang) = locate(gray)
    major, minor = max(d1, d2) / pixels_per_mm, min(d1, d2) / pixels_per_mm

    # Dent depth: how far the real contour sits inside the fitted ellipse.
    pts = c[:, 0, :].astype(np.float64) - [ex, ey]
    t = np.deg2rad(ang)
    x = pts[:, 0] * np.cos(t) + pts[:, 1] * np.sin(t)
    y = -pts[:, 0] * np.sin(t) + pts[:, 1] * np.cos(t)
    a, b = d1 / 2, d2 / 2
    rho = np.sqrt((x / a) ** 2 + (y / b) ** 2)
    depth = float(np.clip(1 - rho, 0, None).max() * (a + b) / 2 / pixels_per_mm)

    # Scratches: thin bright lines on the central panel.
    inner = np.zeros(gray.shape, np.uint8)
    cv2.ellipse(inner, ((ex, ey), (d1 * 0.7, d2 * 0.7), ang), 255, -1)
    diff = gray.astype(np.int16) - cv2.medianBlur(gray, 15).astype(np.int16)
    scratch_px = int(np.count_nonzero((diff > SCRATCH_CONTRAST) & (inner > 0)))

    return Measurement(
        major_mm=round(major, 3), minor_mm=round(minor, 3),
        mean_diameter_mm=round((major + minor) / 2, 3),
        ovality_mm=round(major - minor, 3),
        area_mm2=round(cv2.contourArea(c) / pixels_per_mm ** 2, 2),
        dent_depth_mm=round(depth, 3), scratch_pixels=scratch_px)


def classify(m: Measurement, spec: Spec) -> Result:
    defects = []
    if abs(m.mean_diameter_mm - spec.outer_diameter_mm) > spec.tol_diameter_mm:
        defects.append("oversize")
    if m.ovality_mm > spec.tol_ovality_mm:
        defects.append("oval")
    if m.dent_depth_mm > spec.tol_dent_depth_mm:
        defects.append("dent")
    if m.scratch_pixels > SCRATCH_MIN_PIXELS:
        defects.append("scratch")
    return Result(passed=not defects, defects=defects,
                  primary_defect=defects[0] if defects else "good", measurement=m)


def inspect(img, spec: Spec = None, pixels_per_mm: float = None) -> Result:
    spec = spec or load_spec()
    return classify(measure(img, pixels_per_mm or spec.pixels_per_mm), spec)


def main():
    ap = argparse.ArgumentParser(description="Inspect lid image(s) against the spec.")
    ap.add_argument("path", nargs="?", help="image file")
    ap.add_argument("--dir", help="inspect every PNG in a directory and print a table")
    ap.add_argument("--json", action="store_true", help="print JSON (single image)")
    args = ap.parse_args()
    spec = load_spec()
    if args.dir:
        print(f"{'image':24}{'result':8}{'class':10}{'diam_mm':>9}{'oval_mm':>9}{'area_mm2':>10}{'dent_mm':>9}{'scr_px':>8}")
        for f in sorted(Path(args.dir).glob("*.png")):
            r = inspect(cv2.imread(str(f)), spec)
            m = r.measurement
            print(f"{f.name:24}{'PASS' if r.passed else 'FAIL':8}{r.primary_defect:10}"
                  f"{m.mean_diameter_mm:9.3f}{m.ovality_mm:9.3f}{m.area_mm2:10.1f}"
                  f"{m.dent_depth_mm:9.3f}{m.scratch_pixels:8d}")
    elif args.path:
        r = inspect(cv2.imread(args.path), spec)
        print(json.dumps(r.to_dict(), indent=2) if args.json else r)
    else:
        ap.error("give an image path or --dir")


if __name__ == "__main__":
    main()

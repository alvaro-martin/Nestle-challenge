"""Synthetic can-lid generator with ground-truth dimensions.

Run: python -m lidinspect.generator --out data/samples
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .config import Spec, load_spec

CLASSES = ["good", "oversize", "oval", "dent", "scratch"]
N_THETA = 720


def _outline(spec: Spec, rng, label: str):
    """Return (radius_mm(theta), params) for the outer contour."""
    d = spec.outer_diameter_mm
    major = minor = d + rng.uniform(-0.08, 0.08)  # good jitter, inside tolerance
    dent_depth = 0.0
    if label == "oversize":
        major = minor = d + rng.choice([-1, 1]) * rng.uniform(0.5, 0.9)
    elif label == "oval":
        major = d + rng.uniform(0.2, 0.4)
        minor = major - rng.uniform(0.55, 0.85)
    angle = rng.uniform(0, np.pi)
    theta = np.linspace(0, 2 * np.pi, N_THETA, endpoint=False)
    a, b = major / 2, minor / 2
    t = theta - angle
    r = a * b / np.sqrt((b * np.cos(t)) ** 2 + (a * np.sin(t)) ** 2)
    if label == "dent":
        dent_depth = rng.uniform(0.45, 0.8)
        c = rng.uniform(0, 2 * np.pi)
        dth = np.angle(np.exp(1j * (theta - c)))
        r = r - dent_depth * np.exp(-(dth / 0.12) ** 2)
    return theta, r, dict(major_mm=major, minor_mm=minor, angle_rad=angle,
                          dent_depth_mm=dent_depth)


def render(spec: Spec, label: str, rng):
    """Render one lid image (BGR uint8) and its ground-truth dict."""
    w, h = spec.image_size_px
    s = spec.pixels_per_mm
    cx, cy = w / 2 + rng.uniform(-10, 10), h / 2 + rng.uniform(-10, 10)
    theta, r, p = _outline(spec, rng, label)
    SH = 4  # cv2 subpixel shift bits
    k = 1 << SH

    def poly(scale):
        pts = np.stack([cx + scale * s * r * np.cos(theta),
                        cy + scale * s * r * np.sin(theta)], 1)
        return np.round(pts * k).astype(np.int32)

    img = np.full((h, w, 3), 38, np.uint8)  # dark backdrop
    grad = np.linspace(-8, 8, w, dtype=np.float32)[None, :, None]
    img = np.clip(img + grad, 0, 255).astype(np.uint8)
    cv2.fillPoly(img, [poly(1.0)], (200, 205, 208), cv2.LINE_AA, SH)  # rim
    cv2.fillPoly(img, [poly(0.93)], (170, 175, 178), cv2.LINE_AA, SH)  # groove
    cv2.fillPoly(img, [poly(0.84)], (192, 197, 200), cv2.LINE_AA, SH)  # panel
    # rivet + tab for realism
    cv2.circle(img, (int(cx), int(cy)), int(2.2 * s), (150, 155, 158), -1, cv2.LINE_AA)
    cv2.ellipse(img, (int(cx + 6 * s), int(cy)), (int(7 * s), int(3 * s)), 0, 0, 360,
                (160, 165, 168), 2, cv2.LINE_AA)
    n_scratch = 0
    if label == "scratch":
        n_scratch = int(rng.integers(2, 5))
        for _ in range(n_scratch):
            ang = rng.uniform(0, 2 * np.pi)
            off = rng.uniform(-0.5, 0.5) * 0.7 * spec.outer_diameter_mm / 2 * s
            L = rng.uniform(8, 14) * s
            dx, dy = np.cos(ang), np.sin(ang)
            mx, my = cx - dy * off, cy + dx * off
            cv2.line(img, (int(mx - dx * L / 2), int(my - dy * L / 2)),
                     (int(mx + dx * L / 2), int(my + dy * L / 2)),
                     (245, 245, 245), 1, cv2.LINE_AA)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    noise = rng.normal(0, 3, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)

    area_mm2 = float(0.5 * np.sum(r * np.roll(r, -1) * np.sin(2 * np.pi / N_THETA)))
    truth = dict(
        label=label,
        pixels_per_mm=s,
        center_px=[cx, cy],
        major_mm=round(p["major_mm"], 4),
        minor_mm=round(p["minor_mm"], 4),
        angle_rad=round(p["angle_rad"], 4),
        dent_depth_mm=round(p["dent_depth_mm"], 4),
        n_scratches=n_scratch,
        area_mm2=round(area_mm2, 3),
        ovality_mm=round(p["major_mm"] - p["minor_mm"], 4),
        mean_diameter_mm=round((p["major_mm"] + p["minor_mm"]) / 2, 4),
    )
    return img, truth


DEFAULT_PLAN = {"good": 5, "oversize": 3, "oval": 3, "dent": 2, "scratch": 2}


def generate(out: Path, plan=None, seed=42, spec: Spec = None):
    spec = spec or load_spec()
    rng = np.random.default_rng(seed)
    out.mkdir(parents=True, exist_ok=True)
    labels = {}
    i = 0
    for label, n in (plan or DEFAULT_PLAN).items():
        for _ in range(n):
            img, truth = render(spec, label, rng)
            name = f"lid_{i:02d}_{label}.png"
            cv2.imwrite(str(out / name), img)
            labels[name] = truth
            i += 1
    (out / "labels.json").write_text(json.dumps(labels, indent=2))
    return labels


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/samples", type=Path)
    ap.add_argument("--seed", default=42, type=int)
    args = ap.parse_args()
    labels = generate(args.out, seed=args.seed)
    print(f"Wrote {len(labels)} images + labels.json to {args.out}")


if __name__ == "__main__":
    main()

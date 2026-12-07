import cv2
import numpy as np

from lidinspect.config import load_spec
from lidinspect.generator import generate


def test_images_match_ground_truth(tmp_path):
    spec = load_spec()
    labels = generate(tmp_path, plan={"good": 2, "oversize": 1, "oval": 1, "dent": 1, "scratch": 1})
    assert len(labels) == 6
    for name, t in labels.items():
        img = cv2.imread(str(tmp_path / name), cv2.IMREAD_GRAYSCALE)
        assert img is not None and img.shape == (1200, 1200)
        _, bw = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)
        cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cnts, key=cv2.contourArea)
        area_mm2 = cv2.contourArea(c) / spec.pixels_per_mm ** 2
        # measured area must match true area within 1%
        assert abs(area_mm2 - t["area_mm2"]) / t["area_mm2"] < 0.01, name
        if t["label"] in ("good", "oversize", "oval", "scratch"):
            (_, (d1, d2), _) = cv2.fitEllipse(c)
            major, minor = max(d1, d2) / spec.pixels_per_mm, min(d1, d2) / spec.pixels_per_mm
            assert abs(major - t["major_mm"]) < 0.15, name
            assert abs(minor - t["minor_mm"]) < 0.15, name


def test_labels_reflect_spec(tmp_path):
    spec = load_spec()
    labels = generate(tmp_path)
    for t in labels.values():
        out_of_diam = abs(t["mean_diameter_mm"] - spec.outer_diameter_mm) > spec.tol_diameter_mm
        out_of_oval = t["ovality_mm"] > spec.tol_ovality_mm
        if t["label"] in ("good", "scratch"):
            assert not out_of_diam and not out_of_oval
        if t["label"] == "oversize":
            assert out_of_diam
        if t["label"] == "oval":
            assert out_of_oval
        if t["label"] == "dent":
            assert t["dent_depth_mm"] > spec.tol_dent_depth_mm

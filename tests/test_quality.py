import json
from pathlib import Path

import cv2
import pytest

from lidinspect.config import load_spec
from lidinspect.quality import calibrate_from_reference, inspect

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples"
LABELS = json.loads((SAMPLES / "labels.json").read_text())

# Stated accuracy vs ground truth (see README): diameter/axes within 0.20 mm,
# ovality within 0.10 mm, area within 1.0%, dent depth within 0.10 mm.
TOL_DIAM, TOL_OVAL, TOL_AREA, TOL_DENT = 0.20, 0.10, 0.01, 0.10


@pytest.fixture(scope="module")
def results():
    spec = load_spec()
    return {n: inspect(cv2.imread(str(SAMPLES / n)), spec) for n in LABELS}


def test_measurements_match_ground_truth(results):
    for n, t in LABELS.items():
        m = results[n].measurement
        assert abs(m.mean_diameter_mm - t["mean_diameter_mm"]) < TOL_DIAM, n
        assert abs(m.ovality_mm - t["ovality_mm"]) < TOL_OVAL or t["label"] == "dent", n
        assert abs(m.area_mm2 - t["area_mm2"]) / t["area_mm2"] < TOL_AREA, n
        if t["label"] == "dent":
            assert abs(m.dent_depth_mm - t["dent_depth_mm"]) < TOL_DENT, n


def test_classification_accuracy_is_100_percent(results):
    wrong = [(n, t["label"], results[n].primary_defect)
             for n, t in LABELS.items() if results[n].primary_defect != t["label"]]
    assert not wrong, wrong
    for n, t in LABELS.items():
        assert results[n].passed == (t["label"] == "good"), n


def test_result_is_json_serialisable(results):
    d = results["lid_00_good.png"].to_dict()
    assert json.loads(json.dumps(d))["passed"] is True


def test_calibration_from_reference_disc():
    spec = load_spec()
    img = cv2.imread(str(SAMPLES / "lid_00_good.png"))
    scale = calibrate_from_reference(img, LABELS["lid_00_good.png"]["mean_diameter_mm"])
    assert abs(scale - spec.pixels_per_mm) / spec.pixels_per_mm < 0.01

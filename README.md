# Smart Circular Quality Inspection

POC for the Nestlé Brazil challenge: automated dimensional inspection of can lids,
framed as sustainability. Prevent defects at the source, then quantify and recover the
unavoidable metal waste.

> Work in progress. Done: spec config, synthetic lid generator, quality engine.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
```

## Generate synthetic lids

```bash
python -m lidinspect.generator --out data/samples
```

Writes labeled PNGs plus `labels.json` (ground-truth dimensions in mm) to `data/samples/`.

## Inspect lids (quality engine)

```bash
python -m lidinspect.quality data/samples/lid_11_dent.png --json   # one image, JSON result
python -m lidinspect.quality --dir data/samples                    # table for a folder
```

Pipeline: Otsu threshold, outer contour, `fitEllipse` on the convex hull, mm conversion,
then rules against `config/spec.yaml`:

| Defect | Rule |
|---|---|
| oversize | mean diameter outside nominal +/- tolerance |
| oval | major - minor axis > ovality tolerance |
| dent | contour sits inside the fitted ellipse by more than the dent tolerance |
| scratch | many thin bright pixels (vs. local median) on the central panel |

Calibration: the camera is fixed, so the scale is `imaging.pixels_per_mm` in the spec. For another
camera, `calibrate_from_reference(img, known_diameter_mm)` derives it from a disc of known size.

Accuracy on the 15 synthetic samples: pass/fail and defect class 15/15 correct; diameter within
0.20 mm (measured is ~0.1 mm high, from the synthetic edge rendering), ovality within 0.10 mm,
area within 1%, dent depth within 0.10 mm. Limitations: good lids read ~0.08 mm "dent" (pixel
quantisation) so the dent tolerance must stay well above that; scratch threshold is tuned on
synthetic images, real photos will need retuning.

## Tests

```bash
pytest
```

# Smart Circular Quality Inspection

POC for the Nestlé Brazil challenge: automated dimensional inspection of can lids,
framed as sustainability. Prevent defects at the source, then quantify and recover the
unavoidable metal waste.

> Work in progress. Phase 1 (foundation) only: spec config and synthetic lid generator.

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

## Tests

```bash
pytest
```

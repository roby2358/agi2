---
name: opening
description: Reproduce the ex80 clause-opening neuron ablations.
---

Run `just cc-opening` in poyaysis/ex80 with the ex76 checkpoint and ex80 Python dependencies available. This regenerates opening.json.

Run `just cc-slot-units` for the matched delimiter and population interventions in slot_units.json.

Run `just cc-export-ff` to regenerate build/feedforward.json for the standalone simulator from ex81 and ex83.

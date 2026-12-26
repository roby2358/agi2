---
name: opening
description: Reproduce the ex80 clause-opening neuron ablations.
---

Run `just cc-opening` in poyaysis/ex80 with the ex76 checkpoint and ex80 Python dependencies available. This regenerates opening.json.

Run `just cc-slot-units` for the matched delimiter and population interventions in slot_units.json.

Run `just cc-export-ff` to regenerate build/feedforward.json for the standalone simulator from ex81 and ex83.

Use `just cc-common` to rebuild the simulator bridge and score ex84 subsets. See NOTES.md for simulator dependencies.

Run `just cc-boundaries` against the rank-64 simulator to refresh boundaries.json. Use `just cc-test` for agreement with the signed and full ex85 controls. The live `/trace` command uses the bridge from `just cc-bridge`.

Use `just cc-head-controls` to rebuild the ex86 per-head controls or `just cc-head-report` with the current bridge. Run `just cc-test` to compare the joint controls against ex86.

Run `just cc-correction` for ex80c's second-layer comparisons and `just cc-test-correction` to check the parent workbench and the underlying interventions. Use `/steer ~我愛你，你愛 我` in `just chat` for a live comparison.

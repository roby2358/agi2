# ex103 · Preserve the operations

**Hypothesis.** Selecting directions for lower relative intertwining error will also improve assignment over ex102. Keep at least 90% of its incoming energy to prevent a vacuous solution.

[Poem](POEM.md) · [Protocol](../ex101/NOTES.md) · [Measurements](results.json)

Start from ex102. Evaluate every exchange between the 64 retained
directions and the remaining 64 candidates. Accept the largest reduction
in relative error that respects the energy floor. Repeat until no single
exchange helps. Each retained direction keeps its singular scaling.
The search uses construction data alone.

**One exchange helped closure.** Relative error moved from 0.123443 to
0.123241. Incoming energy moved from 3.129 to 3.125. Assignment fell
from 58.52% to 57.96% (paired difference −0.55 points, interval −1.08
to −0.07). Unseen pairs without copying fell from 52.86% to 51.43%.
Six of eight cue probes succeeded, three bridges ranked first and
mapped materials scored 15/28 for dirt and 16/28 for soil.

The search barely moved the basis. This tests a local exchange among
fixed singular vectors. Rotations into other subspaces remain open.

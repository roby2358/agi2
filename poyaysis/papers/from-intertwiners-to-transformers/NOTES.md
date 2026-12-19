# From Intertwiners to Transformers

How can a transformer execute an analogy? Start with the map F that translates a governor into a manager.

1. [ex08](../../ex08/NOTES.md) finds F between two worlds by asking that corresponding actions agree under translation.
2. [ex08a](../../ex08a/NOTES.md) finds F within one kingdom. All seven governors project to the same role.
3. [ex14](../../ex14/NOTES.md) shows how to compile a given F into attention heads and verify its execution.

## Experimental evidence

1. **Discover a correspondence.** [ex08](../../ex08/NOTES.md) fits F
   using paired relation operators and anchors. With eight dimensions and
   three random anchors the clean top-one recovery was 99.97% against
   20.37% for orthogonal Procrustes. With 5% rewiring the corresponding
   scores fell to 8.45% and 8.82%. Names were hidden, relation pairings
   supplied. This demonstrates sensitivity to shared structure.
2. **Find a role inside one world.** [ex08a](../../ex08a/NOTES.md)
   uses the kingdom alone. The smallest orthogonal projection that fixes
   the all-ones vector and commutes with the nine regular relations has
   rank 11. It sends all seven governors to their average. Applying
   *governs* to that vector yields the average of the provinces. Exchanging
   two containment targets preserves every typed degree yet distinguishes
   one region and raises the rank to 16. Including individual visits forces
   rank 41 on all 100 tested graphs.
3. **Execute a correspondence.** [ex14](../../ex14/NOTES.md) compiles
   a full-rank 32-dimensional map into four width-eight heads. Two ring
   alignments disagree at every vertex and both commute with step and
   reflection. External grounding selects an interpretation. The attention
   experiment executes supplied maps. It leaves discovery as a separate
   question.

## Related experiment

**Locate its boundary.** [ex09](../../ex09/NOTES.md) proposes a
   permutation P from typed incidence, then checks PT = TP. In a clean
   repeated graph the global and local errors were zero. Adding unique
   outside links raised global error to .0357 with local error still zero.
   State which relations the symmetry preserves.

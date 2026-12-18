# Ex29 — Compile conversational carryover

Run python3 updates.py compile then python3 updates.py in a new process. Across twelve triples linking a prior question, fragment and full expansion, align each output column with an identical input column. Prefer the fragment on ties. Partition by fragment length. This tie rule assigns “the” to the fragment arbitrarily.

All twelve assertions passed across three topics including unseen maritime and medical terms. After “Who runs the ship?” the harbor fragment retains runs. Adding a designed antecedent gives two readings requiring clarification in all three topics. Explicit designed gives one reading even though the verb was withheld. Clearing history yields zero stale answers in three resets. The caller supplies the active antecedents, reset signal and And cue. Length alone would misread “And the big ship?” as a verb change.

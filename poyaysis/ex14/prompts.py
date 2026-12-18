"""Replay the translation portion of ex13/inspect_heads.interventions."""

import sys
import numpy as np
import torch as t

sys.path.insert(0, "../ex13")
from train import prompts, model

print("GPT parameters", sum(p.numel() for p in model().parameters()))
rng = t.Generator().manual_seed(459)
# Sampling positions and distractors is independent of the source IDs.
data = {}
for name, clean in [("clean", True), ("distractor", False)]:
    x = prompts(t.full((256,), -1), 3, rng, clean)
    data[name] = x.numpy()
np.savez("results/templates.npz", **data)

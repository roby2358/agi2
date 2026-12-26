"""Read the numerical snapshot once. No inference executable is loaded."""

from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
V, D, T = 384, 128, 128


class Constants:
    def __init__(self):
        self.vocab = json.loads((ROOT / "../../ex76/config.json").read_text())["vocab"]
        self.ids = {c: i for i, c in enumerate(self.vocab)}
        self.stops = {self.ids[c] for c in "~，。！？\n"}
        self.ignore = self.stops | {1, self.ids[" "]}
        with (ROOT / "build/constants.bin").open("rb") as f:

            def take(*shape):
                return np.fromfile(f, dtype="d", count=int(np.prod(shape))).reshape(
                    shape
                )

            self.identity = take(V, D)
            self.express = take(V, D)
            self.bias = take(T, V)
            self.lag = take(3, T, T)
            self.group = np.append(take(V).astype(int), 16)
            self.topic = take(V).astype(int)
            self.memory = []
            for _ in range(2):
                prev, curr, literal = take(V, V), take(V, V), take(V, D)
                left, right, center = take(512), take(512), take(16, D)
                # Expand each character's correction once, before any history scan.
                approx = center[self.group[:V]] + take(V, 8) @ take(8, D)
                self.memory.append(
                    SimpleNamespace(
                        prev=prev,
                        curr=curr,
                        literal=literal,
                        left=left,
                        right=right,
                        approx=approx,
                    )
                )
            self.routes = take(2, 2, D, D)
            self.basis = take(65, D)
            self.restore = take(D)
            self.context = [
                (take(65, 65), take(65, 65), take(64, 65)) for _ in range(2)
            ]
            self.theme = take(17, V)
            self.query, self.key = take(D, D), take(D, D)
            self.rules = [
                take((V + 1) ** 2 if 10 <= i < 20 else V + 1) for i in range(25)
            ]
            if f.read(1):
                raise ValueError("Unexpected snapshot layout")

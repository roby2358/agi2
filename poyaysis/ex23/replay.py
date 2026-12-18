"""Standalone inference. Requires NumPy and the bundle, no solver or compiler."""

import json, hashlib
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent


def load():
    meta = json.loads((ROOT / "manifest.json").read_text())
    for name, field in (("heads", "base_sha256"), ("wolf", "adapter_sha256")):
        if (
            hashlib.sha256((ROOT / (name + ".npz")).read_bytes()).hexdigest()
            != meta[field]
        ):
            raise ValueError("Artifact mismatch: " + name)
    with np.load(ROOT / "heads.npz", allow_pickle=False) as arrays:
        models = {}
        for name, (info, src, dst) in json.loads(str(arrays["manifest"])).items():
            w = {
                k: arrays[name + "_" + k]
                for k in ("Q", "K", "V", "O", "payload", "keys", "queries", "readout")
            }
            models[name] = Head(w, src, dst)
    with np.load(ROOT / "wolf.npz", allow_pickle=False) as adapter:
        models[meta["target"]].adapter = (adapter["A"], adapter["B"])
    return models


class Head:
    def __init__(self, w, src, dst):
        self.w = w
        self.src = src
        self.dst = dst
        self.O = np.concatenate(w["O"], axis=1)
        self.adapter = None

    def values(self, hard=False):
        # For every basis input, attend to that token and the final query.
        w = self.w
        tokens = w["payload"] + w["keys"][0]
        q = w["queries"][0]
        sequence = np.stack((tokens, np.broadcast_to(q, tokens.shape)), axis=1)
        logits = np.einsum(
            "hk,nhlk->nhl", w["Q"] @ q, sequence[:, None] @ w["K"].transpose(0, 2, 1)
        ) / np.sqrt(w["K"].shape[1])
        probs = np.exp(logits - logits.max(-1, keepdims=True))
        probs /= probs.sum(-1, keepdims=True)
        if hard:
            probs = np.eye(2)[logits.argmax(-1)]
        pooled = np.einsum("nhl,nld->nhd", probs, sequence)
        return np.einsum("hvd,nhd->nhv", w["V"], pooled).reshape(len(tokens), -1)

    def matrix(self, rank=0, hard=False):
        h = self.values(hard)
        out = h @ self.O.T
        if rank:
            a, b = self.adapter
            if not 1 <= rank <= len(a):
                raise ValueError("Invalid rank")
            out += (h @ a[:rank].T) @ b[:, :rank].T
        return self.w["readout"] @ out.T

    def query(self, name, rank=0):
        scores = self.matrix(rank)[: len(self.dst), self.src.index(name)]
        if scores.max() < 1e-7 or np.isclose(scores, scores.max()).sum() != 1:
            return None
        return self.dst[scores.argmax()]

    def slots(self, items):
        return tuple(items[i] for i in self.matrix().argmax(axis=1))


if __name__ == "__main__":
    models = load()
    head = models["leadership"]
    print("Kingdom → pack → fleet:", models["kingdom-fleet"].query("king"))
    print("Passive:", models["passive"].slots(("Starbuck", "command", "Ahab", False)))
    print(
        "Follow-up:",
        models["followup"].slots(("governor", "corporation", "hospital"))[:2],
    )
    for label, r in [
        ("Base", 0),
        ("Rank one", 1),
        ("Full correction", len(head.adapter[0])),
        ("Rollback", 0),
    ]:
        print(label, dict((n, head.query(n, r)) for n in head.src))

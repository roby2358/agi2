"""Frozen attention on column vectors. Batch inputs store tokens as rows."""

import numpy as np


def compile_maps(
    maps,
    relations,
    source,
    readout,
    width=8,
    addresses=6,
    budget=None,
    margin=20,
    dtype=np.float64,
):
    n = len(source)
    groups = len(maps)
    null = int(groups > 1)
    k = addresses + null
    start = 2 * n + k
    d = start + groups * addresses
    eye = np.eye(d, dtype=dtype)
    heads = []
    specs = []
    for g, f in enumerate(maps):
        u, s, v = np.linalg.svd(f)
        rank = int(np.linalg.matrix_rank(f))
        q = np.zeros((k, d))
        for j in range(groups * addresses):
            q[j % addresses if j // addresses == g else -1, start + j] = (
                margin * np.sqrt(k)
            )
        for lo in range(0, rank, width):
            if budget is not None and lo >= budget * width:
                break
            hi = min(lo + width, rank)
            scale = np.sqrt(s[lo:hi, None])
            value = np.zeros((width, d))
            out = np.zeros((d, width))
            value[: hi - lo, :n] = scale * v[lo:hi]
            out[n : 2 * n, : hi - lo] = (scale * u[:, lo:hi].T).T
            heads.append((q, eye[2 * n : start], value, out))
            specs.append(dict(group=g, components=[lo, hi], rank=hi - lo))
    weights = {
        key: np.array(block, dtype=dtype) for key, block in zip("QKVO", zip(*heads))
    }
    weights.update(
        payload=source.astype(dtype) @ eye[:n],
        keys=eye[2 * n : start],
        queries=eye[start:],
        readout=readout.astype(dtype) @ eye[n : 2 * n],
    )
    manifest = dict(
        d=d,
        width=width,
        addresses=addresses,
        margin=margin,
        heads=specs,
        blocks=dict(
            source=[0, n], target=[n, 2 * n], keys=[2 * n, start], queries=[start, d]
        ),
        parameters=sum(a.size for a in weights.values()),
    )
    return Frozen(weights, manifest, relations)


class Frozen:
    def __init__(self, w, manifest, relations):
        self.w = w
        self.info = manifest
        self.relations = relations

    def ov(self):
        n = len(self.w["payload"])
        return self.w["O"][:, n : 2 * n] @ self.w["V"][:, :, :n]

    def forward(self, payload, addresses, requested, group=0, hard=False):
        # Only the final causal position is needed. Addresses follow tokens.
        w = self.w
        batch, count, n = payload.shape
        a = self.info["addresses"]
        null = len(w["keys"]) > a
        x = np.zeros((batch, count + 1 + null, self.info["d"]), dtype=w["Q"].dtype)
        x[:, :count] = w["keys"][addresses]
        x[:, :count, :n] = payload
        if null:
            x[:, count] = w["keys"][-1]
        x[:, -1] = w["queries"][group * a + requested]
        if hard:
            pos = (np.asarray(addresses) == np.asarray(requested)[..., None]).argmax(-1)
            active = (
                np.array([h["group"] for h in self.info["heads"]])
                == np.asarray(group)[..., None]
            )
            att = np.eye(x.shape[1], dtype=x.dtype)[
                np.where(active, pos[..., None], count)
            ]
            att = np.broadcast_to(att, (batch, len(w["Q"]), x.shape[1]))
        else:
            q = x[:, None, -1:] @ w["Q"].transpose(0, 2, 1)
            keys = x[:, None] @ w["K"].transpose(0, 2, 1)
            logits = (q @ keys.swapaxes(-1, -2)).squeeze(2) / float(
                np.sqrt(keys.shape[-1])
            )
            att = np.exp(logits - logits.max(-1, keepdims=True))
            att /= att.sum(-1, keepdims=True)
        pooled = att @ x
        values = w["V"] @ pooled[..., None]
        writes = (w["O"] @ values)[..., 0]
        result = x[:, -1] + writes.sum(1)
        return (
            result[:, n : 2 * n],
            result @ w["readout"].T,
            att,
            writes[:, :, n : 2 * n],
        )

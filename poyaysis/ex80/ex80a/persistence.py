"""Test direct cue effects against total effects on paired free continuations."""

import json
from semantic import (
    ROOT,
    PAIRS,
    Daughter,
    torch,
    stimuli,
    CUE,
    trace,
    difference,
    summarize,
    np,
)


def sample(m, prefix, seed):
    ids = prefix
    rng = torch.Generator().manual_seed(seed)
    for _ in range(24):
        logits = m.forward(ids)[:, -1]
        logits[:, 1] = -torch.inf
        noise = torch.rand(
            (len(ids) // 2, len(m.vocab)), generator=rng, dtype=logits.dtype
        )
        step = (logits / 0.85 - noise.log().neg().log().repeat_interleave(2, 0)).argmax(
            1
        )
        ids = torch.cat([ids, step[:, None]], 1)
    return ids


def probe(m, prefix, pair, seed):
    ids = sample(m, prefix, seed)
    targets = m.encode(pair[0][1:] + pair[1][1:])

    def vocab(x):
        state = trace(m, m.embed[x], None)[:, CUE + 1 :]
        return state @ m.unembed[targets].T + m.W["bias"][CUE + 1 : x.shape[1], targets]

    def windows(x):
        return x.reshape(-1, 4, 6).mean(-1).numpy()

    z = vocab(ids)
    total = difference(z)
    swap = ids.clone()
    swap[:, CUE] = ids[:, CUE].reshape(-1, 2).flip(1).flatten()
    held = (total - difference(vocab(swap))) / 2
    token = ids[:, CUE + 1 :, None] == torch.tensor(targets)
    count = token[:, :, :3].sum(-1) - token[:, :, 3:].sum(-1)
    return (
        windows(total),
        windows(held),
        windows((count[::2] - count[1::2]).double() / 2),
    )


@torch.inference_mode()
def main():
    m = Daughter.load("../ex76")
    base = stimuli(m, 96)[:, 0, :, : CUE + 1].copy()
    rows = []
    for i, pair in enumerate(PAIRS):
        base[:, :, CUE] = m.encode(pair[0][0] + pair[1][0])
        rows.append(probe(m, torch.tensor(base.reshape(-1, CUE + 1)), pair, 8050 + i))
        print(pair, rows[-1][0].mean(0), flush=True)
    results = {
        name: summarize(x)
        for name, x in zip(["free", "fixed_suffix", "token_rate"], zip(*rows))
    }
    for name, r in results.items():
        print(name, r["mean"], r["ci"])
    (ROOT / "persistence.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Extra region test. Overlay two functions per entity and explicit missing slots."""

import json

from train import OUT, get_context, model, np, prompts, t, world


def trial(seed):
    ids, _graph, _pair, splits, table = world(seed, "E")
    t.manual_seed(seed)
    g = t.Generator().manual_seed(seed + 700)
    net = model()
    opt = t.optim.AdamW(net.parameters(), lr=0.0003, fused=True)
    # Each node supports two function queries shared across all regions.
    # Issue a separate cross-world query for each function, tagged 64 or 65.
    # One visible and one latent exception per region, sampled independently of names.
    rng = np.random.default_rng(seed + 900)
    exceptions = np.zeros((32, 2), int)
    for r in range(8):
        for kind, k in enumerate(rng.choice(8, 2, replace=False), 1):
            exceptions[4 * r + k // 2, k % 2] = kind
    classes = t.tensor(exceptions[ids[0].argsort()])

    def queries(a, j):
        kind = classes[a, j]
        y = table[a, 3]
        x = t.stack([a, 64 + j, 66 + (kind == 1).long(), t.full_like(a, 68)], 1)
        return x, t.where(kind == 0, y, 71), kind

    for step in range(1500):
        a = t.randint(64, (32,), generator=g)
        op = t.randint(2, (32,), generator=g)
        x = prompts(a, op, g)
        b = t.tensor(splits[0][:20])[t.randint(20, (32,), generator=g)]
        z, y, _ = queries(b, t.randint(2, (32,), generator=g))
        target = t.cat([table[a, op], y])
        loss = t.nn.functional.cross_entropy(net(t.cat([x, z]))[:, -1], target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    rows = []
    with t.no_grad():
        for split, idx in zip(["train", "val", "test"], splits):
            a = t.tensor(idx[: len(idx) // 2]).repeat_interleave(2)
            j = t.arange(len(a)) % 2
            x, y, kind = queries(a, j)
            pred = net(x)[:, -1].argmax(1)
            for i in range(len(a)):
                rows.append(
                    {
                        "split": split,
                        "source": int(a[i]),
                        "function": int(j[i]),
                        "kind": int(kind[i]),
                        "answer": int(y[i]),
                        "pred": int(pred[i]),
                    }
                )
    (OUT / f"exception{seed}.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    with get_context("fork").Pool(5) as pool:
        pool.map(trial, range(5))

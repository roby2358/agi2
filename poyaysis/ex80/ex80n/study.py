"""Cross two phonetic inputs with two fixed host identities on matched histories."""

from pathlib import Path
from itertools import combinations
import json
import numpy as np
from daughter import Daughter, rms_norm, torch
from report import VOCAB, FINAL, TONE, LETTER

CUE = 9
N = 48
SEED = 801401


def groups(model):
    d = model.W["descriptors"].numpy()
    return [
        (a, b)
        for a, b in combinations(np.flatnonzero(LETTER).tolist(), 2)
        if FINAL[a] != FINAL[b]
        and np.array_equal(d[:96, a], d[:96, b])
        and not np.array_equal(d[96:, a], d[96:, b])
    ]


def backgrounds(model):
    poems = json.loads(Path("../ex80m/results.json").read_text())["samples"]
    rows = []
    for text, _ in poems:
        ids = model.encode(text)
        # Keep one intact prefix per poem up to the first eligible slot.
        for i in range(CUE - 1, len(ids) - 2):
            if np.all(LETTER[ids[i : i + 3]]) and 0 not in ids[: i + 3]:
                rows.append([0] + ids[i - CUE + 1 : i + 3])
                break
    return np.array(rows)[np.random.default_rng(SEED).permutation(len(rows))]


def masks(rows, pair):
    available = np.broadcast_to(LETTER, (len(rows), len(LETTER))).copy()
    available[np.arange(len(rows))[:, None], rows] = False
    available[:, pair] = False
    return np.stack([available & (FINAL == FINAL[c]) for c in pair], 1)


def states(m, x):
    w = m.W
    for layer in range(2):
        h = rms_norm(x)
        add = 0
        for i in range(2):
            key = f"layers.{layer}.heads.{i}"
            a = m._scores(h, key, i).softmax(-1)
            add = add + a @ (h @ w[key + ".v"].T) @ w[key + ".o"].T
        x = x + add
        x = (
            x
            + (rms_norm(x) @ w[f"layers.{layer}.first"].T).relu()
            @ w[f"layers.{layer}.second"].T
        )
    return rms_norm(x)


def intervene(m, rows, pair):
    # Batch order is history, host, donor. Diagonal cells are natural inputs.
    ids = torch.tensor(rows).repeat_interleave(4, 0)
    host, donor = (
        torch.tensor([[a, b] for a in pair for b in pair]).repeat(len(rows), 1).T
    )
    ids[:, CUE] = host
    x = m.embed[ids]
    w = m.W
    sound = (w["input.meaning"][:, 96:] @ w["descriptors"][96:]).T
    x[:, CUE] += sound[donor] - sound[host]
    return ids, x


def gaps(logits, mask):
    z = logits.reshape(len(mask), 2, 2, logits.shape[1], -1)

    def mass(i):
        return z.masked_fill(~mask[:, i, None, None, None, :], -torch.inf).logsumexp(-1)

    odds = mass(0) - mass(1)
    return (odds[:, :, 0] - odds[:, :, 1]).numpy()


def evaluate(m, base, pair, stop):
    rows = base.copy()
    rows[:, CUE] = pair[0]
    mask = masks(rows, pair)
    ok = mask.any(2).all(1)
    rows, mask = rows[ok][:N], torch.tensor(mask[ok][:N])
    if len(rows) < N:
        return None
    if stop:
        rows[:, CUE + 1] = m.id["。"]
    ids, x = intervene(m, rows, pair)
    w = m.W
    pre = rms_norm(x[:, CUE:])
    h = states(m, x)[:, CUE:]
    bias = w["bias"][CUE : rows.shape[1]]
    reduced = w["output.word"] + w["output.meaning"][:, :96] @ w["descriptors"][:96]
    results = {}
    for label, z in [
        ("full", h @ m.unembed.T),
        ("no_sound", h @ reduced),
        ("embedding", pre @ m.unembed.T),
    ]:
        diff = gaps(z + bias, mask)
        results[label] = diff.mean((0, 1)).tolist()
        if label == "full":
            results["by_host"] = diff.mean(0)[:, 0].tolist()
            results["histories"] = diff.mean(1).tolist()
    a, b = pair
    return dict(
        chars=VOCAB[a] + VOCAB[b],
        finals=FINAL[[a, b]].tolist(),
        tones=TONE[[a, b]].tolist(),
        **results,
    )


def interval(x):
    x = np.asarray(x)
    rng = np.random.default_rng(SEED + 1)
    boot = x[rng.integers(len(x), size=(10000, len(x)))].mean(1)
    return [x.mean(), *np.quantile(boot, [0.025, 0.975]).tolist()]


def summary(rows):
    d = np.array([r["full"] for r in rows])
    reduced = np.array([r["no_sound"] for r in rows])
    return dict(
        now=interval(d[:, 0]),
        one=interval(d[:, 1]),
        two=interval(d[:, 2]),
        now_minus_two=interval(d[:, 0] - d[:, 2]),
        no_sound=interval(reduced[:, 0]),
        interaction=interval(d[:, 0] - reduced[:, 0]),
        embedding=interval([r["embedding"][0] for r in rows]),
    )


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../../ex76")
    base = backgrounds(m)
    pairs = groups(m)
    print(len(base), "backgrounds", len(pairs), "pairs")
    rows = []
    skipped = []
    for pair in pairs:
        row = evaluate(m, base, pair, False)
        if row is None:
            skipped.append(m.decode(pair))
        else:
            rows.append(row)
    # A disjoint sensitivity set picked in vocabulary order, without consulting scores.
    used = set()
    independent = []
    for row in rows:
        if used.isdisjoint(row["chars"]):
            used.update(row["chars"])
            independent.append(row)
    stats = {"all": summary(rows), "disjoint": summary(independent)}
    print(len(rows), "eligible", len(independent), "disjoint", skipped)
    print(stats)
    print("negative", sum(r["full"][0] < 0 for r in rows))
    output = dict(
        stats=stats,
        skipped=skipped,
        disjoint=[r["chars"] for r in independent],
        rows=rows,
    )
    Path("results.json").write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

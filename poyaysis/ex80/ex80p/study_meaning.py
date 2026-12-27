"""Exchange nonphonetic input descriptors and trace the ex80o relay."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
from study import CUE, N, LETTER, VOCAB, backgrounds, interval, states
from trace_sound import END, Daughter, gaps, rms_norm, synthetic, torch, trace
from relay import route_states


def eligible(m, pair):
    a, b = pair
    d = m.W["descriptors"]
    return torch.equal(d[96:, a], d[96:, b]) and not torch.equal(d[:96, a], d[:96, b])


def manual(m):
    out = {}
    for line in Path("pairs.txt").read_text().splitlines():
        pair, left, right = line.split()
        assert len(set(pair + left + right)) == 8 and set(pair + left + right) <= set(
            m.vocab
        )
        if eligible(m, m.encode(pair)):
            out[pair] = (left, right)
        else:
            print("Excluded", pair)
    return out


def neighborhoods(m):
    # Select opposite extremes of the same cosine contrast over the first block.
    d = torch.nn.functional.normalize(m.W["descriptors"][:96].T, dim=1)
    rows = {}
    for a, b in combinations(np.flatnonzero(LETTER).tolist(), 2):
        if not eligible(m, (a, b)):
            continue
        score = d @ (d[a] - d[b])
        ok = LETTER.copy()
        ok[[a, b]] = False
        idx = np.flatnonzero(ok)
        ranked = idx[np.argsort(score.numpy()[idx], kind="stable")]
        rows[m.decode([a, b])] = (
            m.decode(ranked[-3:].tolist()),
            m.decode(ranked[:3].tolist()),
        )
    return rows


def inputs(m, base, pair, targets, stop):
    rows = base[:, : END + 1].copy()
    rows[:, CUE] = pair[0]
    visible = np.zeros((len(rows), len(m.vocab)), dtype=bool)
    visible[np.arange(len(rows))[:, None], rows] = True
    visible[:, pair] = True
    possible = np.zeros((2, len(m.vocab)), dtype=bool)
    for i, chars in enumerate(targets):
        possible[i, m.encode(chars)] = True
    available = possible[None] & ~visible[:, None]
    keep = available.any(-1).all(-1)
    rows, mask = rows[keep][:N], torch.tensor(available[keep][:N])
    assert len(rows) == N
    if stop:
        rows[:, CUE + 1] = m.id["。"]
    ids = torch.tensor(rows).repeat_interleave(4, 0)
    host, donor = torch.tensor([[a, b] for a in pair for b in pair]).repeat(N, 1).T
    ids[:, CUE] = host
    w = m.W
    features = (w["input.meaning"][:, :96] @ w["descriptors"][:96]).T
    x = m.embed[ids]
    x[:, CUE] += features[donor] - features[host]
    return ids, x, mask


def evaluate(m, x, mask, detail):
    def score(state):
        logits = rms_norm(state) @ m.unembed.T + m.W["bias"][END]
        return gaps(logits, mask)[:, :, 0]

    results = {}
    for key, state in route_states(m, x):
        results[key] = float(score(state).mean())
    if detail:
        for key, state in trace(m, x):
            diff = score(state)
            if key == "intact":
                assert abs(results[key] - diff.mean()) < 1e-12
                results["host0"], results["host1"] = diff.mean(0).tolist()
            results[key] = float(diff.mean())
        assert abs(results["both_layers"]) < 1e-12
    return results


def summarize(rows):
    intact = np.array([r["intact"] for r in rows.values()])
    losses = {}
    for k in next(iter(rows.values())):
        if k not in ("intact", "host0", "host1"):
            loss = intact - np.array([r[k] for r in rows.values()])
            losses[k] = dict(ci=interval(loss), positive=int((loss > 0).sum()))
    return dict(
        ci=interval(intact), positive=int((intact > 0).sum()), losses=losses, rows=rows
    )


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../../ex76")
    base = backgrounds(m)
    random = synthetic(m)
    hand = manual(m)
    out = {}
    for setting, windows, targets in [
        ("poems", base, hand),
        ("letters", random, hand),
        ("stop", random, hand),
        ("geometry", base, neighborhoods(m)),
    ]:
        rows = {}
        for key, groups in targets.items():
            _, x, mask = inputs(m, windows, m.encode(key), groups, setting == "stop")
            rows[key] = evaluate(m, x, mask, setting != "geometry")
        report = summarize(rows)
        report["targets"] = targets
        out[setting] = report
        print(setting, len(rows), report["ci"], report["positive"])
        for key in [
            "00.1",
            "01.1",
            "10.1",
            "11.1",
            "L0H1.write",
            "L1H0.write",
            "L1H1.cue",
        ]:
            if key in report["losses"]:
                print(key, report["losses"][key])
    Path("results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

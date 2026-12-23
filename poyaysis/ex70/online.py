"""One bounded discovery stream per process. Test only after freezing."""

import json
import resource
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import islice
from engine import (
    Batch,
    BASE,
    HERE,
    np,
    errors,
    moments,
    propose,
    randomized,
    select,
    solve,
)

CACHE = HERE / "cache"
ARMS = ("token", "uniform", "geometric", "predictive", "shared", "random")
SEEDS = (700, 701, 702)


def stream(seed):
    return indexed_stream(seed, HERE)


def indexed_stream(seed, directory):
    split = json.loads((directory / "splits.json").read_text())
    order = np.random.default_rng(seed).permutation(5000).tolist() + list(
        range(5000, 5500)
    )
    with (directory / "cache/data.txt").open("rb") as f:
        offsets = []
        for i in range(5500):
            offsets.append(f.tell())
            f.readline()
        ids = split["train"] + split["test"]
        for i in order:
            f.seek(offsets[i])
            yield ids[i], np.fromstring(f.readline(), dtype="i", sep=" ")


def fit(rows, heads):
    batch = Batch(rows)
    return solve(moments(batch.features(heads), batch.y))


def proposals(mode, round_id, seed, scan, heads, loss):
    if mode == "token":
        return [], {}
    path = CACHE / f"proposals_{seed}_{round_id}.json"
    if mode == "random":
        saved = json.loads(path.read_text())
        return randomized(saved, seed * 100 + round_id), {}
    candidates, info = propose(scan, heads, loss, mode, seed, round_id)
    if mode == "predictive":
        path.write_text(json.dumps(candidates))
    return candidates, info


def signature(head):
    return [head["born"], head["n"], head["row"], head["offset"]]


def update(history, scan, val, heads, candidates):
    fit_batch = Batch((history + scan.rows)[-200:])
    pool = heads + candidates
    train = fit_batch.features(pool)
    valid = val.features(pool)
    picks, before, after, trials = select(
        moments(train, fit_batch.y), moments(valid, val.y), len(heads), len(candidates)
    )
    chosen = [pool[i] for i in picks]
    info = {
        "initial": before,
        "selected": after,
        "trials": trials,
        "feature_bytes": train.nbytes + valid.nbytes,
        "bank": [signature(h) for h in chosen],
        "proposals": [
            signature(h) + [h["error"], len(h["coef"][0]), h["quarter"]]
            for h in candidates
        ],
    }
    return chosen, info


def train(mode, seed, rounds):
    start = time.monotonic()
    cpu = time.process_time()
    data = stream(seed)
    history = list(islice(data, 200))
    heads = []
    w = fit(history, heads)
    traces = []
    for rnd in range(1, rounds + 1):
        scan = Batch(list(islice(data, 80)))
        loss = errors(scan.features(heads), scan.y, w)
        candidates, signals = proposals(mode, rnd, seed, scan, heads, loss)
        val = Batch(list(islice(data, 20)))
        heads, record = update(history, scan, val, heads, candidates)
        history = (history + scan.rows + val.rows)[-200:]
        w = fit(history, heads)
        record.update(signals, scan=float(loss.mean()), positions=len(loss))
        traces.append(record)
        if rnd in (3, 23, 48):
            record.update(
                wall=time.monotonic() - start,
                cpu=time.process_time() - cpu,
                rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            )
            print(seed, mode, rnd, len(heads), round(record["wall"], 2), flush=True)
    return history, heads, w, traces, data


def scores(z, y, w):
    parts = []
    for i in range(0, len(y), 2048):
        target = y[i : i + 2048]
        pred = z[i : i + 2048] @ w
        actual = pred[np.arange(len(pred)), target]
        rank = (pred > actual[:, None]).sum(axis=1)
        for j in np.flatnonzero((pred == actual[:, None]).sum(axis=1) > 1):
            rank[j] += np.sum(pred[j, : target[j]] == actual[j])
        loss = 1 + np.einsum("ij,ij->i", pred, pred) - 2 * actual
        parts.append(np.column_stack((loss, rank == 0, rank < 5, np.ones(len(target)))))
    return np.vstack(parts)


def evaluate(data, history, heads, w):
    train = Batch(history)
    z = train.features(heads)
    keep = [np.delete(np.arange(z.shape[1]), BASE + i) for i in range(len(heads))]
    drops = [solve(moments(z[:, ix], train.y)) for ix in keep]
    paired = []
    removal = np.zeros(len(heads))
    for _ in range(10):
        batch = Batch(list(islice(data, 50)))
        a = batch.features(heads)
        total = scores(a, batch.y, w)
        cut = np.repeat(
            [(len(s) + 3) // 4 for _, s in batch.rows],
            np.diff(np.r_[batch.start, len(a)]),
        )
        opening = total * (batch.pos < cut)[:, None]
        paired.append(
            np.add.reduceat(np.column_stack((total, opening)), batch.start, axis=0)
        )
        for i, ix in enumerate(keep):
            removal[i] += errors(a[:, ix], batch.y, drops[i]).sum() - total[:, 0].sum()
    assert next(data, None) is None
    pairs = np.vstack(paired)
    return pairs, (removal / pairs[:, 3].sum()).tolist()


def run(mode, seed, rounds):
    history, heads, w, trace, data = train(mode, seed, rounds)
    if rounds != 48:
        return
    name = f"{mode}_{seed}"
    np.savez(CACHE / f"{name}.npz", w=w, heads=json.dumps(heads))
    with np.load(CACHE / f"{name}.npz") as model:
        sample = Batch(history[-1:])
        np.testing.assert_allclose(
            sample.features(heads) @ w,
            sample.features(json.loads(str(model["heads"]))) @ model["w"],
        )
    paired, removal = evaluate(data, history, heads, w)
    np.save(CACHE / f"{name}.npy", paired)
    (CACHE / f"{name}.json").write_text(
        json.dumps({"trace": trace, "removal": removal})
    )
    print(name, "tested", paired.sum(axis=0)[:3] / paired[:, 3].sum(), flush=True)


def task(mode, seed, rounds):
    run(mode, seed, rounds)
    if mode == "predictive":
        run("random", seed, rounds)


def main():
    if sys.argv[1] == "pilot":
        for mode in ("predictive", "geometric"):
            task(mode, 700, 3)
        return
    if sys.argv[1] == "shared":
        with ProcessPoolExecutor(max_workers=3) as pool:
            list(pool.map(run, ["shared"] * 3, SEEDS, [48] * 3))
        return
    assert sys.argv[1] == "full"
    with ProcessPoolExecutor(max_workers=12) as pool:
        jobs = [
            pool.submit(task, mode, seed, 48) for seed in SEEDS for mode in ARMS[:-1]
        ]
        for job in jobs:
            job.result()


if __name__ == "__main__":
    main()

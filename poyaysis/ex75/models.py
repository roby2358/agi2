import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
sys.path.insert(0, str(HERE.parent / "ex71"))
sys.path.insert(0, str(HERE.parent / "ex70"))
import engine
import run71
from engine import np
from engine import Batch as Batch, TOK as TOK
from ex59.decoding import pick as pick

SEEDS = run71.SEEDS
MODES = {"F": "uniform", "random": "uniform_random", "shuffle": "uniform"}
NAMES = ["one", "suffix", *MODES]


def permute(p):
    engine.X[:] = engine.X[p]
    engine.GRAM[:] = engine.GRAM[np.ix_(p, p)]


def fit(name, seed):
    if name == "shuffle":
        p = np.random.default_rng([75, seed]).permutation(len(engine.X))
        permute(p)
        try:
            return run71.train(MODES[name], seed, 48)
        finally:
            permute(np.argsort(p))
    return run71.train(MODES[name], seed, 48)


def train(job):
    name, seed = job
    _, heads, w, traces, _ = fit(name, seed)
    np.savez(CACHE / f"{name}{seed}.npz", w=w, heads=json.dumps(heads))
    return f"{name}{seed}", dict(
        failed=480 - sum(len(t["proposals"]) for t in traces),
        width_rank=[[h["n"], len(h["coef"][0])] for h in heads],
    )


if __name__ == "__main__":
    with ProcessPoolExecutor(9) as pool:
        stats = dict(pool.map(train, [(m, s) for m in MODES for s in SEEDS]))
    Path("heads.json").write_text(json.dumps(stats, indent=1) + "\n")

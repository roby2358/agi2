"""Time individual discovery operations on the real ex64 windows."""
import json
import time

import torch as t
import run
from tensors import window_basis


def measure(name, fn, *args, **kwargs):
    t.cuda.synchronize()
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    t.cuda.synchronize()
    print(name, round(1000 * (time.perf_counter() - start), 2), 'ms', flush=True)
    return result


@t.no_grad()
def main():
    t.set_num_threads(3)
    tok, x, u, *_ = run.load()
    train, _, _ = run.sample(tok, json.loads((run.BASE / 'results.json').read_text()))
    x, u = [t.as_tensor(a, device='cuda', dtype=t.float64) for a in (x, u)]
    h = t.cat([v for _, v, _ in run.batches(train[:500], x, u, 32, True)])
    w = run.windows(train[:500], h)
    for _ in range(2):
        _, s, b = measure('svd', t.linalg.svd, w, full_matrices=False)
        print((s > 1e-9).sum(-1).unique(return_counts=True))
        print("relative singular value counts", [(e, int((s[:, -1] <= s[:, 0] * 10**e).sum())) for e in range(-4, -10, -1)])
        z = w @ (b.mT * (s > 1e-9)[:, None, :])
        ts = t.stack([z[:, d:].mT @ z[:, :-d] for d in (1, 2)], 1)
        gram = (ts @ ts.mT + ts.mT @ ts).cumsum(1)
        measure('eigh', t.linalg.eigh, gram)
        measure('window Gram eigh', t.linalg.eigh, w @ w.mT)
        approx, basis = measure('optimized basis', window_basis, w)
        valid = s > 1e-9
        assert t.equal(valid, approx > 1e-9)
        reference = b.mT * valid[:, None, :]
        basis = basis * valid[:, None, :]
        error = (basis @ basis.mT - reference @ reference.mT).abs().max().item()
        print('max span projector error', error)
        assert error < 1e-8


if __name__ == '__main__':
    main()

"""Independent replication of the post hoc restricted-choice test."""

from train import get_context, run

if __name__ == "__main__":
    with get_context("fork").Pool(10) as pool:
        pool.map(run, [(s, k) for s in range(5, 10) for k in "AD"])

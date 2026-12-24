"""Fit ex80's repair procedure with fixed and input-dependent head roles."""

from concurrent.futures import ProcessPoolExecutor
from forest import develop

# Mask 10 assigns voting to the two broad heads. The fifth argument
# allows local voting when peak mass is below the specified threshold.
FIXED = [256, 1, 1, 10]
ADAPTIVE = [256, 1, 1, 10, 0.5]
CHANNELS = [*ADAPTIVE, 1]


def develop_adaptive():
    with ProcessPoolExecutor(2) as pool:
        jobs = [
            pool.submit(develop, name, setting)
            for name, setting in (("adaptive", ADAPTIVE), ("channels", CHANNELS))
        ]
        for j in jobs:
            j.result()


if __name__ == "__main__":
    develop_adaptive()

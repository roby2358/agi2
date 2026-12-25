---
name: intertwiner
description: Reproduce the ex84 compressed attention and causal intervention study.
---

In poyaysis/ex84 run `just cc-intertwine` with ex76's checkpoint and
ex80's dependencies. Run `just test` to check the compiled operators.
Use `just cc-controls` to fit and score the current-state linear control after the main run.
Use `just cc-wide` for the rank-64 random baselines.
Use `just cc-floor` to compare the reduced operators on the ex80 review passages.

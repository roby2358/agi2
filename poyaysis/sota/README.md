# Poyaysis · SOTA

Start from the repository root with `./poyaysis/sota/run.sh`. Type `/help` or paste lines from [sample.txt](sample.txt). To watch the entire run, use `./poyaysis/sota/run.sh < poyaysis/sota/sample.txt`. Requires Python 3.11+ with NumPy and the adjacent experiment artifacts. Set PYTHON to select an interpreter. No model download, training or network access is needed.

## Try changing the evidence

```text
> Who in an expedition is like a king?
+ Tied — captain or scientist. Try /ask.
> kingdom | A king appoints a governor.
> expedition | A captain appoints a coordinator.
> Who in an expedition is like a king?
+ Captain. Shared — appoints, leads.
> Why?
> /undo
> Who in an expedition is like a king?
+ Tied — captain or scientist. Try /ask.
```

Use `/facts expedition` to see what survived. Each teaching line is atomic. Facts last until reset or exit. A world can hold 64 distinct facts. Give a source explicitly if names overlap, as in “Who in a hospital is like kingdom/king?”

## Try a partial analogy

```text
ship | The chief navigator is appointed by the council. The chief navigator plans sea routes.
island | On the island, the elders choose the pathfinder. The pathfinder settles disputes.
Who on the island is like the chief navigator?
Why?
/gaps
```

The appointment matches. Duties diverge. A proposal from /gaps never enters memory on its own. The story index is also isolated. Try /story dog and inspect the noisy extractions.

## Export and replay

From this directory run ./run.sh and enter these lines.

```text
Who in a hospital is like a king?
/export maps.npz
/quit
```

Run `../../.venv/bin/python play.py maps.npz kingdom hospital governor`. The exported pair includes every role. The reader can recover chief physician without the facts, parser or search. Exports contain role names and weights for current nonempty live comparisons. They exclude conversation history and the built-in fleet route. Choose a new filename each time. The launcher sets the working directory here.

## What runs

- Ex15 seeds four worlds. Expedition starts tied. The controlled grammar accepts new names, listed predicates and selected ex27–30 passive and follow-up patterns. The ex35 group vocabulary supports appointment comparisons.
- Each role has incoming and outgoing predicate labels, a few synonym families and a two-step containment feature. Jaccard overlap follows the binary scoring result in ex33. Each feature counts once. Scores describe shared structure and have no probability calibration. Equal scores stay tied. /ask favors a feature that divides the contenders, with a request for another duty when needed.
- Ex14 compiles the entire score matrix into attention heads on demand. Teaching invalidates cached pairs. /undo restores previous facts or adapter state. Live scoring is local and can confuse roles with identical signatures. It does not solve a global assignment or certify an unobserved correspondence.
- The built-in fleet example composes two frozen ex23 projections. /install applies the saved ex31 rank-one update to the second leg. Ask “Who in a fleet is like a king?” before and after, then /rollback. Teaching a fleet world selects live comparison instead. A taught pack is independent of the frozen intermediate.
- Ex25 supplies /story. The larger search benchmarks, exhaustive question planner, shared adapter bank and square discovery remain separate experiments. This prototype uses their findings selectively.

Run `../../.venv/bin/python -m unittest -v` here for regression checks.

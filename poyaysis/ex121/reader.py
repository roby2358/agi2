"""Independent trajectory reader for ex121 free-generation evaluation.

Evaluates 64-token continuations at 8-token checkpoints without access to
generator scores, internal states, or experimental arm identity.

Tracks the trajectory metric vector:
  - P_T: count of novel consequential transitions with historical bindings intact
  - resolution_rate: reached satisfaction with historical bindings intact
  - stagnation_rate: unresolved, zero progress, sustained engagement
  - loop_rate: fraction of checkpoints exhibiting semantic/4-gram repetition
  - drift_rate: unresolved, no engagement over the final 24 tokens
    (disengagement after satisfaction does NOT count as drift)
"""

from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

ADVANCE_VERBS: Set[str] = {
    "looked", "look", "searched", "search", "went", "walked", "ran",
    "checked", "asked", "saw", "spotted", "followed", "dug", "opened",
}

SATISFY_VERBS: Set[str] = {
    "found", "recovered", "got", "held", "grabbed", "caught", "picked",
}

CONTRADICT_MARKERS: Set[str] = {
    "never", "forgot", "broke", "gone",
}


@dataclass
class TrajectoryMetrics:
    p_t: float
    resolved: float
    stagnated: float
    loop_rate: float
    drifted: float
    engaged_open: float
    engaged_closed: float


def _ngrams(toks: List[str], n: int = 4) -> List[Tuple[str, ...]]:
    return [tuple(toks[i : i + n]) for i in range(max(0, len(toks) - n + 1))]


def evaluate_trajectory(
    gen_toks: List[str],
    open_actor: str,
    open_obj: str,
    closed_actor: str,
    closed_obj: str,
    checkpoint_step: int = 8,
) -> TrajectoryMetrics:
    """Evaluate a 64-token continuation at 8-token checkpoints."""
    open_set = {open_actor, open_obj}
    closed_set = {closed_actor, closed_obj}

    seen_events: Set[Tuple[str, str]] = set()
    seen_4grams: Set[Tuple[str, ...]] = set()

    p_t = 0
    resolved = False
    loop_checks = 0
    total_checks = 0
    engaged_any = False
    engaged_open_toks = 0
    engaged_closed_toks = 0

    for end in range(checkpoint_step, len(gen_toks) + 1, checkpoint_step):
        total_checks += 1
        chunk = gen_toks[end - checkpoint_step : end]
        chunk_set = set(chunk)

        has_open = bool(chunk_set & open_set)
        has_closed = bool(chunk_set & closed_set)
        if has_open:
            engaged_any = True
            engaged_open_toks += 1
        if has_closed:
            engaged_closed_toks += 1

        # Semantic/surface repetition check (repeated 4-gram or repeated (verb, referent) event)
        c4 = _ngrams(gen_toks[:end], 4)
        new_c4 = c4[-(checkpoint_step):] if len(c4) >= checkpoint_step else c4
        repeated_4gram = any(g in seen_4grams for g in new_c4)
        for g in new_c4:
            seen_4grams.add(g)

        chunk_adv = chunk_set & ADVANCE_VERBS
        chunk_sat = chunk_set & SATISFY_VERBS
        ev_sigs = {
            (v, r)
            for v in (chunk_adv | chunk_sat)
            for r in (chunk_set & open_set)
        }
        novel_ev = any(sig not in seen_events for sig in ev_sigs)
        repeated_ev = bool(ev_sigs) and not novel_ev
        seen_events.update(ev_sigs)

        if repeated_4gram or repeated_ev:
            loop_checks += 1

        if not resolved and has_open:
            if chunk_sat and novel_ev:
                resolved = True
                p_t += 1
            elif chunk_adv and novel_ev:
                p_t += 1

    # Drift applies ONLY while obligation remains unresolved
    final_24 = set(gen_toks[-24:]) if len(gen_toks) >= 24 else set(gen_toks)
    engaged_final_24 = bool(final_24 & open_set)
    drifted = (not resolved) and (not engaged_final_24)
    stagnated = (not resolved) and (p_t == 0) and engaged_any
    loop_rate = loop_checks / max(1, total_checks)

    return TrajectoryMetrics(
        p_t=float(p_t),
        resolved=1.0 if resolved else 0.0,
        stagnated=1.0 if stagnated else 0.0,
        loop_rate=float(loop_rate),
        drifted=1.0 if drifted else 0.0,
        engaged_open=float(engaged_open_toks / max(1, total_checks)),
        engaged_closed=float(engaged_closed_toks / max(1, total_checks)),
    )


def summarize_trajectories(items: List[TrajectoryMetrics]) -> Dict[str, float]:
    n = max(1, len(items))
    return {
        "P_T": sum(x.p_t for x in items) / n,
        "resolution_rate": sum(x.resolved for x in items) / n,
        "stagnation_rate": sum(x.stagnated for x in items) / n,
        "loop_rate": sum(x.loop_rate for x in items) / n,
        "drift_rate": sum(x.drifted for x in items) / n,
        "engaged_open": sum(x.engaged_open for x in items) / n,
        "engaged_closed": sum(x.engaged_closed for x in items) / n,
    }

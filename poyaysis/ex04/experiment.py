"""Isolated two-process experiment for ex04 (Looped CCG + FFN DB + MDL Markov).

Phase 1 (`read`): compiles original and edited English passages (covering
relative clauses, NP coordination, passive/converse edits, negation, and open
BPE entities) into `AssociativeMemoryFFN` weights (`torch.save`) and fits the
variable-order MDL `Markov` chain (`markov.json`).

Phase 2 (`ask`): a completely fresh Python subprocess constructs a new
`CCGTransformer` and `Markov`, loads ONLY the saved FFN weights and Markov JSON
(never sees any passage text), and verifies:
  - 100% probe accuracy across `original`, `blank`, and `edited` conditions
    (yes/no, 3-way open queries, multi-hop transitive vs. direct/intransitive)
  - fluent English verbalization of retrieved triples via `Markov`
  - statistical fallback via `Markov` on out-of-grammar prompts
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ccg_transformer import CCGTransformer, OutOfGrammarError
from markov import Markov, tokenize_text


def build_scenarios() -> dict:
    """Build original/edited passages, factual probes, and out-of-grammar probes."""
    original_passage = (
        "The brave first mate Starbuck, who reports directly to Ahab, knows Ishmael. "
        "Stubb and Flask report to Ahab. "
        "Ishmael reports to Starbuck. "
        "Queequeg knows Starbuck. "
        "Stubb does not report to Starbuck. "
        "Nantucket is followed by Pequod."
    )
    # Edited passage reassigns Ishmael under Stubb (via converse `above`) and
    # adds a passive `known` edge, changing transitive answers cleanly.
    edited_passage = (
        "The brave first mate Starbuck, who reports directly to Ahab, knows Ishmael. "
        "Stubb and Flask report to Ahab. "
        "Stubb is above Ishmael. "
        "Queequeg knows Starbuck. "
        "Starbuck is known by Queequeg. "
        "Nantucket is followed by Pequod."
    )

    # Each probe: (question, expected_original, expected_blank, expected_edited)
    # For wh-queries, expected values are sorted lists of strings.
    probes = [
        # Relative clause & direct reporting
        ("Does Starbuck report to Ahab?", True, False, True),
        ("Does Starbuck know Ishmael?", True, False, True),
        # NP coordination
        ("Does Stubb report to Ahab?", True, False, True),
        ("Does Flask report to Ahab?", True, False, True),
        # Negation suppression
        ("Does Stubb report to Starbuck?", False, False, False),
        # Transitive vs direct vs edit sensitivity
        ("Does Ishmael report directly to Starbuck?", True, False, False),
        ("Does Ishmael report directly to Stubb?", False, False, True),
        ("Does Ishmael report to Ahab?", True, False, True),
        ("Does Ishmael report directly to Ahab?", False, False, False),
        ("Is Ahab above Ishmael?", True, False, True),
        ("Is Starbuck above Ishmael?", True, False, False),
        ("Is Stubb above Ishmael?", False, False, True),
        # Intransitive separation (Queequeg -> Starbuck -> Ishmael does NOT chain)
        ("Does Queequeg know Starbuck?", True, False, True),
        ("Does Queequeg know Ishmael?", False, False, False),
        # Open-vocabulary BPE entities (not listed in lexicon.ccg)
        ("Does Pequod follow Nantucket?", True, False, True),
        # 3-way open associative queries:
        #   (?, rel, t1)
        (
            "Who reports directly to Ahab?",
            ["Flask", "Starbuck", "Stubb"],
            [],
            ["Flask", "Starbuck", "Stubb"],
        ),
        (
            "Who reports to Starbuck?",
            ["Ishmael"],
            [],
            [],
        ),
        #   (t0, rel, ?)
        (
            "Who does Ishmael report directly to?",
            ["Starbuck"],
            [],
            ["Stubb"],
        ),
        (
            "Who is above Ishmael?",
            ["Ahab", "Starbuck"],
            [],
            ["Ahab", "Stubb"],
        ),
        #   (t0, ?, t1)
        (
            "What is between Starbuck and Ishmael?",
            ["know"],
            [],
            ["know"],
        ),
        (
            "What is between Pequod and Nantucket?",
            ["follow"],
            [],
            ["follow"],
        ),
    ]

    oog_prompts = [
        "Tell me about Starbuck",
        "sail the seas with Ahab",
    ]

    return {
        "original": original_passage,
        "edited": edited_passage,
        "probes": probes,
        "oog_prompts": oog_prompts,
    }


def _normalize_answer(val):
    if isinstance(val, list):
        return sorted(val)
    return val


@torch.inference_mode()
def _worker(phase: str, folder: Path) -> None:
    torch.set_num_threads(1)
    payload = json.load(sys.stdin)

    if phase == "read":
        for variant in ("original", "edited"):
            passage = payload[variant]
            model = CCGTransformer()
            sd = model.read(passage)
            torch.save(sd, folder / f"{variant}_db.pt")

            chain = Markov(max_n=3, rng=random.Random(17))
            chain.add_text(passage)
            chain.save(folder / f"{variant}_markov.json")
        return

    if phase == "ask":
        probes = payload["probes"]
        oog_prompts = payload["oog_prompts"]
        results: dict[str, list] = {}
        verbalizations: list[str] = []
        fallbacks: list[str] = []

        for variant in ("original", "blank", "edited"):
            model = CCGTransformer()
            chain = Markov(max_n=3, rng=random.Random(17))
            if variant != "blank":
                model.memory.load_state_dict(
                    torch.load(folder / f"{variant}_db.pt", weights_only=True)
                )
                chain = Markov.load(
                    folder / f"{variant}_markov.json", rng=random.Random(17)
                )

            answers = []
            for q in probes:
                res = model.ask(q)
                answers.append(_normalize_answer(res.answer))
                if variant == "original" and res.triples:
                    t0, rel, t1 = res.triples[0]
                    verbalizations.append(
                        chain.verbalize_triple(t0, rel, t1, rng=random.Random(3))
                    )
            results[variant] = answers

            if variant == "original":
                for prompt in oog_prompts:
                    try:
                        model.ask(prompt)
                        raise AssertionError(f"Expected OutOfGrammarError on {prompt!r}")
                    except OutOfGrammarError:
                        toks = [t for grp in tokenize_text(prompt) for t in grp]
                        fallbacks.append(
                            chain.fallback_reply(toks, max_tokens=12, rng=random.Random(5))
                        )

        print(
            json.dumps(
                {
                    "results": results,
                    "verbalizations": verbalizations,
                    "fallbacks": fallbacks,
                }
            )
        )
        return

    raise ValueError(f"Unknown phase: {phase!r}")


def experiment() -> dict:
    """Run the full isolated two-process experiment and verify all assertions."""
    data = build_scenarios()
    probes = data["probes"]
    questions = [q for q, _, _, _ in probes]

    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        read_run = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "read", str(folder)],
            input=json.dumps({"original": data["original"], "edited": data["edited"]}),
            text=True,
            capture_output=True,
            check=False,
        )
        if read_run.returncode != 0:
            raise RuntimeError(f"read phase failed:\n{read_run.stderr}")

        ask_run = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "ask", str(folder)],
            input=json.dumps({"probes": questions, "oog_prompts": data["oog_prompts"]}),
            text=True,
            capture_output=True,
            check=False,
        )
        if ask_run.returncode != 0:
            raise RuntimeError(f"ask phase failed:\n{ask_run.stderr}")

        out = json.loads(ask_run.stdout)

    results = out["results"]
    changed_by_edit = 0
    for idx, (q, exp_orig, exp_blank, exp_edit) in enumerate(probes):
        got_orig = results["original"][idx]
        got_blank = results["blank"][idx]
        got_edit = results["edited"][idx]
        if (got_orig, got_blank, got_edit) != (exp_orig, exp_blank, exp_edit):
            raise AssertionError(
                f"Probe mismatch on {q!r}: got {(got_orig, got_blank, got_edit)}, "
                f"expected {(exp_orig, exp_blank, exp_edit)}"
            )
        if got_orig != got_edit:
            changed_by_edit += 1

    if not out["verbalizations"] or any(not v.strip() for v in out["verbalizations"]):
        raise AssertionError("Markov triple verbalization produced empty output")
    if len(out["fallbacks"]) != len(data["oog_prompts"]) or any(
        not fb.strip() for fb in out["fallbacks"]
    ):
        raise AssertionError(f"Markov fallback produced empty output: {out['fallbacks']}")

    print(
        f"ex04 isolated two-process experiment verified: "
        f"{len(probes)}/{len(probes)} probes x 3 conditions ({len(probes) * 3}/{len(probes) * 3} total)"
    )
    print(f"changed by edit: {changed_by_edit}")
    print(f"sample verbalization: {out['verbalizations'][0]}")
    print(f"sample fallback: {out['fallbacks'][0]}")
    return {
        "probes_verified": len(probes),
        "changed_by_edit": changed_by_edit,
        "verbalizations": out["verbalizations"],
        "fallbacks": out["fallbacks"],
    }


if __name__ == "__main__":
    if len(sys.argv) == 1:
        experiment()
    else:
        _worker(sys.argv[1], Path(sys.argv[2]))

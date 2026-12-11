"""Interactive REPL for the ex06 Two-Way HPSG/TDL Stochastic Parrot Transformer.

Commands:
  /seed <int|auto>  Pin the random integer (0..maxInt) or return to auto random
  /memory           Show all triples stored in the associative DB
  /trace            Toggle trace output (seed, mode, pivot, question flag)
  /spec             Show compiled transformer architecture specification
  /sample           Load a sample multi-sentence Moby-Dick prompt
  /sample2          Load a sample multi-sentence Sherlock Holmes prompt
  /sample3          Load a sample multi-sentence Dune prompt
  /reset            Clear the associative triple memory
  /exit             Quit the REPL
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from parrot_hpsg import TwoWayHPSGParrotTransformer

MAX_INT = 2**31 - 1

SAMPLE_PROMPT = (
    "Captain Ahab chases Moby Dick. "
    "Captain Ahab commands the Pequod. "
    "Captain Ahab talks about Moby Dick. "
    "Captain Ahab is a captain. "
    "Moby Dick fears Ishmael. "
    "Moby Dick destroys boats. "
    "Moby Dick is a whale. "
    "Starbuck reports to Captain Ahab. "
    "Starbuck respects Ishmael. "
    "Starbuck worries about the Pequod. "
    "Ishmael respects Starbuck. "
    "Ishmael believes in Queequeg. "
    "Ishmael looks at the ocean. "
    "Queequeg protects Ishmael. "
    "Queequeg throws harpoons. "
    "Queequeg waits for Captain Ahab. "
    "Stubb listens to Starbuck. "
    "Flask follows Stubb. "
    "Pip is helped by Ishmael. "
    "Tashtego spots Moby Dick."
)

SAMPLE2_PROMPT = (
    "Sherlock Holmes investigates Professor Moriarty. "
    "Sherlock Holmes trusts Doctor Watson. "
    "Sherlock Holmes plays violins. "
    "Sherlock Holmes is a detective. "
    "Doctor Watson helps Sherlock Holmes. "
    "Doctor Watson writes stories. "
    "Doctor Watson worries about Sherlock Holmes. "
    "Doctor Watson is a doctor. "
    "Professor Moriarty fears Sherlock Holmes. "
    "Professor Moriarty commands criminals. "
    "Professor Moriarty hides from Scotland Yard. "
    "Inspector Lestrade reports to Scotland Yard. "
    "Inspector Lestrade asks Sherlock Holmes. "
    "Irene Adler outsmarts Sherlock Holmes. "
    "Irene Adler is admired by Sherlock Holmes. "
    "Mrs Hudson cooks breakfast. "
    "Mrs Hudson looks after Sherlock Holmes. "
    "Mycroft Holmes advises London. "
    "Mycroft Holmes knows Irene Adler. "
    "Scotland Yard searches for Professor Moriarty."
)

SAMPLE3_PROMPT = (
    "Paul Atreides rides sandworms. "
    "Paul Atreides loves Chani. "
    "Paul Atreides leads Fremen. "
    "Paul Atreides is Muad'Dib. "
    "Lady Jessica teaches Paul Atreides. "
    "Lady Jessica trusts Duke Leto. "
    "Lady Jessica worries about Paul Atreides. "
    "Duke Leto rules Arrakis. "
    "Duke Leto commands Duncan Idaho. "
    "Duke Leto fears Baron Harkonnen. "
    "Baron Harkonnen hates Duke Leto. "
    "Baron Harkonnen controls spice. "
    "Baron Harkonnen spies on House Atreides. "
    "Chani guides Paul Atreides. "
    "Chani fights Sardaukar. "
    "Chani belongs to Sietch Tabr. "
    "Duncan Idaho protects Paul Atreides. "
    "Duncan Idaho reports to Duke Leto. "
    "Gurney Halleck plays baliset. "
    "Stilgar is respected by Paul Atreides."
)


def main() -> None:
    model = TwoWayHPSGParrotTransformer()
    rng = random.SystemRandom()
    pinned_seed: int | None = None
    show_trace = True

    print("Two-Way HPSG/TDL Stochastic Parrot Transformer (compiled from parrot.tdl)")
    print("Type statements or questions (e.g. 'Ahab chases Moby.' or 'Who chases Moby?')")
    print("Commands: /seed <int|auto>, /memory, /trace, /spec, /sample, /sample2, /sample3, /reset, /exit\n")

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue

        if line == "/exit":
            break
        if line == "/reset":
            model.reset_memory()
            print("Memory cleared.")
            continue
        if line == "/memory":
            facts = model.dump_facts()
            if not facts:
                print("(memory is empty)")
            else:
                for i, (s, r, o) in enumerate(facts, 1):
                    print(f"  {i}. ({s}, {r}, {o})")
            continue
        if line == "/trace":
            show_trace = not show_trace
            print(f"Trace: {'on' if show_trace else 'off'}")
            continue
        if line == "/spec":
            for k, v in model.spec_summary().items():
                print(f"  {k}: {v}")
            continue
        if line.startswith("/seed"):
            parts = line.split(maxsplit=1)
            if len(parts) == 1 or parts[1].strip().lower() == "auto":
                pinned_seed = None
                print("Seed mode: auto (random 0..maxInt each turn)")
            else:
                try:
                    val = int(parts[1].strip())
                    if val < 0 or val > MAX_INT:
                        raise ValueError
                    pinned_seed = val
                    print(f"Seed pinned to: {pinned_seed}")
                except ValueError:
                    print(f"Usage: /seed <0..{MAX_INT}> or /seed auto")
            continue
        if line == "/sample":
            line = SAMPLE_PROMPT
            print(f"[sample] {line}")
        elif line == "/sample2":
            line = SAMPLE2_PROMPT
            print(f"[sample2] {line}")
        elif line == "/sample3":
            line = SAMPLE3_PROMPT
            print(f"[sample3] {line}")

        seed_int = pinned_seed if pinned_seed is not None else rng.randint(0, MAX_INT)
        reply, res = model.respond(line, seed_int=seed_int)
        if not res:
            print("(no parseable tokens)")
            continue

        print(reply)
        if show_trace:
            mode_name = model.grammar.gen_modes[int(res["mode_idx"].item())]
            is_q = int(res["is_ques"].item() > 0.5)
            n_facts = int(res["num_facts"].item())
            print(f"  [seed={seed_int} | is_ques={is_q} | mode={mode_name} | facts={n_facts}]")


if __name__ == "__main__":
    main()

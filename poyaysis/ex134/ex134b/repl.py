#!/work/agi2/.venv/bin/python
"""Interactive REPL for ex134b: inspect discovered CCG categories, Beam CCG triples,
and burstiness-bootstrapped typed {M^(r)} extraction on any LittleStories-style prompt."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

EX134_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EX134_DIR))
from study import CATS, RelationalExtractor, tokenize_with_punct

_spec = importlib.util.spec_from_file_location("ex134a_study", str(EX134_DIR / "ex134a" / "study.py"))
_ex134a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex134a)
BeamCCGParser = _ex134a.BeamCCGParser
compile_soft_ccg_lexicon = _ex134a.compile_soft_ccg_lexicon

DATA_PATH = Path("/work/agi2/samples/data00.json")


def main():
    print("+ Loading 1,000 LittleStories and compiling zero-gradient CCG + RelationalExtractor...")
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    const_s = [item["story"] for item in raw[:1000]]
    rx = RelationalExtractor(vocab_size=2048, n_rel_types=4, dim=64).fit(const_s, seed=1342)
    soft_lex = compile_soft_ccg_lexicon(const_s, rx)
    beam = BeamCCGParser(soft_lex, beam_size=6, reduce_bonus=1.2)
    print("+ ex134b REPL ready. Enter a sentence/story or /exit.")

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line == "/exit":
            break

        toks = tokenize_with_punct(line)
        tags = []
        for w in toks:
            if w.isalpha():
                p = soft_lex.get(w, beam.default_p)
                ci = int(np.argmax(p))
                tags.append(f"{w}:{CATS[ci]}({p[ci]:.2f})")
            else:
                tags.append(w)
        print("+ tags   :", " ".join(tags))

        triples = beam.parse_text_triples(line)
        print("+ beam   :", triples if triples else "(no complete O+N->S triples)")

        mats, ents = rx.parse_text(line)
        active_r = sum(1 for m in mats if m.any())
        print(f"+ raw_M  : {len(ents)} entities {ents[:10]}, {active_r}/4 active typed matrices")


if __name__ == "__main__":
    main()

r"""ex134c: CCG-Constrained Decoding on LittleStories (Zero Gradient Descent).

Compares three decoding modes over the exact same pure-calculated LittleStories
word-level model (compiled from 2,000 stories in samples/data00.json):
  A_unconstrained : standard top-32 sampling (0.5x last-8 damping)
  B_soft_ccg      : soft CCG obligation bias (+2.0 logit to legal next categories)
  C_hard_ccg      : hard CCG obligation mask (only legal next categories allowed)
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from study import CATS, RelationalExtractor, tokenize_with_punct

DATA_PATH = Path("/work/agi2/samples/data00.json")
OUT_DIR = Path(__file__).resolve().parent

# Legal next CCG categories for each open stack state.
LEGAL_NEXT = {
    "START": {"M", "N"},
    "M": {"M", "N"},
    "N": {"T", "V"},
    "O": {"M", "N"},
    "S": {"PUNCT", "M", "N"},
}


def compile_ccg_lexicon_no_name_cutoff(passages, rx):
    """Compile 4-category CCG lexicon {N, M, T, V} without excluding frequent character names like 'lily'."""
    left_n, right_n, tot, end_c = Counter(), Counter(), Counter(), Counter()
    # High burstiness b_w >= 0.48 identifies persistent entities (including frequent names like lily/tom/max!).
    high_n = {w for w, i in rx.w2i.items() if i > 0 and rx.b_pct[i] >= 0.48}

    for text in passages:
        toks = tokenize_with_punct(text)
        for i, w in enumerate(toks):
            if not w.isalpha():
                continue
            tot[w] += 1
            if i == len(toks) - 1 or not toks[i + 1].isalpha():
                end_c[w] += 1
            if i > 0 and toks[i - 1] in high_n:
                left_n[w] += 1
            if i + 1 < len(toks) and toks[i + 1] in high_n:
                right_n[w] += 1

    lex = {}
    for w, c in tot.items():
        idx = rx.w2i.get(w, 0)
        bw = rx.b_pct[idx] if idx > 0 else 0.5
        ln = left_n[w] / max(c, 1)
        rn = right_n[w] / max(c, 1)
        ef = end_c[w] / max(c, 1)
        if bw >= 0.48 and c < 15000:  # exclude ultra-frequent 'the/and/to/a'
            lex[w] = "N"
        elif rn > ln + 0.08:
            lex[w] = "M"
        elif ln > 0.12 and rn > 0.12 and ef < 0.15:
            lex[w] = "T"
        elif ln >= rn and (ef >= 0.10 or ln > 0.10):
            lex[w] = "V"
        else:
            lex[w] = "M" if rn >= ln else "V"
    return lex


class SimpleCompiledLM:
    """Fast zero-gradient interpolated 1/2/3-gram LittleStories LM over top-2048 words+punct."""

    def __init__(self, stories, vocab_size=2048):
        freq = Counter()
        tok_s = []
        for s in stories:
            t = tokenize_with_punct(s)
            tok_s.append(t)
            freq.update(t)
        self.terms = ["<unk>"] + [w for w, _ in freq.most_common(vocab_size - 1)]
        self.w2i = {w: i for i, w in enumerate(self.terms)}
        self.n = len(self.terms)
        self.uni = np.ones(self.n, dtype=np.float64)
        self.bi = {}
        self.tri = {}
        for t in tok_s:
            ids = [self.w2i.get(w, 0) for w in t]
            for i, x in enumerate(ids):
                if x == 0:
                    continue
                self.uni[x] += 1.0
                if i >= 1 and ids[i - 1]:
                    self.bi.setdefault(ids[i - 1], Counter())[x] += 1
                if i >= 2 and ids[i - 2] and ids[i - 1]:
                    self.tri.setdefault((ids[i - 2], ids[i - 1]), Counter())[x] += 1
        self.uni[0] = 0.0
        self.uni /= self.uni.sum()

    def predict(self, ids):
        p = self.uni.copy()
        if len(ids) >= 1 and ids[-1] in self.bi:
            b = self.bi[ids[-1]]
            tot = sum(b.values())
            lam = (0.75 * len(b)) / tot
            p = lam * p
            for k, v in b.items():
                p[k] += max(v - 0.75, 0.0) / tot
        if len(ids) >= 2 and (ids[-2], ids[-1]) in self.tri:
            b = self.tri[(ids[-2], ids[-1])]
            tot = sum(b.values())
            lam = (0.75 * len(b)) / tot
            p = lam * p
            for k, v in b.items():
                p[k] += max(v - 0.75, 0.0) / tot
        p[0] = 0.0
        return p / p.sum()


def reduce_stack_step(stack, cat):
    st = list(stack)
    if cat == "PUNCT":
        return []
    st.append(cat)
    changed = True
    while changed and len(st) >= 2:
        changed = False
        c1, c2 = st[-2], st[-1]
        if c1 == "M" and c2 == "N":
            st[-2:] = ["N"]
            changed = True
        elif c1 == "M" and c2 == "M":
            st[-2:] = ["M"]
            changed = True
        elif c1 == "N" and c2 == "T":
            st[-2:] = ["O"]
            changed = True
        elif c1 == "O" and c2 == "N":
            st[-2:] = ["S"]
            changed = True
        elif c1 == "N" and c2 == "V":
            st[-2:] = ["S"]
            changed = True
    return st[-6:]


def main():
    t0 = time.time()
    raw = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    const_s = [item["story"] for item in raw[:2000]]
    test_s = [item["story"] for item in raw[2000:2050]]

    rx = RelationalExtractor(vocab_size=2048, n_rel_types=4, dim=64).fit(const_s, seed=1343)
    lex = compile_ccg_lexicon_no_name_cutoff(const_s, rx)
    lm = SimpleCompiledLM(const_s, vocab_size=2048)

    # Map every vocab ID to its CCG category (or PUNCT).
    id_cat = []
    for i, w in enumerate(lm.terms):
        if i == 0:
            id_cat.append("UNK")
        elif not w.isalpha():
            id_cat.append("PUNCT")
        else:
            id_cat.append(lex.get(w, "N"))

    openings = [
        "Lily found a shiny ball.",
        "Tom saw the big dog.",
        "Once upon a time, a little girl",
        "Ben wanted to play with his",
        "The happy dog ran to the",
        "Anna had a red hat.",
        "Max went to the park.",
        "One day, Sam found a",
        "Mom made a warm cake.",
        "The little bird sat on the",
    ]

    results = {}
    for mode in ("A_unconstrained", "B_soft_ccg", "C_hard_ccg"):
        complete_clauses, total_clauses = 0, 0
        dup_rates, rep4_rates = [], []
        samples = []

        for o_idx, prompt in enumerate(openings):
            for seed in (97, 101):
                rng = np.random.default_rng(seed)
                toks = tokenize_with_punct(prompt)
                ids = [lm.w2i.get(w, 0) for w in toks]
                stack = []
                for wid in ids:
                    if wid > 0:
                        stack = reduce_stack_step(stack, id_cat[wid])

                gen_ids = []
                for _ in range(32):
                    p = lm.predict(ids)
                    st_name = stack[-1] if stack else "START"
                    legal = LEGAL_NEXT.get(st_name, {"M", "N", "T", "V", "PUNCT"})

                    if mode == "B_soft_ccg":
                        lp = np.log(np.clip(p, 1e-12, 1.0))
                        for i in range(1, lm.n):
                            if id_cat[i] in legal:
                                lp[i] += 2.0
                        lp[0] = -np.inf
                        lp -= lp.max()
                        p = np.exp(lp)
                        p[0] = 0.0
                        p /= p.sum()
                    elif mode == "C_hard_ccg":
                        mask = np.array([id_cat[i] in legal for i in range(lm.n)], dtype=bool)
                        if p[mask].sum() > 1e-12:
                            p = np.where(mask, p, 0.0)
                            p /= p.sum()

                    p = p.copy()
                    p[ids[-8:]] *= 0.5
                    top = np.argsort(-p, kind="stable")[:32]
                    nxt = int(rng.choice(top, p=p[top] / p[top].sum()))
                    if id_cat[nxt] == "PUNCT":
                        total_clauses += 1
                        if stack and stack[-1] == "S":
                            complete_clauses += 1
                    stack = reduce_stack_step(stack, id_cat[nxt])
                    ids.append(nxt)
                    gen_ids.append(nxt)

                wds = [lm.terms[i] for i in gen_ids if lm.terms[i].isalpha()]
                dups = sum(1 for a, b in zip(wds, wds[1:]) if a == b)
                dup_rates.append(dups / max(len(wds) - 1, 1))
                ng4 = [tuple(gen_ids[i : i + 4]) for i in range(len(gen_ids) - 3)]
                rep4_rates.append(1.0 - len(set(ng4)) / max(len(ng4), 1))
                if o_idx < 3 and seed == 97:
                    text = " ".join(lm.terms[i] for i in gen_ids).replace(" .", ".").replace(" ,", ",")
                    samples.append(f"{prompt} {text}")

        results[mode] = {
            "complete_S_clause_rate": complete_clauses / max(total_clauses, 1),
            "total_clauses": total_clauses,
            "dup_word_rate": float(np.mean(dup_rates)),
            "rep4_rate": float(np.mean(rep4_rates)),
            "samples": samples,
        }
        r = results[mode]
        print(
            f"{mode:16}: S_complete={r['complete_S_clause_rate']:6.1%} ({total_clauses} clauses) | "
            f"dup_word={r['dup_word_rate']:5.2%} | rep4={r['rep4_rate']:5.2%}"
        )

    print("\n=== Side-by-Side Samples (Seed 97) ===")
    for i in range(3):
        print(f"\n--- Opening {i + 1} ---")
        for mode in ("A_unconstrained", "B_soft_ccg", "C_hard_ccg"):
            print(f"  [{mode:15}] {results[mode]['samples'][i]}")

    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'results.json'} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()

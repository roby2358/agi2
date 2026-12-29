#!/usr/bin/env -S uv run --locked python
"""Interactive REPL for ex115d: try the 4 calculated attention heads on any prompt."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ex113"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import corpus as ex113_corpus  # noqa: E402
import study as ex115_study  # noqa: E402
import heads as ex115d_heads  # noqa: E402


def tokenize(text: str) -> list[str]:
    return re.findall(
        "[a-z]+",
        re.sub("(?<=[a-z])['’](?=[a-z])", "", text.lower().replace("&", " and ")),
    )


def top_content_words(logits: np.ndarray, terms: list[str], content_mask: np.ndarray, k: int = 8) -> str:
    masked = np.where(content_mask, logits, -1e9)
    idx = np.argsort(masked)[::-1][:k]
    return ", ".join(terms[i] for i in idx)


def generate_continuation(
    pref_ids: list[int],
    gen_space,
    heads,
    content_mask: np.ndarray,
    weights: tuple[float, float, float],
    n_words: int = 24,
    temp: float = 0.85,
    seed: int = 115,
) -> str:
    rng = np.random.default_rng(seed)
    seq = list(pref_ids)
    terms = gen_space["terms"]
    for step in range(n_words):
        prog = (step + 1) / max(1, n_words)
        logits = ex115d_heads.head_logits(
            np.array(seq, dtype=np.int32), gen_space, heads, content_mask, weights, progress=prog
        )
        # Mild recency penalty on content words in last 8 tokens
        for rw in set(seq[-8:]):
            if content_mask[rw]:
                logits[rw] -= 1.0
        logits = logits / temp
        logits -= logits.max()
        p = np.exp(logits)
        p /= p.sum()
        seq.append(int(rng.choice(len(terms), p=p)))
    return " ".join(terms[i] for i in seq[len(pref_ids) :])


def main():
    print("Fitting 4 calculated attention heads on Leaves of Grass (gen split)...", flush=True)
    gen_raw, _, _ = ex113_corpus.split()
    gen_rows = ex115_study.flatten_poems(gen_raw)
    gen_space = ex115_study.build_embeddings(gen_rows, dim=24, max_vocab=1024, min_count=4)
    terms = gen_space["terms"]
    ix = gen_space["ix"]
    content_mask = np.array(
        [i > 0 and w not in ex115_study.STOPWORDS for i, w in enumerate(terms)],
        dtype=bool,
    )
    heads = ex115d_heads.fit_four_heads(gen_rows, gen_space)
    print("Ready! Type a prompt (at least 2 words), or 'quit' to exit.\n")

    for line in sys.stdin if not sys.stdin.isatty() else iter(lambda: input("whitman> "), ""):
        text = line.strip()
        if not text or text.lower() in {"quit", "exit", "q"}:
            break
        toks = tokenize(text)
        if len(toks) < 2:
            print("  (please enter at least 2 words)\n")
            continue
        pref_ids = [ix.get(w, 0) for w in toks]
        pref_arr = np.array(pref_ids, dtype=np.int32)
        known = [w for w in toks if w in ix]
        print(f"  known tokens ({len(known)}/{len(toks)}): {' '.join(known)}")

        for label, wts in [
            ("Local only     ", (0.0, 0.0, 0.0)),
            ("+ Burst (H)    ", (0.55, 0.0, 0.0)),
            ("+ Chiral (-J16)", (0.55, 0.25, 0.0)),
            ("+ Arch (open)  ", (0.55, 0.25, 0.20)),
        ]:
            logits = ex115d_heads.head_logits(pref_arr, gen_space, heads, content_mask, wts, progress=0.5)
            print(f"  {label}: {top_content_words(logits, terms, content_mask, k=8)}")

        cont = generate_continuation(pref_ids, gen_space, heads, content_mask, (0.55, 0.25, 0.0))
        print(f"  [Burst+Chiral continuation]: {cont}\n")


if __name__ == "__main__":
    main()

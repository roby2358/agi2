#!/usr/bin/env -S uv run --locked python
"""
Interactive REPL for ex118a: inspect Open vs. Closed state and compare
raw Burst (H) against orthogonalized Open-State Burst (sem_open_ortho).

Usage:
  cat example.txt | ./repl.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

from examine import build_ppmi_embeddings, content_words, load_littlestories  # noqa: E402
from experiment import compute_open_closed_vectors  # noqa: E402


def build_model():
    docs = load_littlestories(max_stories=1200)
    docs_cw = [content_words(d) for d in docs]
    w2i, emb, idf = build_ppmi_embeddings(docs_cw, dim=64, min_count=4, max_vocab=5000)
    i2w = {i: w for w, i in w2i.items()}
    d = emb.shape[1]

    M_burst = np.zeros((d, d), dtype=np.float64)
    for doc in docs_cw:
        ids = [w2i[w] for w in doc if w in w2i]
        if len(ids) < 4:
            continue
        X = emb[ids]
        for lag in range(1, min(13, len(ids))):
            M_burst += (1.0 / math.sqrt(lag)) * (X[:-lag].T @ X[lag:])
    H_burst = 0.5 * (M_burst + M_burst.T)
    H_burst /= max(np.linalg.norm(H_burst), 1e-12)
    EH = emb @ H_burst.T
    return w2i, i2w, emb, idf, EH


def analyze_passage(text: str, w2i, i2w, emb, idf, EH) -> None:
    cw = content_words(text)
    ids = [w2i[w] for w in cw if w in w2i]
    if len(ids) < 2:
        print("  (need at least 2 known content words)")
        return

    vecs = compute_open_closed_vectors(ids[-64:], emb, idf)
    # Show token-level saturation
    X = emb[ids[-64:]]
    n = len(X)
    sim = X @ X.T
    upper = np.triu(np.ones((n, n), dtype=bool), k=1)
    sat = np.where(upper, np.maximum(0.0, sim), 0.0).max(axis=1)
    open_words = [i2w[tid] for tid, s in zip(ids[-64:], sat) if s < 0.35]
    closed_words = [i2w[tid] for tid, s in zip(ids[-64:], sat) if s >= 0.35]

    sc_burst = EH @ vecs["ema_burst"]
    sc_ortho = EH @ vecs["sem_open_ortho"]

    top_burst = [i2w[i] for i in np.argsort(-sc_burst)[:8]]
    top_ortho = [i2w[i] for i in np.argsort(-sc_ortho)[:8]]

    print(f"  Open tokens  : {', '.join(open_words[-10:]) or '(none)'}")
    print(f"  Closed tokens: {', '.join(closed_words[-10:]) or '(none)'}")
    print(f"  Burst top-8  : {', '.join(top_burst)}")
    print(f"  Ortho top-8  : {', '.join(top_ortho)}")


def main() -> None:
    print("Loading ex118a Open-State Burst model (LittleStories)...", flush=True)
    w2i, i2w, emb, idf, EH = build_model()
    print("Ready. Enter a passage (one per line), or EOF to quit.\n", flush=True)

    for line in sys.stdin:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        print(f"> {text}")
        analyze_passage(text, w2i, i2w, emb, idf, EH)
        print()


if __name__ == "__main__":
    main()

"""ex115d: Encoding Forward-Projection Geometry into Four Calculated Attention Heads."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "ex113"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import corpus as ex113_corpus  # noqa: E402
import study as ex115_study  # noqa: E402

ROOT = Path(__file__).parent


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-10)


def fit_four_heads(gen_rows, gen_space):
    """Calculate 4 attention-head bilinear maps (no gradient descent) strictly on gen_rows.

    1. Local fluency: smoothed bigram + skip-2 log-prior (exact lexical head)
    2. Burst head (H_burst): symmetric lag 1..12 content-word co-occurrence in embedding space
    3. Chiral head (-J_16): skew-symmetric 16-word passage transition (forward sweep direction)
    4. Arch head (H_arch): long-range opening-to-closing alignment in embedding space
    """
    E = gen_space["e"]  # (V, d)
    ix = gen_space["ix"]
    d = E.shape[1]
    content_mask = np.array(
        [i > 0 and w not in ex115_study.STOPWORDS for i, w in enumerate(gen_space["terms"])],
        dtype=bool,
    )

    # Head 2: Burst-persistence bilinear map (symmetric lag 1..12 content co-occurrence)
    M_burst = np.zeros((d, d), dtype=np.float64)
    n_burst = 0
    # Head 3: Chiral rotation bilinear map (skew-symmetric 16-word block transitions)
    M_16 = np.zeros((d, d), dtype=np.float64)
    n_16 = 0
    # Head 4: Arch-anchor bilinear map (opening block -> closing block)
    M_arch = np.zeros((d, d), dtype=np.float64)
    n_arch = 0

    for _, _, seq in gen_rows:
        ids = np.array([ix.get(w, 0) for w in seq], dtype=np.int32)
        c_ids = ids[content_mask[ids]]
        nc = len(c_ids)
        if nc < 16:
            continue
        ec = E[c_ids]
        for lag in range(1, min(13, nc)):
            wgt = 1.0 / lag
            M_burst += wgt * (ec[:-lag].T @ ec[lag:])
            n_burst += wgt * (nc - lag)

        n_win = nc // 16
        if n_win >= 2:
            U = unit(ec[: n_win * 16].reshape(n_win, 16, d).mean(axis=1))
            M_16 += U[:-1].T @ U[1:]
            n_16 += n_win - 1
            if n_win >= 4:
                M_arch += np.outer(U[0], U[-1])
                n_arch += 1

    M_burst /= max(1.0, n_burst)
    H_burst = 0.5 * (M_burst + M_burst.T)
    H_burst /= np.linalg.norm(H_burst, 2).clip(1e-10)

    M_16 /= max(1, n_16)
    J_16 = 0.5 * (M_16 - M_16.T)
    # Forward direction for x^T J y is -J x (or query = J^T x = -J x)
    B_chiral = -J_16 / np.linalg.norm(J_16, 2).clip(1e-10)

    M_arch /= max(1, n_arch)
    B_arch = M_arch / np.linalg.norm(M_arch, 2).clip(1e-10)

    return dict(H_burst=H_burst, B_chiral=B_chiral, B_arch=B_arch)


def head_logits(
    prefix_ids: np.ndarray,
    gen_space,
    heads,
    content_mask: np.ndarray,
    weights: tuple[float, float, float],
    progress: float = 0.5,
) -> np.ndarray:
    """Compute combined next-word logits from the 4 calculated attention heads.

    weights = (w_burst, w_chiral, w_arch)
    """
    E = gen_space["e"]
    w_burst, w_chiral, w_arch = weights

    # Head 1: Local fluency head
    logits = ex115_study.fluency_logp(int(prefix_ids[-1]), int(prefix_ids[-2]), gen_space)

    c_pref = prefix_ids[content_mask[prefix_ids]]
    if len(c_pref) == 0:
        return logits

    # Head 2: Burst head (attends to last 12 content words)
    if w_burst != 0.0:
        s_burst = unit(E[c_pref[-12:]].mean(axis=0))
        q_burst = heads["H_burst"] @ s_burst
        sc = E @ q_burst
        sc = (sc - sc.mean()) / (sc.std() + 1e-8)
        logits = logits + w_burst * sc

    # Head 3: Chiral rotation head (attends to last 24 content words, rotates via -J_16)
    if w_chiral != 0.0:
        s_chiral = unit(E[c_pref[-24:]].mean(axis=0))
        q_chiral = heads["B_chiral"] @ s_chiral
        sc = E @ q_chiral
        sc = (sc - sc.mean()) / (sc.std() + 1e-8)
        logits = logits + w_chiral * sc

    # Head 4: Arch-return head (attends to opening 16 content words, gated by progress^2)
    if w_arch != 0.0 and len(c_pref) >= 16:
        s_open = unit(E[c_pref[:16]].mean(axis=0))
        q_arch = heads["B_arch"] @ s_open
        sc = E @ q_arch
        sc = (sc - sc.mean()) / (sc.std() + 1e-8)
        logits = logits + (w_arch * (0.3 + 0.7 * progress)) * sc

    return logits


def main():
    gen_raw, eval_raw, test_raw = ex113_corpus.split()
    gen_rows = ex115_study.flatten_poems(gen_raw)
    test_rows = ex115_study.flatten_poems(test_raw)

    d = 24
    gen_space = ex115_study.build_embeddings(gen_rows, dim=d, max_vocab=1024, min_count=4)
    content_mask = np.array(
        [i > 0 and w not in ex115_study.STOPWORDS for i, w in enumerate(gen_space["terms"])],
        dtype=bool,
    )
    heads = fit_four_heads(gen_rows, gen_space)

    # Evaluate ablation ladder on held-out test content words (stride 4)
    configs = [
        ("1. Local fluency only", (0.0, 0.0, 0.0)),
        ("2. + Burst head (H_1..12)", (0.55, 0.0, 0.0)),
        ("3. + Chiral head (-J_16)", (0.55, 0.25, 0.0)),
        ("4. + Arch head (opening)", (0.55, 0.25, 0.20)),
        ("5. Chiral head alone", (0.0, 0.25, 0.0)),
        ("6. Arch head alone", (0.0, 0.0, 0.25)),
    ]

    # Collect test positions
    test_pos = []
    for _, _, seq in test_rows:
        ids = np.array([gen_space["ix"].get(w, 0) for w in seq], dtype=np.int32)
        n = len(ids)
        if n < 64:
            continue
        for t in range(32, n, 4):
            w = int(ids[t])
            if content_mask[w]:
                test_pos.append((ids[:t], w, t / n))

    print(f"Evaluating 4 calculated attention heads on {len(test_pos)} held-out Whitman content words...\n")
    print(f"{'Configuration':28s} | {'Loss (bits ↓)':>13s} | {'Δ bits':>8s} | {'Top-10 ↑':>9s} | {'Top-50 ↑':>9s}")
    print("-" * 78)

    results = {}
    base_bits = None
    for name, wts in configs:
        nll = []
        top10 = 0
        top50 = 0
        for pref, target, prog in test_pos:
            logits = head_logits(pref, gen_space, heads, content_mask, wts, progress=prog)
            logits = logits - logits.max()
            logp = logits - np.log(np.exp(logits).sum())
            nll.append(-float(logp[target]) / np.log(2.0))
            rank = int(np.sum(logits > logits[target]))
            if rank < 10:
                top10 += 1
            if rank < 50:
                top50 += 1
        mean_bits = float(np.mean(nll))
        if base_bits is None:
            base_bits = mean_bits
        delta = base_bits - mean_bits
        t10 = 100.0 * top10 / len(test_pos)
        t50 = 100.0 * top50 / len(test_pos)
        results[name] = dict(bits=mean_bits, delta_bits=delta, top10_pct=t10, top50_pct=t50)
        print(f"{name:28s} | {mean_bits:13.4f} | {delta:+8.4f} | {t10:8.2f}% | {t50:8.2f}%")

    (ROOT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()

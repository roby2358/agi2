"""Deterministic PPMI + truncated SVD semantic embedding bank for ex04.

Compiled offline from corpus co-occurrence counts (e.g., Moby-Dick) over the
frozen BPE vocabulary (`poyaysis/tokenizer.json`) and stored directly inside
`CCGTransformer.state_dict()` (`ccg_weights.pt`).

Coexists alongside the exact 12-bit bipolar identity codes:
  - 12-bit bipolar codes keep `AssociativeMemoryFFN` exact lookup lossless
    (no crosstalk between distributionally similar names like Starbuck/Stubb).
  - The 64-dim L2-normalized semantic bank enables cosine-similarity fallback
    for queries, semantic backoff for `MarkovFFN`, and nearest-neighbor inspection.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

import torch
from torch import Tensor, nn

DEFAULT_SEMANTIC_DIM = 64


class SemanticEmbedding(nn.Module):
    """Frozen L2-normalized PPMI+SVD token embedding table."""

    def __init__(self, vocab_size: int = 4096, dim: int = DEFAULT_SEMANTIC_DIM) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.dim = int(dim)
        self.embedding = nn.Embedding(self.vocab_size, self.dim)
        self.embedding.weight.data.zero_()
        self.requires_grad_(False)

    @property
    def is_populated(self) -> bool:
        return bool(float(self.embedding.weight.abs().sum().item()) > 0.0)

    @torch.no_grad()
    def compile_from_text(
        self,
        text: str,
        bpe,
        window: int = 4,
        min_count: int = 2,
        context_alpha: float = 0.75,
        seed: int = 0,
    ) -> SemanticEmbedding:
        """Deterministically build L2-normalized PPMI+SVD embeddings from `text`."""
        ids = [int(i) for i in bpe.encode(" " + text).ids]
        v = self.vocab_size
        if not ids:
            self.embedding.weight.zero_()
            return self

        unigram = Counter(ids)
        pair_counts: Counter[tuple[int, int]] = Counter()
        n = len(ids)
        for i, center in enumerate(ids):
            lo = max(0, i - window)
            hi = min(n, i + window + 1)
            for j in range(lo, hi):
                if i != j:
                    pair_counts[(center, ids[j])] += 1

        total_pairs = sum(pair_counts.values())
        if total_pairs == 0:
            self.embedding.weight.zero_()
            return self

        ctx_smooth = {k: c**context_alpha for k, c in unigram.items()}
        ctx_total = sum(ctx_smooth.values())
        tok_total = sum(unigram.values())

        rows: list[int] = []
        cols: list[int] = []
        vals: list[float] = []
        for (i, j), c in pair_counts.items():
            if c < min_count:
                continue
            p_ij = c / total_pairs
            p_i = unigram[i] / tok_total
            p_j = ctx_smooth[j] / ctx_total
            pmi = math.log(p_ij / (p_i * p_j))
            if pmi > 0.0:
                rows.append(i)
                cols.append(j)
                vals.append(pmi)

        if not vals:
            self.embedding.weight.zero_()
            return self

        mat = torch.sparse_coo_tensor(
            torch.tensor([rows, cols], dtype=torch.long),
            torch.tensor(vals, dtype=torch.float32),
            size=(v, v),
        ).coalesce()

        q = min(self.dim, v - 1, len(unigram))
        gen = torch.Generator()
        gen.manual_seed(seed)
        # Deterministic SVD via seeded torch RNG state.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            u, s, _ = torch.svd_lowrank(mat, q=q, niter=4)

        emb = u * s.sqrt().unsqueeze(0)
        norms = emb.norm(dim=1, keepdim=True)
        nonzero = norms > 1e-8
        emb = torch.where(nonzero, emb / norms.clamp_min(1e-8), torch.zeros_like(emb))

        out = torch.zeros(v, self.dim, dtype=torch.float32)
        out[:, :q] = emb
        self.embedding.weight.copy_(out)
        return self

    def vector(self, token_id: int) -> Tensor:
        return self.embedding.weight[int(token_id)]

    @torch.no_grad()
    def similarity(self, id_a: int, id_b: int) -> float:
        if int(id_a) == int(id_b):
            return 1.0
        va = self.embedding.weight[int(id_a)]
        vb = self.embedding.weight[int(id_b)]
        return float((va @ vb).item())

    @torch.no_grad()
    def nearest(
        self,
        token_id: int,
        k: int = 6,
        candidate_ids: Iterable[int] | None = None,
        min_sim: float = 0.0,
        exclude_self: bool = True,
    ) -> list[tuple[int, float]]:
        """Return up to `k` nearest `(token_id, cosine_sim)` neighbors."""
        tid = int(token_id)
        qvec = self.embedding.weight[tid]
        if float(qvec.abs().sum().item()) == 0.0:
            return []

        if candidate_ids is not None:
            cands = list(dict.fromkeys(int(c) for c in candidate_ids))
            if exclude_self:
                cands = [c for c in cands if c != tid]
            if not cands:
                return []
            idx_t = torch.tensor(cands, dtype=torch.long, device=qvec.device)
            sims = self.embedding.weight[idx_t] @ qvec
            pairs = [
                (cands[i], float(sims[i].item()))
                for i in range(len(cands))
                if float(sims[i].item()) >= min_sim
            ]
            pairs.sort(key=lambda x: x[1], reverse=True)
            return pairs[:k]

        sims = self.embedding.weight @ qvec
        if exclude_self:
            sims = sims.clone()
            sims[tid] = -2.0
        top_k = min(k, self.vocab_size)
        vals, idxs = torch.topk(sims, top_k)
        return [
            (int(i.item()), float(v.item()))
            for i, v in zip(idxs, vals)
            if float(v.item()) >= min_sim
        ]

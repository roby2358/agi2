"""ex133 (local-syntax-dkqt): Compiled-Only Emission Permission vs. Hybrid Frozen-Base Residual on Whitman.

Compares 7 arms on Whitman's 38 held-out poems (17,158 BPE targets):
  A_prod             : Current /work/whitman production baseline (6.9339 bits/tok)
  B_suffix           : Compiled-only likelihood-ratio 2/3/4-gram PoE (absolute discount 0.75)
  C_completion       : Compiled-only BPE subword-completion trie gate
  D_comp_both        : Compiled-only B_suffix + C_completion
  E_hybrid_ffn       : Hybrid frozen Whitman + W=16 pooled FFN residual (GPU 0, zero-init)
  F_hybrid_attn      : Hybrid frozen Whitman + W=16 3-head causal attention + FFN residual (GPU 0)
  G_hybrid_plus_comp : Frozen F_hybrid_attn + dev-calibrated D_comp_both
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WHITMAN_DIR = Path("/work/whitman")
sys.path.insert(0, str(WHITMAN_DIR))

from bpe import NEWLINE, SPACE
from compiler import MODEL as WHITMAN_WEIGHTS, encode, split
from grounding import generate_triples
from model import Model, WINDOW

CORPUS = Path("/work/agi2/samples/whitman.txt")
OUT_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def is_boundary_token(tok):
    """True if token starts a new word (▁), is newline (⏎), or is punctuation."""
    if not tok or tok == "<unk>":
        return True
    if tok.startswith(SPACE) or tok == NEWLINE:
        return True
    return not tok[0].isalnum()


class CompiledSuffixBackoff:
    """Zero-gradient interpolated 2/3/4-gram suffix backoff with absolute discount 0.75."""

    def __init__(self, rows, n_vocab, discount=0.75):
        self.n_vocab = n_vocab
        self.discount = discount
        self.counts = {1: Counter(), 2: {}, 3: {}, 4: {}}
        self.totals = {2: Counter(), 3: Counter(), 4: Counter()}
        total1 = 0
        for row in rows:
            L = len(row)
            for i in range(L):
                t = int(row[i])
                if t == 0:
                    continue
                self.counts[1][t] += 1
                total1 += 1
                for order in (2, 3, 4):
                    if i >= order - 1:
                        ctx = tuple(int(x) for x in row[i - order + 1 : i])
                        if all(ctx):
                            b = self.counts[order].setdefault(ctx, Counter())
                            b[t] += 1
                            self.totals[order][ctx] += 1
        self.unigram = np.full(n_vocab, 1.0 / max(total1 + n_vocab, 1), dtype=np.float64)
        for t, c in self.counts[1].items():
            self.unigram[t] = (c + 1.0) / (total1 + n_vocab)
        self.unigram[0] = 1e-12
        self.unigram /= self.unigram.sum()
        self.log_uni = np.log(self.unigram + 1e-9)

    def log_ratio_delta(self, prefix):
        """Return g(h) * clip(log((P_ngram + eps) / (P_uni + eps)), -6, 6) over all vocab tokens."""
        p = self.unigram.copy()
        n_h = 0
        for order in (2, 3, 4):
            if len(prefix) >= order - 1:
                ctx = tuple(int(x) for x in prefix[-(order - 1) :])
                tot = self.totals[order].get(ctx, 0)
                if tot > 0:
                    n_h = tot
                    b = self.counts[order][ctx]
                    d = self.discount
                    lam = (d * len(b)) / tot
                    p = lam * p
                    for tok, cnt in b.items():
                        p[tok] += max(cnt - d, 0.0) / tot
        if n_h == 0:
            return np.zeros(self.n_vocab, dtype=np.float64)
        g = n_h / (n_h + 5.0)
        lr = np.clip(np.log(p + 1e-9) - self.log_uni, -6.0, 6.0)
        lr[0] = 0.0
        return g * lr


class SubwordCompletionGate:
    """Zero-gradient BPE lexical completion gate built from construction-word trie."""

    def __init__(self, rows, terms):
        self.terms = terms
        self.n_vocab = len(terms)
        self.is_bound = np.array([is_boundary_token(str(t)) for t in terms], dtype=bool)
        # Build token-sequence trie of all observed construction words (starting with ▁ or alpha).
        self.cont_counts = {}  # tuple(partial_word_ids) -> Counter(next_cont_id)
        self.end_counts = Counter()  # tuple(partial_word_ids) -> count of word completions
        for row in rows:
            cur = []
            for t in row:
                tid = int(t)
                if tid == 0:
                    cur = []
                    continue
                if self.is_bound[tid]:
                    if cur:
                        self.end_counts[tuple(cur)] += 1
                    tok_s = str(terms[tid])
                    cur = [tid] if (tok_s.startswith(SPACE) and len(tok_s) > 1 and tok_s[1].isalnum()) else []
                else:
                    if cur:
                        key = tuple(cur)
                        self.cont_counts.setdefault(key, Counter())[tid] += 1
                        cur.append(tid)
            if cur:
                self.end_counts[tuple(cur)] += 1

    def partial_word(self, prefix):
        """Extract current partial word token tuple from the end of prefix."""
        cur = []
        for t in reversed(prefix[-8:]):
            tid = int(t)
            if tid == 0:
                return ()
            if self.is_bound[tid]:
                tok_s = str(self.terms[tid])
                if tok_s.startswith(SPACE) and len(tok_s) > 1 and tok_s[1].isalnum():
                    cur.append(tid)
                    cur.reverse()
                    return tuple(cur)
                return ()
            cur.append(tid)
        return ()

    def delta(self, prefix, w_comp=1.0):
        """Logit adjustment when current partial word is an incomplete construction prefix."""
        zeros = np.zeros(self.n_vocab, dtype=np.float64)
        if not w_comp:
            return zeros
        pw = self.partial_word(prefix)
        if not pw:
            return zeros
        cc = self.cont_counts.get(pw)
        if not cc:
            return zeros
        n_cont = sum(cc.values())
        n_end = self.end_counts.get(pw, 0)
        p_cont = n_cont / (n_cont + n_end + 1.0)
        if p_cont < 0.55:
            return zeros
        out = zeros
        # Penalize premature boundary tokens proportionally to continuation probability,
        # and boost observed trie continuations.
        strength = w_comp * (p_cont - 0.5) * 2.0
        out[self.is_bound] = -strength
        for tid, cnt in cc.items():
            out[tid] = strength * (0.5 + 0.5 * cnt / n_cont)
        out[0] = 0.0
        return out


class HybridFFNResidual(nn.Module):
    """W=16 learned positional pooling + 512->64->512 GELU FFN residual over frozen Whitman."""

    def __init__(self, emb_np, ctx_len=16, hidden=64):
        super().__init__()
        self.ctx_len = ctx_len
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_np, dtype=torch.float32), freeze=True)
        d = emb_np.shape[1]
        self.pos_w = nn.Parameter(torch.zeros(ctx_len))
        self.fc1 = nn.Linear(d, hidden)
        self.drop = nn.Dropout(0.15)
        self.fc2 = nn.Linear(hidden, d)
        self.out = nn.Linear(d, emb_np.shape[0], bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        # x: (B, L) padded with 0 on left
        mask = (x != 0).float()
        w = torch.softmax(self.pos_w.unsqueeze(0) + (1.0 - mask) * (-1e9), dim=-1) * mask
        h = (w.unsqueeze(-1) * self.emb(x)).sum(dim=1)
        h = self.fc2(self.drop(F.gelu(self.fc1(h))))
        delta = self.out(h)
        delta[:, 0] = 0.0
        return delta


class HybridAttnResidual(nn.Module):
    """W=16 3-head causal local attention (d_head=16) + FFN residual over frozen Whitman."""

    def __init__(self, emb_np, ctx_len=16, n_heads=3, head_dim=16, hidden=64):
        super().__init__()
        self.ctx_len = ctx_len
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.emb = nn.Embedding.from_pretrained(torch.tensor(emb_np, dtype=torch.float32), freeze=True)
        d = emb_np.shape[1]
        inner = n_heads * head_dim
        self.pos_emb = nn.Parameter(torch.randn(ctx_len, inner) * 0.02)
        self.q_proj = nn.Linear(d, inner, bias=False)
        self.k_proj = nn.Linear(d, inner, bias=False)
        self.v_proj = nn.Linear(d, inner, bias=False)
        self.o_proj = nn.Linear(inner, d, bias=False)
        self.ln = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, hidden)
        self.drop = nn.Dropout(0.15)
        self.fc2 = nn.Linear(hidden, d)
        self.out = nn.Linear(d, emb_np.shape[0], bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x):
        # Attend from the last position (query) over all valid positions in x (B, L).
        B, L = x.shape
        e = self.emb(x)  # (B, L, d)
        q = self.q_proj(e[:, -1:, :]) + self.pos_emb[-1:].unsqueeze(0)  # (B, 1, inner)
        k = self.k_proj(e) + self.pos_emb[:L].unsqueeze(0)  # (B, L, inner)
        v = self.v_proj(e)  # (B, L, inner)
        q = q.view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = (x == 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
        scores = scores.masked_fill(mask, -1e9)
        attn = torch.softmax(scores, dim=-1)
        attn = attn.masked_fill(mask, 0.0)
        ctx = (attn @ v).transpose(1, 2).contiguous().view(B, -1)
        h = self.ln(e[:, -1, :] + self.o_proj(ctx))
        h = h + self.fc2(self.drop(F.gelu(self.fc1(h))))
        delta = self.out(h)
        delta[:, 0] = 0.0
        return delta


def cache_frozen_split(model, rows, max_targets=None, seed=133):
    """Cache frozen Model.predict() probabilities, W=16 contexts, prefixes, and targets."""
    rng = np.random.default_rng(seed)
    order = list(range(len(rows)))
    if max_targets is not None:
        rng.shuffle(order)

    ctxs, probs, tgts, prefs = [], [], [], []
    for r_idx in order:
        row = rows[r_idx]
        step = 1 if max_targets is None else max(1, len(row) // 120)
        for i in range(1, len(row)):
            if row[i] == 0:
                continue
            if max_targets is not None and ((i - 1) % step != 0):
                continue
            pref = row[max(0, i - WINDOW) : i]
            p = model.predict(pref)
            c16 = np.zeros(16, dtype=np.int64)
            tail = pref[-16:]
            c16[-len(tail) :] = tail
            ctxs.append(c16)
            probs.append(p.astype(np.float32))
            tgts.append(int(row[i]))
            prefs.append(pref)
            if max_targets is not None and len(tgts) >= max_targets:
                break
        if max_targets is not None and len(tgts) >= max_targets:
            break
    return {
        "ctx": np.asarray(ctxs, dtype=np.int64),
        "probs": np.asarray(probs, dtype=np.float32),
        "targets": np.asarray(tgts, dtype=np.int64),
        "prefixes": prefs,
    }


def eval_from_logp(logp_mat, data, is_bound):
    """Compute All, Rep, New, CondAbsent, Top-1, Top-32, within-word vs. word-initial bits."""
    # logp_mat: (N, V) float64 unnormalized or normalized log-probs
    totals = np.zeros((3, 4), dtype=np.float64)
    counts = np.zeros(3, dtype=int)
    in_word_bits, in_word_n, prem_term = 0.0, 0, 0
    init_bits, init_n = 0.0, 0

    for i, (pref, tgt) in enumerate(zip(data["prefixes"], data["targets"])):
        lp = logp_mat[i]
        m = lp.max()
        p = np.exp(lp - m)
        p[0] = 0.0
        p /= p.sum()
        b = -np.log2(max(float(p[tgt]), 1e-15))
        rep = tgt in pref
        g = [0, 1 if rep else 2]
        counts[g] += 1
        cond = p[tgt] / max(1.0 - p[np.unique(pref)].sum(), 1e-12) if not rep else p[tgt]
        totals[g] += [b, p.argmax() == tgt, (p > p[tgt]).sum() < 32, -np.log2(max(float(cond), 1e-15))]
        if not is_bound[tgt]:
            in_word_bits += b
            in_word_n += 1
            if is_bound[int(p.argmax())]:
                prem_term += 1
        else:
            init_bits += b
            init_n += 1

    a = totals[0] / counts[0]
    r = totals[1] / counts[1]
    nw = totals[2] / counts[2]
    return {
        "all_bits": float(a[0]),
        "all_top1": float(a[1]),
        "all_top32": float(a[2]),
        "rep_bits": float(r[0]),
        "new_bits": float(nw[0]),
        "cond_absent_bits": float(nw[3]),
        "in_word_bits": float(in_word_bits / max(in_word_n, 1)),
        "word_init_bits": float(init_bits / max(init_n, 1)),
        "premature_term_rate": float(prem_term / max(in_word_n, 1)),
    }


def train_hybrid(net, tr_data, dv_data, max_epochs=25, patience=4):
    net = net.to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=0.01)

    tr_ctx = torch.tensor(tr_data["ctx"], dtype=torch.long, device=DEVICE)
    tr_lp = torch.log(torch.tensor(tr_data["probs"], dtype=torch.float32, device=DEVICE).clamp_min(1e-12))
    tr_lp[:, 0] = -1e9
    tr_y = torch.tensor(tr_data["targets"], dtype=torch.long, device=DEVICE)

    dv_ctx = torch.tensor(dv_data["ctx"], dtype=torch.long, device=DEVICE)
    dv_lp = torch.log(torch.tensor(dv_data["probs"], dtype=torch.float32, device=DEVICE).clamp_min(1e-12))
    dv_lp[:, 0] = -1e9
    dv_y = torch.tensor(dv_data["targets"], dtype=torch.long, device=DEVICE)

    # Verify zero-init equivalence.
    net.eval()
    with torch.no_grad():
        init_dv_bits = float(F.cross_entropy(dv_lp + net(dv_ctx), dv_y).item() / np.log(2.0))

    best_dv = init_dv_bits
    best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    bad = 0
    n_tr = len(tr_y)
    bs = 512

    for ep in range(max_epochs):
        net.train()
        perm = torch.randperm(n_tr, device=DEVICE)
        for s in range(0, n_tr, bs):
            idx = perm[s : s + bs]
            opt.zero_grad()
            logits = tr_lp[idx] + net(tr_ctx[idx])
            loss = F.cross_entropy(logits, tr_y[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        net.eval()
        with torch.no_grad():
            dv_bits = float(F.cross_entropy(dv_lp + net(dv_ctx), dv_y).item() / np.log(2.0))
        if dv_bits < best_dv - 1e-4:
            best_dv = dv_bits
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    net.load_state_dict(best_state)
    net.eval()
    return net, init_dv_bits, best_dv


def hybrid_delta(net, data):
    net.eval()
    out = []
    with torch.no_grad():
        for s in range(0, len(data["ctx"]), 1024):
            c = torch.tensor(data["ctx"][s : s + 1024], dtype=torch.long, device=DEVICE)
            out.append(net(c).cpu().numpy().astype(np.float64))
    return np.concatenate(out, axis=0)


def eval_generation_fluency(model, openings, step_fn, length=96, seeds=(97, 101)):
    """Measure repeated 4-grams, immediate dup words ('I I'), 2-gram loops ('and I and I'), and samples."""
    rep4_tok, dup_word, loop2_word = [], [], []
    samples = []
    for o_idx, prompt in enumerate(openings):
        for sd in seeds:
            rng = np.random.default_rng(sd)
            ids = list(model.encode(prompt))
            start = len(ids)
            for _ in range(length):
                p = step_fn(ids)
                p = p.copy()
                p[ids[-8:]] *= 0.5
                top = np.argsort(-p, kind="stable")[:32]
                ids.append(int(rng.choice(top, p=p[top] / p[top].sum())))
            gen_ids = ids[start:]
            # Token 4-gram repetition
            ng4 = [tuple(gen_ids[i : i + 4]) for i in range(len(gen_ids) - 3)]
            rep4_tok.append(1.0 - len(set(ng4)) / max(len(ng4), 1))
            text = model.decode(gen_ids)
            wds = [w.lower() for w in text.split() if w.isalpha()]
            dups = sum(1 for a, b in zip(wds, wds[1:]) if a == b)
            dup_word.append(dups / max(len(wds) - 1, 1))
            l2 = sum(1 for i in range(len(wds) - 3) if wds[i : i + 2] == wds[i + 2 : i + 4])
            loop2_word.append(l2 / max(len(wds) - 3, 1))
            if o_idx < 2 and sd == 97:
                samples.append(f"{prompt} {text[:160]}")
    return {
        "rep4_tok": float(np.mean(rep4_tok)),
        "dup_word_rate": float(np.mean(dup_word)),
        "loop2_word_rate": float(np.mean(loop2_word)),
        "samples": samples,
    }


def main():
    t0 = time.time()
    print(f"Running ex133 on device={DEVICE}...")
    with np.load(WHITMAN_WEIGHTS) as bank:
        model = Model(bank)
        merges = bank["merges"]
        emb_np = bank["embedding"].astype(np.float32)

    train_all, test_poems = split(CORPUS)
    dev_poems = train_all[: len(test_poems)]
    const_poems = train_all[len(test_poems) :]
    triples = list(generate_triples())

    const_rows = encode(const_poems, model.terms, merges)
    const_all_rows = encode(const_poems + triples, model.terms, merges)
    dev_rows = encode(dev_poems, model.terms, merges)
    test_rows = encode(test_poems, model.terms, merges)
    is_bound = np.array([is_boundary_token(str(t)) for t in model.terms], dtype=bool)

    # 1. Compile B_suffix and C_completion from construction streams (zero gradients).
    print("Compiling 2/3/4-gram suffix backoff and BPE subword-completion trie...")
    suffix_model = CompiledSuffixBackoff(const_all_rows, len(model.terms), discount=0.75)
    comp_gate = SubwordCompletionGate(const_all_rows, model.terms)

    # 2. Cache frozen production Whitman probabilities on construction (25K), dev (all 38), and test (all 38).
    print("Caching frozen Model.predict() on construction (25K), dev (38 poems), test (38 poems)...")
    tr_data = cache_frozen_split(model, const_rows, max_targets=20000, seed=133)
    dv_data = cache_frozen_split(model, dev_rows, max_targets=6000, seed=134)
    te_data = cache_frozen_split(model, test_rows, max_targets=None, seed=135)
    print(f"Cached tr={len(tr_data['targets'])}, dv={len(dv_data['targets'])}, te={len(te_data['targets'])} ({time.time()-t0:.1f}s)")

    dv_base_lp = np.log(np.clip(dv_data["probs"].astype(np.float64), 1e-12, 1.0))
    te_base_lp = np.log(np.clip(te_data["probs"].astype(np.float64), 1e-12, 1.0))

    # Verify exact production baseline on held-out 38 poems.
    res_prod = eval_from_logp(te_base_lp, te_data, is_bound)
    print(f"\nA_prod verified: All={res_prod['all_bits']:.4f} Top1={res_prod['all_top1']:.2%} CondAbs={res_prod['cond_absent_bits']:.4f} InWord={res_prod['in_word_bits']:.4f} PremTerm={res_prod['premature_term_rate']:.2%}")

    # Precompute suffix and completion deltas on dev and test.
    dv_suf = np.array([suffix_model.log_ratio_delta(p) for p in dv_data["prefixes"]], dtype=np.float64)
    te_suf = np.array([suffix_model.log_ratio_delta(p) for p in te_data["prefixes"]], dtype=np.float64)
    dv_cmp = np.array([comp_gate.delta(p, 1.0) for p in dv_data["prefixes"]], dtype=np.float64)
    te_cmp = np.array([comp_gate.delta(p, 1.0) for p in te_data["prefixes"]], dtype=np.float64)

    # Calibrate w_suf and w_cmp on dev.
    best_ws, best_dv_s = 0.0, float("inf")
    for w in (0.05, 0.10, 0.20, 0.35, 0.50, 0.75):
        b = eval_from_logp(dv_base_lp + w * dv_suf, dv_data, is_bound)["all_bits"]
        if b < best_dv_s:
            best_dv_s, best_ws = b, w

    best_wc, best_dv_c = 0.0, float("inf")
    for w in (0.25, 0.50, 1.0, 1.5, 2.0):
        b = eval_from_logp(dv_base_lp + w * dv_cmp, dv_data, is_bound)["all_bits"]
        if b < best_dv_c:
            best_dv_c, best_wc = b, w
    print(f"Dev calibrated: w_suf={best_ws} (dev={best_dv_s:.4f}), w_cmp={best_wc} (dev={best_dv_c:.4f})")

    # 3. Train Hybrid E_hybrid_ffn and F_hybrid_attn on GPU 0 over frozen Whitman log-probs.
    print("Training E_hybrid_ffn and F_hybrid_attn on GPU 0...")
    torch.manual_seed(133)
    net_ffn, init_f, best_f = train_hybrid(HybridFFNResidual(emb_np), tr_data, dv_data)
    print(f"  E_hybrid_ffn : init_dev={init_f:.4f} -> best_dev={best_f:.4f}")

    torch.manual_seed(133)
    net_attn, init_a, best_a = train_hybrid(HybridAttnResidual(emb_np), tr_data, dv_data)
    print(f"  F_hybrid_attn: init_dev={init_a:.4f} -> best_dev={best_a:.4f}")

    dv_h_attn = hybrid_delta(net_attn, dv_data)
    te_h_ffn = hybrid_delta(net_ffn, te_data)
    te_h_attn = hybrid_delta(net_attn, te_data)

    # Calibrate compiled weight on top of frozen F_hybrid_attn on dev for G_hybrid_plus_comp.
    best_wg, best_dv_g = 0.0, float("inf")
    for w in (0.0, 0.05, 0.10, 0.20, 0.35):
        b = eval_from_logp(dv_base_lp + dv_h_attn + w * dv_suf + best_wc * dv_cmp, dv_data, is_bound)["all_bits"]
        if b < best_dv_g:
            best_dv_g, best_wg = b, w

    # 4. Evaluate all 7 arms on held-out 38 poems (17,158 targets).
    arms_lp = {
        "A_prod": te_base_lp,
        "B_suffix": te_base_lp + best_ws * te_suf,
        "C_completion": te_base_lp + best_wc * te_cmp,
        "D_comp_both": te_base_lp + best_ws * te_suf + best_wc * te_cmp,
        "E_hybrid_ffn": te_base_lp + te_h_ffn,
        "F_hybrid_attn": te_base_lp + te_h_attn,
        "G_hybrid_plus_comp": te_base_lp + te_h_attn + best_wg * te_suf + best_wc * te_cmp,
    }

    print("\n=== Held-out 38 Whitman Poems (17,158 BPE targets) ===")
    pred_results = {}
    for name, lp in arms_lp.items():
        r = eval_from_logp(lp, te_data, is_bound)
        pred_results[name] = r
        print(
            f"  {name:18}: All={r['all_bits']:.4f} Top1={r['all_top1']:.2%} Top32={r['all_top32']:.2%} | "
            f"CondAbs={r['cond_absent_bits']:.4f} | InWord={r['in_word_bits']:.4f} PremTerm={r['premature_term_rate']:.2%}"
        )

    # 5. Free-generation fluency (10 held-out openings x 2 seeds x 96 tokens) for A_prod, D_comp_both, F_hybrid_attn, G_hybrid_plus_comp.
    openings = [" ".join(p.split()[:6]) for p in test_poems[:10]]

    def make_step_fn(use_suf=0.0, use_cmp=0.0, net=None):
        def _step(ids):
            p = model.predict(ids)
            lp = np.log(np.clip(p, 1e-12, 1.0))
            if use_suf:
                lp += use_suf * suffix_model.log_ratio_delta(ids)
            if use_cmp:
                lp += use_cmp * comp_gate.delta(ids, 1.0)
            if net is not None:
                c16 = np.zeros(16, dtype=np.int64)
                tail = ids[-16:]
                c16[-len(tail) :] = tail
                with torch.no_grad():
                    d = net(torch.tensor(c16, dtype=torch.long, device=DEVICE).unsqueeze(0))[0].cpu().numpy()
                lp += d
            lp -= lp.max()
            q = np.exp(lp)
            q[0] = 0.0
            return q / q.sum()
        return _step

    print("\n=== Free-Generation Fluency (10 held-out openings x 2 seeds x 96 tokens) ===")
    gen_results = {}
    for name, fn in (
        ("A_prod", make_step_fn()),
        ("D_comp_both", make_step_fn(use_suf=best_ws, use_cmp=best_wc)),
        ("F_hybrid_attn", make_step_fn(net=net_attn)),
        ("G_hybrid_plus_comp", make_step_fn(use_suf=best_wg, use_cmp=best_wc, net=net_attn)),
    ):
        gr = eval_generation_fluency(model, openings, fn)
        gen_results[name] = gr
        print(
            f"  {name:18}: rep4={gr['rep4_tok']:.2%} | dup_word={gr['dup_word_rate']:.2%} | "
            f"loop2={gr['loop2_word_rate']:.2%}"
        )

    out = {
        "dev_calibration": {"w_suf": best_ws, "w_cmp": best_wc, "w_suf_after_hybrid": best_wg},
        "held_out_prediction": pred_results,
        "free_generation": gen_results,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT_DIR / 'results.json'} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()

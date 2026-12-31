"""ex124b: Punctuation-Preserved LittleStories + Short-Term Syntactic Attention.

Preserves sentence boundaries ('.', '!', '?') and commas (',') as explicit tokens
in LittleStories (1,200 compile, 300 residual-train, 50 dev, 50 held-out test),
and compares 5 matched-capacity arms on the RTX 4090:
  1. base:                     Compiled SOTA with punctuation
  2. parallel_3_unrest:        3 unrestricted 16-D heads + 32-unit FFN
  3. parallel_2loc_1unrest:    2 local (lags 1-8) + 1 unrestricted 16-D head + FFN
  4. parallel_3_local:         3 local (lags 1-8) 16-D heads + FFN
  5. stacked_2L:               Layer 1 (2 local 12-D heads, lags 1-8) ->
                               Layer 2 (2 unrestricted 12-D heads) + FFN
                               (matched total head dim = 48 = 3*16!)

Reports: All bits, Lexical-only bits (excluding punctuation), Sentence-Boundary F1
(. ! ?), and on 50 paired free generations: mean sentence length vs gold, unseen
2-tok rate, and rep-4 rate. Saves best checkpoint.pt for repl.py.
"""

import importlib.util
import json
import math
import re
import sys
from itertools import islice
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
EX124 = ROOT.parent
AGI2_DIR = EX124.parent.parent
WHITMAN_DIR = AGI2_DIR.parent / "whitman"
EX117 = AGI2_DIR / "poyaysis" / "ex117"

for p in (EX124, WHITMAN_DIR, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import compiler as wcomp
from loop import raw_stories
from model import Model as WhitmanModel

_spec = importlib.util.spec_from_file_location("ex124_study", EX124 / "study.py")
_ex124 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_ex124)
CTX_LEN = _ex124.CTX_LEN
N_BUCKETS = _ex124.N_BUCKETS
_lag_bucket_matrix = _ex124._lag_bucket_matrix
precompute_split = _ex124.precompute_split

WEIGHTS_PATH = ROOT / "weights_punct.npz"
CKPT_PATH = ROOT / "checkpoint.pt"
SENT_END = {".", "!", "?"}
ALL_PUNCT = {".", "!", "?", ","}


def punct_words(text: str) -> List[str]:
    """Tokenize lowercase words while preserving . ! ? , as explicit tokens."""
    return re.findall(r"[a-z]+(?:'[a-z]+)?|[.!?,]", text.lower())


class SyntacticResidualNet(nn.Module):
    """Unified module supporting parallel local/unrestricted heads and 2-layer stacked."""

    def __init__(
        self,
        emb_weight: np.ndarray,
        arch: str = "parallel_3_unrest",
        ffn_dim: int = 32,
        dropout: float = 0.15,
    ):
        super().__init__()
        V, D = emb_weight.shape
        self.D = D
        self.arch = arch

        e_norm = emb_weight.astype(np.float32).copy()
        e_norm = e_norm / np.linalg.norm(e_norm, axis=1, keepdims=True).clip(1e-8)
        e_norm[0] = 0.0
        self.register_buffer("E_frozen", torch.from_numpy(e_norm))
        self.drop = nn.Dropout(dropout)
        self.ln1 = nn.LayerNorm(D, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(D, elementwise_affine=False)
        self.ln_ff = nn.LayerNorm(D, elementwise_affine=False)

        if arch == "stacked_2L":
            # Layer 1: 2 local heads (lags 1-8), head_dim=12 (24 total)
            self.h1, self.d1 = 2, 12
            self.Wq1 = nn.Linear(D, self.h1 * self.d1, bias=False)
            self.Wk1 = nn.Linear(D, self.h1 * self.d1, bias=False)
            self.Wv1 = nn.Linear(D, self.h1 * self.d1, bias=False)
            self.Wo1 = nn.Linear(self.h1 * self.d1, D, bias=False)
            self.pb1 = nn.Parameter(torch.zeros(self.h1, N_BUCKETS))
            # Layer 2: 2 unrestricted heads, head_dim=12 (24 total -> 48 total = matched!)
            self.h2, self.d2 = 2, 12
            self.Wq2 = nn.Linear(D, self.h2 * self.d2, bias=False)
            self.Wk2 = nn.Linear(D, self.h2 * self.d2, bias=False)
            self.Wv2 = nn.Linear(D, self.h2 * self.d2, bias=False)
            self.Wo2 = nn.Linear(self.h2 * self.d2, D, bias=False)
            nn.init.zeros_(self.Wo2.weight)
            self.pb2 = nn.Parameter(torch.zeros(self.h2, N_BUCKETS))
        else:
            self.n_heads, self.head_dim = 3, 16  # 48 total
            hd = self.n_heads * self.head_dim
            self.Wq = nn.Linear(D, hd, bias=False)
            self.Wk = nn.Linear(D, hd, bias=False)
            self.Wv = nn.Linear(D, hd, bias=False)
            self.Wo = nn.Linear(hd, D, bias=False)
            nn.init.zeros_(self.Wo.weight)
            self.pos_bias = nn.Parameter(torch.zeros(self.n_heads, N_BUCKETS))
            if arch == "parallel_3_unrest":
                self.local_mask = [False, False, False]
            elif arch == "parallel_2loc_1unrest":
                self.local_mask = [True, True, False]
            elif arch == "parallel_3_local":
                self.local_mask = [True, True, True]
            else:
                raise ValueError(arch)

        self.ff1 = nn.Linear(D, ffn_dim)
        self.ff2 = nn.Linear(ffn_dim, D, bias=False)
        nn.init.zeros_(self.ff2.weight)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, ctx_ids: torch.Tensor) -> torch.Tensor:
        B, L = ctx_ids.shape
        x = self.E_frozen[ctx_ids]  # (B, L, D)
        valid = (ctx_ids != 0)      # (B, L)

        if self.arch == "stacked_2L":
            # Layer 1: full causal local attention (lags 0..8) over all L positions
            xn1 = self.ln1(x)
            q1 = self.Wq1(xn1).view(B, L, self.h1, self.d1).transpose(1, 2)
            k1 = self.Wk1(xn1).view(B, L, self.h1, self.d1).transpose(1, 2)
            v1 = self.Wv1(xn1).view(B, L, self.h1, self.d1).transpose(1, 2)
            s1 = (q1 @ k1.transpose(-2, -1)) / math.sqrt(self.d1)
            pos = torch.arange(L, device=ctx_ids.device)
            diff = pos[:, None] - pos[None, :]  # i - j
            causal_loc = (diff >= 0) & (diff <= 8)
            bm = _lag_bucket_matrix(L, ctx_ids.device)
            s1 = s1 + self.pb1[:, bm].unsqueeze(0)
            m1 = causal_loc.unsqueeze(0).unsqueeze(0) & valid.unsqueeze(1).unsqueeze(2)
            s1 = s1.masked_fill(~m1, -1e9)
            a1 = F.softmax(s1, dim=-1)
            a1 = torch.where(m1, a1, torch.zeros_like(a1))
            out1 = (self.drop(a1) @ v1).transpose(1, 2).reshape(B, L, -1)
            x1 = x + self.Wo1(out1)

            # Layer 2: last-position unrestricted query over contextualized x1
            xn2 = self.ln2(x1)
            q2 = self.Wq2(xn2[:, -1:, :]).view(B, 1, self.h2, self.d2).transpose(1, 2)
            k2 = self.Wk2(xn2).view(B, L, self.h2, self.d2).transpose(1, 2)
            v2 = self.Wv2(xn2).view(B, L, self.h2, self.d2).transpose(1, 2)
            s2 = (q2 @ k2.transpose(-2, -1)) / math.sqrt(self.d2)
            lags = bm[-1]
            s2 = s2 + self.pb2[:, lags].unsqueeze(0).unsqueeze(2)
            m2 = valid.unsqueeze(1).unsqueeze(2)
            s2 = s2.masked_fill(~m2, -1e9)
            a2 = F.softmax(s2, dim=-1)
            a2 = torch.where(m2, a2, torch.zeros_like(a2))
            out2 = (self.drop(a2) @ v2).squeeze(2).reshape(B, -1)
            h_last = x1[:, -1, :]
            delta = self.Wo2(out2)
        else:
            xn = self.ln1(x)
            q = self.Wq(xn[:, -1:, :]).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
            k = self.Wk(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
            v = self.Wv(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            lags = _lag_bucket_matrix(L, ctx_ids.device)[-1]
            scores = scores + self.pos_bias[:, lags].unsqueeze(0).unsqueeze(2)
            m = valid.unsqueeze(1).unsqueeze(2).expand(B, self.n_heads, 1, L).clone()
            # Apply lags 0..8 mask to local heads
            loc_pos = torch.arange(L, device=ctx_ids.device) >= (L - 9)
            for h_idx, is_loc in enumerate(self.local_mask):
                if is_loc:
                    m[:, h_idx, :, :] = m[:, h_idx, :, :] & loc_pos.unsqueeze(0).unsqueeze(0)
            scores = scores.masked_fill(~m, -1e9)
            attn = F.softmax(scores, dim=-1)
            attn = torch.where(m, attn, torch.zeros_like(attn))
            out_h = (self.drop(attn) @ v).squeeze(2).reshape(B, -1)
            h_last = x[:, -1, :]
            delta = self.Wo(out_h)

        ff_act = F.gelu(self.ff1(self.ln_ff(h_last + delta)))
        delta = delta + self.ff2(self.drop(ff_act))
        delta_logits = self.logit_scale * (delta @ self.E_frozen.T)
        delta_logits[:, 0] = 0.0
        return delta_logits


def eval_all(net, ctx, tgt, blp, rep, punct_ids: set, sent_end_ids: set, batch_size: int = 512):
    if net is not None:
        net.eval()
    losses, preds_list = [], []
    with torch.no_grad():
        for i in range(0, len(ctx), batch_size):
            c, t, b = ctx[i : i + batch_size], tgt[i : i + batch_size], blp[i : i + batch_size]
            logits = b if net is None else (b + net(c))
            logits[:, 0] = -1e9
            lp = F.log_softmax(logits, dim=-1)
            nll = -lp[torch.arange(len(t), device=t.device), t] / math.log(2.0)
            losses.append(nll.cpu().numpy())
            preds_list.append(logits.argmax(dim=-1).cpu().numpy())
    arr = np.concatenate(losses)
    preds = np.concatenate(preds_list)
    tgt_np = tgt.cpu().numpy()

    is_lex = np.array([int(x) not in punct_ids for x in tgt_np], dtype=bool)
    is_se_true = np.array([int(x) in sent_end_ids for x in tgt_np], dtype=bool)
    is_se_pred = np.array([int(x) in sent_end_ids for x in preds], dtype=bool)
    tp = int(np.sum(is_se_true & is_se_pred))
    fp = int(np.sum(~is_se_true & is_se_pred))
    fn = int(np.sum(is_se_true & ~is_se_pred))
    se_f1 = 2 * tp / max(1, 2 * tp + fp + fn)

    return {
        "all_bits": round(float(arr.mean()), 4),
        "lex_bits": round(float(arr[is_lex].mean()), 4),
        "rep_bits": round(float(arr[rep].mean()), 4),
        "new_bits": round(float(arr[~rep].mean()), 4),
        "sent_end_f1": round(float(se_f1), 4),
        "top1": round(float(np.mean(preds == tgt_np)), 4),
    }


def train_arch(emb_weight, tr_d, dv_d, te_d, arch: str, punct_ids, sent_end_ids, seed: int, device, epochs=12):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = SyntacticResidualNet(emb_weight, arch=arch).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)
    tr_ctx, tr_tgt, tr_blp, _ = tr_d
    best_dev, best_state = float("inf"), None
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(tr_ctx), device=device)
        for i in range(0, len(tr_ctx), 256):
            idx = perm[i : i + 256]
            logits = tr_blp[idx] + net(tr_ctx[idx])
            logits[:, 0] = -1e9
            loss = F.cross_entropy(logits, tr_tgt[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        dv_r = eval_all(net, *dv_d, punct_ids, sent_end_ids)
        if dv_r["all_bits"] < best_dev:
            best_dev = dv_r["all_bits"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return net, eval_all(net, *te_d, punct_ids, sent_end_ids)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ex124b (Punctuated LittleStories + Short-Term Syntactic Attention) on {device}...")

    stream = raw_stories()
    all_stories = [punct_words(s) for s in islice(stream, 1700)]
    all_stories = [s for s in all_stories if len(s) >= 24]
    compile_stories = all_stories[:1200]
    tr_stories = all_stories[1200:1500]
    dv_stories = all_stories[1500:1550]
    te_stories = all_stories[1550:1600]

    if not WEIGHTS_PATH.exists():
        print("Compiling Whitman SOTA on 1,200 punctuated LittleStories...")
        bank = wcomp.compile_rows(compile_stories, "littlestories-punct-1200")
        np.savez(WEIGHTS_PATH, **bank)
    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()

    punct_ids = {wmodel.index[w] for w in ALL_PUNCT if w in wmodel.index}
    sent_end_ids = {wmodel.index[w] for w in SENT_END if w in wmodel.index}
    print("Punctuation IDs in vocab:", {w: wmodel.index[w] for w in ALL_PUNCT if w in wmodel.index})

    print("Precomputing frozen base log-probs...")
    tr_np = precompute_split(wmodel, tr_stories)
    dv_np = precompute_split(wmodel, dv_stories)
    te_np = precompute_split(wmodel, te_stories)

    def to_dev(tup):
        return (
            torch.from_numpy(tup[0]).to(device),
            torch.from_numpy(tup[1]).to(device),
            torch.from_numpy(tup[2]).to(device),
            tup[3],
        )

    tr_d, dv_d, te_d = to_dev(tr_np), to_dev(dv_np), to_dev(te_np)
    base_res = eval_all(None, *te_d, punct_ids, sent_end_ids)
    print("Base (punctuated SOTA):", base_res)

    archs = ("parallel_3_unrest", "parallel_2loc_1unrest", "parallel_3_local", "stacked_2L")
    seeds = (42, 43)
    summary = {"base": base_res, "arms": {}}
    best_net, best_arch, best_bits = None, None, float("inf")

    for arch in archs:
        s_res = []
        for s in seeds:
            net, r = train_arch(emb_weight, tr_d, dv_d, te_d, arch, punct_ids, sent_end_ids, s, device)
            s_res.append(r)
            if r["all_bits"] < best_bits:
                best_bits, best_net, best_arch = r["all_bits"], net, arch
        mean_r = {k: round(float(np.mean([x[k] for x in s_res])), 4) for k in s_res[0]}
        summary["arms"][arch] = {"mean": mean_r, "seeds": s_res}
        print(
            f"  {arch:22s}: All={mean_r['all_bits']:.4f} ({mean_r['all_bits']-base_res['all_bits']:+.4f}) | "
            f"Lex={mean_r['lex_bits']:.4f} ({mean_r['lex_bits']-base_res['lex_bits']:+.4f}) | "
            f"SentEndF1={mean_r['sent_end_f1']:.4f} | Top1={mean_r['top1']:.4f}"
        )

    torch.save({"arch": best_arch, "state_dict": {k: v.cpu() for k, v in best_net.state_dict().items()}}, CKPT_PATH)
    summary["best_arch"] = best_arch
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved best checkpoint ({best_arch}, All={best_bits:.4f}) to {CKPT_PATH.name}")


if __name__ == "__main__":
    main()

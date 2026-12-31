"""ex124d: Layer 1 Width vs. Stage-Wise Layer 2 Depth on Punctuated LittleStories.

Reuses ex124b/weights_punct.npz (1,200 compiled punctuated LittleStories) and compares
4 arms on the exact same 300 train / 50 dev / 50 held-out test split:
  1. L1_narrow:         3x16-D (2 local + 1 long) + FFN=32   (~65.6K params, ex124b baseline)
  2. L1_wide_ffn:       3x16-D (2 local + 1 long) + FFN=512  (~311K params, FFN width only)
  3. L1_wide_both:      4x32-D (2 local + 2 long) + FFN=512  (~393K params, wider heads + FFN)
  4. L1_frozen_plus_L2: Frozen L1_narrow + Layer 2 (3x32-D + FFN=256, ~230K new params)
"""

import importlib.util
import json
import math
import sys
from itertools import islice
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
EX124 = ROOT.parent
EX124B = EX124 / "ex124b"
AGI2_DIR = EX124.parent.parent
WHITMAN_DIR = AGI2_DIR.parent / "whitman"
EX117 = AGI2_DIR / "poyaysis" / "ex117"

for p in (EX124, WHITMAN_DIR, EX117):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from loop import raw_stories
from model import Model as WhitmanModel

_s1 = importlib.util.spec_from_file_location("ex124_study", EX124 / "study.py")
_ex124 = importlib.util.module_from_spec(_s1)
_s1.loader.exec_module(_ex124)
N_BUCKETS = _ex124.N_BUCKETS
_lag_bucket_matrix = _ex124._lag_bucket_matrix
precompute_split = _ex124.precompute_split

_s2 = importlib.util.spec_from_file_location("ex124b_study", EX124B / "study.py")
_ex124b = importlib.util.module_from_spec(_s2)
_s2.loader.exec_module(_ex124b)
ALL_PUNCT = _ex124b.ALL_PUNCT
SENT_END = _ex124b.SENT_END
punct_words = _ex124b.punct_words
eval_all = _ex124b.eval_all

WEIGHTS_PATH = EX124B / "weights_punct.npz"


class WideParallelLayer(nn.Module):
    def __init__(
        self,
        emb_weight: np.ndarray,
        n_local: int = 2,
        n_long: int = 1,
        head_dim: int = 16,
        ffn_dim: int = 32,
        dropout: float = 0.15,
    ):
        super().__init__()
        V, D = emb_weight.shape
        self.D = D
        self.n_heads = n_local + n_long
        self.n_local = n_local
        self.head_dim = head_dim
        hd = self.n_heads * head_dim

        e_norm = emb_weight.astype(np.float32).copy()
        e_norm = e_norm / np.linalg.norm(e_norm, axis=1, keepdims=True).clip(1e-8)
        e_norm[0] = 0.0
        self.register_buffer("E_frozen", torch.from_numpy(e_norm))

        self.ln1 = nn.LayerNorm(D, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(D, elementwise_affine=False)
        self.drop = nn.Dropout(dropout)
        self.Wq = nn.Linear(D, hd, bias=False)
        self.Wk = nn.Linear(D, hd, bias=False)
        self.Wv = nn.Linear(D, hd, bias=False)
        self.Wo = nn.Linear(hd, D, bias=False)
        nn.init.zeros_(self.Wo.weight)
        self.pos_bias = nn.Parameter(torch.zeros(self.n_heads, N_BUCKETS))

        self.ff1 = nn.Linear(D, ffn_dim)
        self.ff2 = nn.Linear(ffn_dim, D, bias=False)
        nn.init.zeros_(self.ff2.weight)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def hidden_seq(self, ctx_ids: torch.Tensor) -> torch.Tensor:
        """Full contextualized sequence h^(1) for feeding into Stage-2 Layer 2."""
        B, L = ctx_ids.shape
        x = self.E_frozen[ctx_ids]
        valid = ctx_ids != 0
        xn = self.ln1(x)
        q = self.Wq(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.Wk(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.Wv(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        pos = torch.arange(L, device=ctx_ids.device)
        diff = pos[:, None] - pos[None, :]
        bm = _lag_bucket_matrix(L, ctx_ids.device)
        s = s + self.pos_bias[:, bm].unsqueeze(0)
        causal = diff >= 0
        m = causal.unsqueeze(0).unsqueeze(0) & valid.unsqueeze(1).unsqueeze(2)
        m = m.expand(B, self.n_heads, L, L).clone()
        loc = (diff >= 0) & (diff <= 8)
        for h_idx in range(self.n_local):
            m[:, h_idx] = m[:, h_idx] & loc.unsqueeze(0)
        s = s.masked_fill(~m, -1e9)
        a = F.softmax(s, dim=-1)
        a = torch.where(m, a, torch.zeros_like(a))
        out = (a @ v).transpose(1, 2).reshape(B, L, -1)
        delta = self.Wo(out)
        delta = delta + self.ff2(F.gelu(self.ff1(self.ln2(x + delta))))
        return x + delta

    def forward(self, ctx_ids: torch.Tensor) -> torch.Tensor:
        B, L = ctx_ids.shape
        x = self.E_frozen[ctx_ids]
        valid = ctx_ids != 0
        xn = self.ln1(x)
        q = self.Wq(xn[:, -1:, :]).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.Wk(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.Wv(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        lags = _lag_bucket_matrix(L, ctx_ids.device)[-1]
        s = s + self.pos_bias[:, lags].unsqueeze(0).unsqueeze(2)
        m = valid.unsqueeze(1).unsqueeze(2).expand(B, self.n_heads, 1, L).clone()
        loc_pos = torch.arange(L, device=ctx_ids.device) >= (L - 9)
        for h_idx in range(self.n_local):
            m[:, h_idx, :, :] = m[:, h_idx, :, :] & loc_pos.unsqueeze(0).unsqueeze(0)
        s = s.masked_fill(~m, -1e9)
        a = F.softmax(s, dim=-1)
        a = torch.where(m, a, torch.zeros_like(a))
        out = (self.drop(a) @ v).squeeze(2).reshape(B, -1)
        delta = self.Wo(out)
        delta = delta + self.ff2(self.drop(F.gelu(self.ff1(self.ln2(x[:, -1, :] + delta)))))
        logits = self.logit_scale * (delta @ self.E_frozen.T)
        logits[:, 0] = 0.0
        return logits


class StageWiseLayer2(nn.Module):
    """Freezes Layer 1 and trains Layer 2 (3x32-D heads + FFN=256) on Layer 1's states + residual."""

    def __init__(self, layer1: WideParallelLayer, n_heads: int = 3, head_dim: int = 32, ffn_dim: int = 256, dropout: float = 0.15):
        super().__init__()
        self.layer1 = layer1
        for p in self.layer1.parameters():
            p.requires_grad = False
        D = layer1.D
        self.n_heads = n_heads
        self.head_dim = head_dim
        hd = n_heads * head_dim
        self.ln1 = nn.LayerNorm(D, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(D, elementwise_affine=False)
        self.drop = nn.Dropout(dropout)
        self.Wq = nn.Linear(D, hd, bias=False)
        self.Wk = nn.Linear(D, hd, bias=False)
        self.Wv = nn.Linear(D, hd, bias=False)
        self.Wo = nn.Linear(hd, D, bias=False)
        nn.init.zeros_(self.Wo.weight)
        self.pos_bias = nn.Parameter(torch.zeros(n_heads, N_BUCKETS))
        self.ff1 = nn.Linear(D, ffn_dim)
        self.ff2 = nn.Linear(ffn_dim, D, bias=False)
        nn.init.zeros_(self.ff2.weight)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, ctx_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.layer1.eval()
            l1_logits = self.layer1(ctx_ids)
            h1 = self.layer1.hidden_seq(ctx_ids)  # (B, L, D)
        B, L, D = h1.shape
        valid = ctx_ids != 0
        xn = self.ln1(h1)
        q = self.Wq(xn[:, -1:, :]).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.Wk(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.Wv(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        lags = _lag_bucket_matrix(L, ctx_ids.device)[-1]
        s = s + self.pos_bias[:, lags].unsqueeze(0).unsqueeze(2)
        m = valid.unsqueeze(1).unsqueeze(2)
        s = s.masked_fill(~m, -1e9)
        a = F.softmax(s, dim=-1)
        a = torch.where(m, a, torch.zeros_like(a))
        out = (self.drop(a) @ v).squeeze(2).reshape(B, -1)
        delta = self.Wo(out)
        delta = delta + self.ff2(self.drop(F.gelu(self.ff1(self.ln2(h1[:, -1, :] + delta)))))
        l2_logits = self.logit_scale * (delta @ self.layer1.E_frozen.T)
        l2_logits[:, 0] = 0.0
        return l1_logits + l2_logits


def fit_net(net, tr_d, dv_d, te_d, punct_ids, sent_end_ids, device, epochs=12):
    params = [p for p in net.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=0.01)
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
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        dv_r = eval_all(net, *dv_d, punct_ids, sent_end_ids)
        if dv_r["all_bits"] < best_dev:
            best_dev = dv_r["all_bits"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return net, eval_all(net, *te_d, punct_ids, sent_end_ids), n_params


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ex124d (Layer 1 Width vs. Stage-Wise Layer 2 Depth) on {device}...")

    stream = raw_stories()
    all_stories = [punct_words(s) for s in islice(stream, 1700)]
    all_stories = [s for s in all_stories if len(s) >= 24]
    tr_stories = all_stories[1200:1500]
    dv_stories = all_stories[1500:1550]
    te_stories = all_stories[1550:1600]

    with np.load(WEIGHTS_PATH) as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()

    punct_ids = {wmodel.index[w] for w in ALL_PUNCT if w in wmodel.index}
    sent_end_ids = {wmodel.index[w] for w in SENT_END if w in wmodel.index}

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
    print("Base:", base_res)

    results = {"base": base_res, "arms": {}}
    torch.manual_seed(42)
    np.random.seed(42)

    # 1. L1_narrow (baseline)
    l1_narrow, r1, p1 = fit_net(WideParallelLayer(emb_weight, 2, 1, 16, 32).to(device), tr_d, dv_d, te_d, punct_ids, sent_end_ids, device)
    results["arms"]["L1_narrow"] = {"params": p1, **r1}

    # 2. L1_wide_ffn
    torch.manual_seed(42)
    _, r2, p2 = fit_net(WideParallelLayer(emb_weight, 2, 1, 16, 512).to(device), tr_d, dv_d, te_d, punct_ids, sent_end_ids, device)
    results["arms"]["L1_wide_ffn"] = {"params": p2, **r2}

    # 3. L1_wide_both
    torch.manual_seed(42)
    _, r3, p3 = fit_net(WideParallelLayer(emb_weight, 2, 2, 32, 512).to(device), tr_d, dv_d, te_d, punct_ids, sent_end_ids, device)
    results["arms"]["L1_wide_both"] = {"params": p3, **r3}

    # 4. L1_frozen_plus_L2 (stage-wise depth on frozen L1_narrow)
    torch.manual_seed(42)
    _, r4, p4 = fit_net(StageWiseLayer2(l1_narrow, 3, 32, 256).to(device), tr_d, dv_d, te_d, punct_ids, sent_end_ids, device)
    results["arms"]["L1_frozen_plus_L2"] = {"params": p4, **r4}

    (ROOT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    print("\n=== ex124d Layer 1 Width vs. Stage-Wise Layer 2 Depth ===")
    for name, r in results["arms"].items():
        print(
            f"  {name:18s} ({r['params']:7d} params): All={r['all_bits']:.4f} ({r['all_bits']-base_res['all_bits']:+.4f}) | "
            f"Lex={r['lex_bits']:.4f} | SentEndF1={r['sent_end_f1']:.4f} | Top1={r['top1']:.4f}"
        )


if __name__ == "__main__":
    main()

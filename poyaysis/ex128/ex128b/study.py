#!/usr/bin/env python3
"""ex128b: Primary & Secondary Momentum (2L W=16 Constructive Study, 8 Capacity-Matched Arms).

Tests whether independently evolving timescales (fast secondary vs slow primary momentum)
and Displacement EMA vs State EMA improve coherent forward projection on 10K LittleStories.

8 capacity-matched arms (all 256 recurrent coords = 2 x 128-D channels between Block 0 and Block 1):
  A_local       : Parameter-matched non-recurrent local adapter
  B_fast        : Displacement EMA (0.75, 0.75)
  C_slow        : Displacement EMA (0.98, 0.98)
  D_med         : Displacement EMA (0.90, 0.90)
  E_multi_disp  : Displacement EMA (0.75, 0.98)
  F_learned_disp: Displacement EMA with learnable (rho_1, rho_2) init (0.75, 0.95)
  G_multi_state : State EMA (0.75, 0.98)
  H_hybrid      : Slow State EMA (0.98) + Fast Displacement EMA (0.75)
"""

import importlib.util
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
EX128 = ROOT.parent
AGI2_DIR = EX128.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer

EX124C = EX128.parent / "ex124" / "ex124c"
EX125 = EX128.parent / "ex125"
EX126 = EX128.parent / "ex126"
sys.path.insert(0, str(EX125))
from coherence_model import RMSNorm, apply_rope, precompute_rope

# Load PAIRS from ex126 and PIVOT_PAIRS from ex128a
def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

ex126_mod = _load_mod("ex126_study", EX126 / "study.py")
PAIRS = ex126_mod.PAIRS
FILLER = ex126_mod.FILLER_SENTENCES

ex128a_mod = _load_mod("ex128a_study", EX128 / "ex128a" / "study.py")
PIVOT_PAIRS = ex128a_mod.PIVOT_PAIRS


class LocalCausalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window: int = 16, dropout: float = 0.05):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.drop = dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        pos = torch.arange(T, device=x.device)
        diff = pos[:, None] - pos[None, :]
        mask = (diff >= 0) & (diff < self.window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class LocalBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, window: int = 16, dropout: float = 0.05):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = LocalCausalAttention(d_model, n_heads, window=window, dropout=dropout)
        self.ln2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x), cos, sin))
        x = x + self.drop(self.fc2(F.gelu(self.fc1(self.ln2(x)))))
        return x


def ema_scan(u: torch.Tensor, rho: torch.Tensor, reset_pos: Optional[int] = None) -> torch.Tensor:
    """Causal EMA: m_t = rho * m_{t-1} + (1 - rho) * u_t.
    u: (B, T, D), rho: scalar tensor in (0, 1).
    If reset_pos is given, zero out m_{t-1} at t == reset_pos.
    """
    B, T, D = u.shape
    out = []
    m = torch.zeros(B, D, device=u.device, dtype=u.dtype)
    one_m_rho = 1.0 - rho
    for t in range(T):
        if reset_pos is not None and t == reset_pos:
            m = torch.zeros_like(m)
        m = rho * m + one_m_rho * u[:, t, :]
        out.append(m)
    return torch.stack(out, dim=1)


class DualTimescaleMomentumAdapter(nn.Module):
    """256-coordinate (2 x 128-D) dual-timescale adapter placed between Block 0 and Block 1."""

    def __init__(
        self,
        d_model: int,
        ch_dim: int = 128,
        arm: str = "E_multi_disp",
    ):
        super().__init__()
        self.arm = arm
        self.ch_dim = ch_dim
        self.ln = RMSNorm(d_model)
        self.w_u1 = nn.Linear(d_model, ch_dim, bias=False)
        self.w_u2 = nn.Linear(d_model, ch_dim, bias=False)
        self.ln_c1 = RMSNorm(ch_dim)
        self.ln_c2 = RMSNorm(ch_dim)
        self.gate = nn.Linear(d_model, ch_dim)
        self.out_proj = nn.Linear(2 * ch_dim, d_model, bias=False)

        # Configure channel types ('disp' or 'state') and decay rates
        if arm == "A_local":
            self.mode1, self.mode2 = "local", "local"
            self.rho1_val, self.rho2_val = 0.0, 0.0
        elif arm == "B_fast":
            self.mode1, self.mode2 = "disp", "disp"
            self.rho1_val, self.rho2_val = 0.75, 0.75
        elif arm == "C_slow":
            self.mode1, self.mode2 = "disp", "disp"
            self.rho1_val, self.rho2_val = 0.98, 0.98
        elif arm == "D_med":
            self.mode1, self.mode2 = "disp", "disp"
            self.rho1_val, self.rho2_val = 0.90, 0.90
        elif arm == "E_multi_disp":
            self.mode1, self.mode2 = "disp", "disp"
            self.rho1_val, self.rho2_val = 0.75, 0.98
        elif arm == "F_learned_disp":
            self.mode1, self.mode2 = "disp", "disp"
            self.rho1_val, self.rho2_val = 0.75, 0.95
        elif arm == "G_multi_state":
            self.mode1, self.mode2 = "state", "state"
            self.rho1_val, self.rho2_val = 0.75, 0.98
        elif arm == "H_hybrid":
            # Ch1 = Fast Displacement (0.75), Ch2 = Slow State (0.98)
            self.mode1, self.mode2 = "disp", "state"
            self.rho1_val, self.rho2_val = 0.75, 0.98
        else:
            raise ValueError(f"Unknown arm: {arm}")

        if arm == "F_learned_disp":
            # Parameterize via logit so rho stays in (0.1, 0.995)
            def inv_sig(p):
                return math.log(p / (1.0 - p))
            self.logit_rho1 = nn.Parameter(torch.tensor(inv_sig(self.rho1_val)))
            self.logit_rho2 = nn.Parameter(torch.tensor(inv_sig(self.rho2_val)))
        else:
            self.register_buffer("rho1_buf", torch.tensor(self.rho1_val))
            self.register_buffer("rho2_buf", torch.tensor(self.rho2_val))

    def get_rhos(self):
        if self.arm == "F_learned_disp":
            r1 = 0.1 + 0.895 * torch.sigmoid(self.logit_rho1)
            r2 = 0.1 + 0.895 * torch.sigmoid(self.logit_rho2)
            return r1, r2
        return self.rho1_buf, self.rho2_buf

    def forward(self, h: torch.Tensor, reset_ch1: Optional[int] = None, reset_ch2: Optional[int] = None) -> torch.Tensor:
        x = self.ln(h)  # (B, T, C)
        # x_{-1} = x_0 -> zero opening displacement
        dx = torch.zeros_like(x)
        dx[:, 1:, :] = x[:, 1:, :] - x[:, :-1, :]

        in1 = dx if self.mode1 == "disp" else x
        in2 = dx if self.mode2 == "disp" else x
        u1 = torch.tanh(self.w_u1(in1))
        u2 = torch.tanh(self.w_u2(in2))

        if self.arm == "A_local":
            c1, c2 = u1, u2
        else:
            r1, r2 = self.get_rhos()
            c1 = ema_scan(u1, r1, reset_pos=reset_ch1)
            c2 = ema_scan(u2, r2, reset_pos=reset_ch2)

        c1 = self.ln_c1(c1)
        c2 = self.ln_c2(c2)
        g = torch.sigmoid(self.gate(x))
        mixed = torch.cat([g * c1, (1.0 - g) * c2], dim=-1)
        return h + self.out_proj(mixed)


class MomentumLM(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 192, n_heads: int = 6, ffn_dim: int = 512, window: int = 16, arm: str = "E_multi_disp", max_len: int = 256):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.blk0 = LocalBlock(d_model, n_heads, ffn_dim, window=window)
        self.adapter = DualTimescaleMomentumAdapter(d_model, ch_dim=128, arm=arm)
        self.blk1 = LocalBlock(d_model, n_heads, ffn_dim, window=window)
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.emb.weight  # weight tying
        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def forward(self, x_ids: torch.Tensor, reset_ch1: Optional[int] = None, reset_ch2: Optional[int] = None) -> torch.Tensor:
        x = self.emb(x_ids)
        x = self.blk0(x, self.cos, self.sin)
        x = self.adapter(x, reset_ch1=reset_ch1, reset_ch2=reset_ch2)
        x = self.blk1(x, self.cos, self.sin)
        return self.head(self.ln_f(x))


def encode_ids(tok, text: str, V: int, max_len: int = 256) -> List[int]:
    return [i if i < V else 0 for i in tok.encode(text).ids[:max_len]]


def score_cont(model, tok, V, device, prefix: str, cont: str, reset_ch1=None, reset_ch2=None):
    p_ids = encode_ids(tok, prefix, V, max_len=200)
    c_ids = encode_ids(tok, cont, V, max_len=50)
    ids = (p_ids + c_ids)[:250]
    p_len = len(p_ids)
    x_ids = torch.tensor([ids], dtype=torch.long, device=device)
    logits = model(x_ids, reset_ch1=reset_ch1, reset_ch2=reset_ch2)
    logp = F.log_softmax(logits[0], dim=-1)
    lps = [logp[i - 1, ids[i]].item() for i in range(p_len, len(ids))]
    return sum(lps), -sum(lps) / max(len(lps), 1)


def evaluate_arm(model, tok, V, val_seqs, device):
    model.eval()
    # 1. Held-out BPC (bits per character approx via nats/tok -> bits/tok, and exact BPC using char count)
    total_loss = 0.0
    total_toks = 0
    total_chars = 0
    with torch.no_grad():
        for ids, n_chars in val_seqs:
            x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
            y = torch.tensor([ids[1:]], dtype=torch.long, device=device)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, V), y.view(-1), reduction="sum").item()
            total_loss += loss
            total_toks += len(ids) - 1
            total_chars += n_chars
    bpc = (total_loss / math.log(2.0)) / max(total_chars, 1)

    # 2. Counterfactual CF d0, d32, d64
    cf_res = {}
    with torch.no_grad():
        for d_name, n_fill in [("d0", 0), ("d32", 4), ("d64", 8)]:
            filler_str = (" " + " ".join(FILLER[:n_fill])) if n_fill > 0 else ""
            ds, boks = [], []
            for _, hA, hB, cA, cB, _ in PAIRS:
                sAA, _ = score_cont(model, tok, V, device, hA + filler_str, cA)
                sAB, _ = score_cont(model, tok, V, device, hA + filler_str, cB)
                sBA, _ = score_cont(model, tok, V, device, hB + filler_str, cA)
                sBB, _ = score_cont(model, tok, V, device, hB + filler_str, cB)
                ds.append((sAA - sAB) + (sBB - sBA))
                boks.append(1.0 if (sAA > sAB and sBB > sBA) else 0.0)
            cf_res[d_name] = {"mean_D": float(np.mean(ds)), "both_acc": float(np.mean(boks))}

    # 3. Counterfactual D_pivot + Double Dissociation (reset ch1 vs ch2 vs both at pivot_marker start)
    piv_res = {}
    with torch.no_grad():
        for rmode in ["none", "reset_ch1", "reset_ch2", "reset_both"]:
            ds, boks, nnlls = [], [], []
            for _, prefA, prefB, marker, cA, cB, cN in PIVOT_PAIRS:
                pA_len = len(encode_ids(tok, prefA, V))
                pB_len = len(encode_ids(tok, prefB, V))
                r1A = pA_len if rmode in ("reset_ch1", "reset_both") else None
                r2A = pA_len if rmode in ("reset_ch2", "reset_both") else None
                r1B = pB_len if rmode in ("reset_ch1", "reset_both") else None
                r2B = pB_len if rmode in ("reset_ch2", "reset_both") else None

                sAA, _ = score_cont(model, tok, V, device, prefA + marker, cA, r1A, r2A)
                sAB, _ = score_cont(model, tok, V, device, prefA + marker, cB, r1A, r2A)
                sBA, _ = score_cont(model, tok, V, device, prefB + marker, cA, r1B, r2B)
                sBB, _ = score_cont(model, tok, V, device, prefB + marker, cB, r1B, r2B)
                _, nNA = score_cont(model, tok, V, device, prefA + marker, cN, r1A, r2A)
                _, nNB = score_cont(model, tok, V, device, prefB + marker, cN, r1B, r2B)
                ds.append((sAA - sAB) + (sBB - sBA))
                boks.append(1.0 if (sAA > sAB and sBB > sBA) else 0.0)
                nnlls.append(0.5 * (nNA + nNB))
            piv_res[rmode] = {
                "D_pivot": float(np.mean(ds)),
                "both_acc": float(np.mean(boks)),
                "neut_nll": float(np.mean(nnlls)),
            }

    r1, r2 = model.adapter.get_rhos()
    return {
        "bpc": round(bpc, 4),
        "cf": cf_res,
        "pivot": piv_res,
        "rho1": round(float(r1.item()), 4),
        "rho2": round(float(r2.item()), 4),
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(EX124C / "tokenizer.json"))
    V = 2048

    data = json.loads((AGI2_DIR / "samples" / "data00.json").read_text(encoding="utf-8"))
    stories = [d["story"].strip() for d in data if len(d["story"].strip()) > 100]
    train_stories = stories[:10000]
    val_stories = stories[10000:10200]
    print(f"ex128b: {len(train_stories)} train stories, {len(val_stories)} val stories, device={device}")

    # Pre-tokenize train & val (truncated to 128 tokens per story for fast 4090 training)
    SEQ_LEN = 128
    train_seqs = [encode_ids(tok, s, V, max_len=SEQ_LEN) for s in train_stories]
    train_seqs = [s for s in train_seqs if len(s) >= 32]
    val_seqs = []
    for s in val_stories:
        ids = encode_ids(tok, s, V, max_len=SEQ_LEN)
        if len(ids) >= 32:
            val_seqs.append((ids, len(tok.decode(ids[1:]))))

    arms = [
        "A_local",
        "B_fast",
        "C_slow",
        "D_med",
        "E_multi_disp",
        "F_learned_disp",
        "G_multi_state",
        "H_hybrid",
    ]
    EPOCHS = 4
    BATCH_SIZE = 64
    LR = 3e-3
    all_results = {}

    for arm in arms:
        ta = time.time()
        torch.manual_seed(42)
        np.random.seed(42)
        random.seed(42)

        model = MomentumLM(vocab_size=V, d_model=192, n_heads=6, ffn_dim=512, window=16, arm=arm, max_len=256).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        total_steps = EPOCHS * (len(train_seqs) // BATCH_SIZE)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)

        model.train()
        for ep in range(EPOCHS):
            random.shuffle(train_seqs)
            for i in range(0, len(train_seqs) - BATCH_SIZE + 1, BATCH_SIZE):
                batch = train_seqs[i : i + BATCH_SIZE]
                max_l = max(len(s) for s in batch)
                x_pad = torch.zeros((BATCH_SIZE, max_l - 1), dtype=torch.long, device=device)
                y_pad = torch.full((BATCH_SIZE, max_l - 1), -100, dtype=torch.long, device=device)
                for b_idx, seq in enumerate(batch):
                    L = len(seq) - 1
                    x_pad[b_idx, :L] = torch.tensor(seq[:-1], dtype=torch.long)
                    y_pad[b_idx, :L] = torch.tensor(seq[1:], dtype=torch.long)
                logits = model(x_pad)
                loss = F.cross_entropy(logits.view(-1, V), y_pad.view(-1), ignore_index=-100)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()

        res = evaluate_arm(model, tok, V, val_seqs, device)
        res["params"] = n_params
        res["train_s"] = round(time.time() - ta, 1)
        all_results[arm] = res
        p0 = res["pivot"]["none"]
        p1 = res["pivot"]["reset_ch1"]
        p2 = res["pivot"]["reset_ch2"]
        print(
            f"[{arm:<14}] ({n_params/1e6:.2f}M, {res['train_s']:4.1f}s) "
            f"BPC={res['bpc']:.4f} | CF d0={res['cf']['d0']['mean_D']:+.3f} d32={res['cf']['d32']['mean_D']:+.3f} d64={res['cf']['d64']['mean_D']:+.3f} | "
            f"D_piv={p0['D_pivot']:+.3f} (rCh1={p1['D_pivot']-p0['D_pivot']:+.3f}, rCh2={p2['D_pivot']-p0['D_pivot']:+.3f}) | "
            f"rhos=({res['rho1']:.3f},{res['rho2']:.3f})",
            flush=True,
        )

    out = {"arms": all_results, "elapsed_s": round(time.time() - t0, 1)}
    (ROOT / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {ROOT / 'results.json'} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()

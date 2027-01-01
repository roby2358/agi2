#!/usr/bin/env python3
"""ex128: Momentum Heads on Frozen ex125 (true_4L_big_95K_noL0.pt).

Measures disjoint-window momentum mu_t^(k) and speed-weighted inflection I_t^(k)
across k in {1, 2, 4, 8, 16} (with shuffled-time null), decomposes every head's
residual-space output into Preservation (P), Braking (B), and Redirection (R),
and runs energy-matched directional ablations on held-out stories and ex126
counterfactual pairs.
"""

import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
AGI2_DIR = ROOT.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

EX124C = ROOT.parent / "ex124" / "ex124c"
EX125 = ROOT.parent / "ex125"
EX126 = ROOT.parent / "ex126"
sys.path.insert(0, str(EX125))
from coherence_model import CoherenceTransformer, apply_rope, precompute_rope

# Load PAIRS from ex126/study.py safely via importlib
spec = importlib.util.spec_from_file_location("ex126_study", str(EX126 / "study.py"))
ex126_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ex126_mod)
PAIRS = ex126_mod.PAIRS
FILLER = ex126_mod.FILLER_SENTENCES


def load_ex125(device):
    tok = Tokenizer.from_file(str(EX124C / "tokenizer.json"))
    ckpt = torch.load(str(EX125 / "true_4L_big_95K_noL0.pt"), map_location=device, weights_only=False)
    cfg = ckpt["cfg"]
    sd = ckpt["state_dict"]
    emb_w = sd["emb.weight"].cpu().numpy()
    V = emb_w.shape[0]
    model = CoherenceTransformer(
        emb_weight=emb_w,
        d_model=cfg["d_model"],
        n_heads=cfg["n_heads"],
        ffn_dim=cfg["ffn_dim"],
        n_layers=cfg["n_layers"],
        mode=cfg.get("mode", "sequential"),
        max_len=cfg.get("max_len", 256),
    ).to(device)
    model.load_state_dict(sd)
    model.eval()
    return model, tok, cfg, V


def encode_ids(tok, text: str, V: int, max_len: int = 192) -> List[int]:
    ids = tok.encode(text).ids[:max_len]
    return [i if i < V else 0 for i in ids]


def disjoint_windows(h: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute disjoint-window v_past = B - A and v_recent = D - C for positions t >= 4*k - 1.
    Returns (v_past, v_recent, valid_mask) each of length T.
    """
    T, C = h.shape
    v_past = torch.zeros_like(h)
    v_recent = torch.zeros_like(h)
    valid = torch.zeros(T, dtype=torch.bool, device=h.device)
    if T < 4 * k:
        return v_past, v_recent, valid
    # Prefix sum for O(T) block means
    cs = torch.cat([torch.zeros(1, C, device=h.device, dtype=h.dtype), h.cumsum(dim=0)], dim=0)
    idx = torch.arange(4 * k - 1, T, device=h.device)
    D = (cs[idx + 1] - cs[idx + 1 - k]) / k
    C_blk = (cs[idx + 1 - k] - cs[idx + 1 - 2 * k]) / k
    B_blk = (cs[idx + 1 - 2 * k] - cs[idx + 1 - 3 * k]) / k
    A_blk = (cs[idx + 1 - 3 * k] - cs[idx + 1 - 4 * k]) / k
    v_past[idx] = B_blk - A_blk
    v_recent[idx] = D - C_blk
    valid[idx] = True
    return v_past, v_recent, valid


def forward_with_interventions(
    model,
    x_ids: torch.Tensor,
    cos_all: torch.Tensor,
    sin_all: torch.Tensor,
    interventions: Dict[Tuple[int, int], Tuple[str, torch.Tensor]] = None,
    seed: int = 0,
):
    """Run ex125 forward pass.
    If interventions is provided, it maps (layer, head) -> (mode, v_hat_past)
    where mode in {'remove_P', 'remove_B', 'remove_both', 'rand_P', 'rand_both', 'shuf_P'}.
    v_hat_past has shape (T, C) computed from unmodified pre-attention stream.
    """
    x = model.in_proj(model.emb(x_ids))
    nL = model.n_layers
    nH = model.n_heads
    head_dim = model.d_model // nH
    gen = torch.Generator(device=x.device)
    gen.manual_seed(seed)

    for l in range(nL):
        blk = model.blocks[l]
        u = blk.ln1(x)
        B, T_, C = u.shape
        qkv = blk.attn.qkv(u).view(B, T_, 3, nH, head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos_all, sin_all)
        k = apply_rope(k.transpose(1, 2), cos_all, sin_all)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)  # (B, H, T, D)
        W_o = blk.attn.proj.weight  # (C, C)

        attn_out = torch.zeros_like(x)
        for h_idx in range(nH):
            W_oh = W_o[:, h_idx * head_dim : (h_idx + 1) * head_dim]
            o_h = F.linear(y[:, h_idx], W_oh)  # (B, T, C)
            if interventions and (l, h_idx) in interventions:
                mode, v_hat = interventions[(l, h_idx)]
                # v_hat: (T, C), broadcast over B=1
                vh = v_hat.unsqueeze(0)
                a = (o_h * vh).sum(dim=-1, keepdim=True)  # (B, T, 1)
                if mode == "remove_P":
                    mag = F.relu(a)
                    o_h = o_h - mag * vh
                elif mode == "remove_B":
                    mag = F.relu(-a)
                    o_h = o_h + mag * vh
                elif mode == "remove_both":
                    o_h = o_h - a * vh
                elif mode == "rand_P":
                    mag = F.relu(a)
                    r = torch.randn(o_h.shape, generator=gen, device=o_h.device, dtype=o_h.dtype)
                    r = r - (r * vh).sum(dim=-1, keepdim=True) * vh
                    r = F.normalize(r, dim=-1, eps=1e-6)
                    o_h = o_h - mag * r
                elif mode == "rand_both":
                    mag = a.abs()
                    r = torch.randn(o_h.shape, generator=gen, device=o_h.device, dtype=o_h.dtype)
                    r = r - (r * vh).sum(dim=-1, keepdim=True) * vh
                    r = F.normalize(r, dim=-1, eps=1e-6)
                    o_h = o_h - mag * r
                elif mode == "shuf_P":
                    perm = torch.randperm(T_, generator=gen, device=o_h.device)
                    vh_s = vh[:, perm, :]
                    a_s = (o_h * vh_s).sum(dim=-1, keepdim=True)
                    o_h = o_h - F.relu(a_s) * vh_s
            attn_out = attn_out + o_h

        u2 = x + attn_out
        m = blk.fc2(F.gelu(blk.fc1(blk.ln2(u2))))
        x = u2 + m

    logits = model.head(model.ln_f(x))
    return logits


def get_pre_attn_streams(model, x_ids, cos_all, sin_all):
    """Return list of pre-attention residual streams h^(l) for l=0..nL-1."""
    x = model.in_proj(model.emb(x_ids))
    streams = []
    for l in range(model.n_layers):
        streams.append(x[0].detach())
        x = model.blocks[l](x, cos_all, sin_all)
    return streams


def score_continuation(model, tok, V, cos_all, sin_all, prefix: str, cont: str, device, interventions_spec=None, k_scale=4, seed=0):
    p_ids = encode_ids(tok, prefix, V, max_len=200)
    c_ids = encode_ids(tok, cont, V, max_len=50)
    ids = (p_ids + c_ids)[:250]
    p_len = len(p_ids)
    x_ids = torch.tensor([ids], dtype=torch.long, device=device)
    interventions = None
    if interventions_spec:
        streams = get_pre_attn_streams(model, x_ids, cos_all, sin_all)
        interventions = {}
        for (l, h_idx), mode in interventions_spec.items():
            vp, _, valid = disjoint_windows(streams[l], k_scale)
            vh = F.normalize(vp, dim=-1, eps=1e-6)
            vh[~valid] = 0.0
            interventions[(l, h_idx)] = (mode, vh)
    logits = forward_with_interventions(model, x_ids, cos_all, sin_all, interventions=interventions, seed=seed)
    logp = F.log_softmax(logits[0], dim=-1)
    total = 0.0
    for i in range(p_len, len(ids)):
        total += logp[i - 1, ids[i]].item()
    return total


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, cfg, V = load_ex125(device)
    nL, nH = cfg["n_layers"], cfg["n_heads"]
    head_dim = cfg["d_model"] // nH
    cos_all, sin_all = precompute_rope(head_dim, max_len=256)
    cos_all, sin_all = cos_all.to(device), sin_all.to(device)

    data = json.loads((AGI2_DIR / "samples" / "data00.json").read_text(encoding="utf-8"))
    stories_all = [d["story"] for d in data[-200:] if len(d["story"]) > 160]
    diag_stories = stories_all[:80]
    eval_stories = stories_all[80:160]
    print(f"ex128: {len(diag_stories)} diagnostic stories, {len(eval_stories)} held-out eval stories")

    # ------------------------------------------------------------------
    # PART 1: Disjoint-window momentum & inflection across k in {1,2,4,8,16}
    # ------------------------------------------------------------------
    scales = [1, 2, 4, 8, 16]
    scale_stats = {k: {"mu": [], "mu_shuf": [], "speed": [], "infl": []} for k in scales}
    # Per-head P, B, R at k=4 (medium scale) across diagnostic stories
    k_ref = 4
    head_P = np.zeros((nL, nH))
    head_B = np.zeros((nL, nH))
    head_R = np.zeros((nL, nH))
    head_norm = np.zeros((nL, nH))
    n_diag = 0

    rng = torch.Generator(device=device)
    rng.manual_seed(42)

    with torch.no_grad():
        for s in diag_stories:
            ids = encode_ids(tok, s, V, max_len=192)
            if len(ids) < 68:
                continue
            x_ids = torch.tensor([ids], dtype=torch.long, device=device)
            x = model.in_proj(model.emb(x_ids))
            for l in range(nL):
                h = x[0]
                if l == 2:  # measure multiscale geometry at L2 (situation layer)
                    perm = torch.randperm(h.size(0), generator=rng, device=device)
                    h_shuf = h[perm]
                    for k in scales:
                        vp, vr, valid = disjoint_windows(h, k)
                        if valid.sum() > 0:
                            mu = F.cosine_similarity(vp[valid], vr[valid], dim=-1)
                            spd = vr[valid].norm(dim=-1)
                            infl = spd * (1.0 - mu)
                            scale_stats[k]["mu"].append(mu.mean().item())
                            scale_stats[k]["speed"].append(spd.mean().item())
                            scale_stats[k]["infl"].append(infl.mean().item())
                        vp_s, vr_s, valid_s = disjoint_windows(h_shuf, k)
                        if valid_s.sum() > 0:
                            mu_s = F.cosine_similarity(vp_s[valid_s], vr_s[valid_s], dim=-1)
                            scale_stats[k]["mu_shuf"].append(mu_s.mean().item())

                # Per-head P, B, R at k_ref=4
                vp, vr, valid = disjoint_windows(h, k_ref)
                vh = F.normalize(vp, dim=-1, eps=1e-6)
                u_orth = vr - (vr * vh).sum(dim=-1, keepdim=True) * vh
                uh = F.normalize(u_orth, dim=-1, eps=1e-6)

                blk = model.blocks[l]
                u = blk.ln1(x)
                B, T_, C = u.shape
                qkv = blk.attn.qkv(u).view(B, T_, 3, nH, head_dim)
                q, k_t, v_t = qkv.unbind(dim=2)
                q = apply_rope(q.transpose(1, 2), cos_all, sin_all)
                k_t = apply_rope(k_t.transpose(1, 2), cos_all, sin_all)
                v_t = v_t.transpose(1, 2)
                y = F.scaled_dot_product_attention(q, k_t, v_t, dropout_p=0.0, is_causal=True)[0]
                W_o = blk.attn.proj.weight
                for h_idx in range(nH):
                    W_oh = W_o[:, h_idx * head_dim : (h_idx + 1) * head_dim]
                    o_h = F.linear(y[h_idx], W_oh)  # (T, C)
                    a = (o_h[valid] * vh[valid]).sum(dim=-1)
                    P = F.relu(a).mean().item()
                    Br = F.relu(-a).mean().item()
                    R = (o_h[valid] * uh[valid]).sum(dim=-1).mean().item()
                    head_P[l, h_idx] += P
                    head_B[l, h_idx] += Br
                    head_R[l, h_idx] += R
                    head_norm[l, h_idx] += o_h[valid].norm(dim=-1).mean().item()

                x = blk(x, cos_all, sin_all)
            n_diag += 1

    print("\n=== PART 1: DISJOINT-WINDOW MOMENTUM AT L2 (REAL vs SHUFFLED NULL) ===")
    print(f"{'k':>4} {'mu_real':>9} {'mu_shuf':>9} {'kappa_real':>11} {'speed':>8} {'I_infl':>8}")
    scale_summary = {}
    for k in scales:
        mr = float(np.mean(scale_stats[k]["mu"]))
        ms = float(np.mean(scale_stats[k]["mu_shuf"]))
        sp = float(np.mean(scale_stats[k]["speed"]))
        inf = float(np.mean(scale_stats[k]["infl"]))
        scale_summary[str(k)] = {"mu_real": mr, "mu_shuf": ms, "kappa_real": 1.0 - mr, "speed": sp, "infl": inf}
        print(f"{k:4d} {mr:+9.4f} {ms:+9.4f} {1.0 - mr:11.4f} {sp:8.3f} {inf:8.3f}")

    print("\n=== PART 2: PER-HEAD P (PRESERVATION), B (BRAKING), R (REDIRECTION) AT k=4 ===")
    print(f"{'Head':<6} {'P_pres':>8} {'B_brake':>8} {'P-B':>8} {'R_redir':>8} {'Norm':>8}")
    head_table = []
    for l in range(nL):
        for h_idx in range(nH):
            p = head_P[l, h_idx] / n_diag
            b = head_B[l, h_idx] / n_diag
            r = head_R[l, h_idx] / n_diag
            nm = head_norm[l, h_idx] / n_diag
            head_table.append({"head": f"L{l}H{h_idx}", "l": l, "h": h_idx, "P": p, "B": b, "P_minus_B": p - b, "R": r, "norm": nm})
            print(f"L{l}H{h_idx:<4} {p:8.3f} {b:8.3f} {p - b:+8.3f} {r:+8.3f} {nm:8.3f}")

    # Select top-4 momentum-preserving heads (by P - B) and top-4 braking/low-momentum heads
    sorted_by_pb = sorted(head_table, key=lambda d: d["P_minus_B"], reverse=True)
    top_mom_heads = [(d["l"], d["h"]) for d in sorted_by_pb[:4]]
    low_mom_heads = [(d["l"], d["h"]) for d in sorted_by_pb[-4:]]
    print(f"\nTop-4 momentum-preserving heads (diagnostic set): {[f'L{l}H{h}' for l, h in top_mom_heads]}")
    print(f"Bottom-4 (braking/low-mom) heads (diagnostic set): {[f'L{l}H{h}' for l, h in low_mom_heads]}")

    # ------------------------------------------------------------------
    # PART 3: Energy-matched directional ablations on HELD-OUT stories & CF pairs
    # ------------------------------------------------------------------
    modes = ["none", "remove_P", "rand_P", "shuf_P", "remove_B", "remove_both", "rand_both"]
    eval_results = {}

    with torch.no_grad():
        for group_name, heads in [("top_mom", top_mom_heads), ("low_mom", low_mom_heads)]:
            eval_results[group_name] = {}
            for mode in modes:
                spec_map = None if mode == "none" else {lh: mode for lh in heads}
                nlls = []
                rep_probs = []
                for idx_s, s in enumerate(eval_stories[:50]):
                    ids = encode_ids(tok, s, V, max_len=160)
                    if len(ids) < 40:
                        continue
                    x_ids = torch.tensor([ids], dtype=torch.long, device=device)
                    interventions = None
                    if spec_map:
                        streams = get_pre_attn_streams(model, x_ids, cos_all, sin_all)
                        interventions = {}
                        for (l, h_idx), m_str in spec_map.items():
                            vp, _, valid = disjoint_windows(streams[l], k_ref)
                            vh = F.normalize(vp, dim=-1, eps=1e-6)
                            vh[~valid] = 0.0
                            interventions[(l, h_idx)] = (m_str, vh)
                    logits = forward_with_interventions(model, x_ids, cos_all, sin_all, interventions=interventions, seed=100 + idx_s)
                    # Evaluate NLL on positions >= 4*k_ref (where window is valid)
                    start = 4 * k_ref
                    loss = F.cross_entropy(logits[0, start - 1 : -1], x_ids[0, start:], reduction="mean").item()
                    nlls.append(loss)
                    # Repetition metric: prob mass assigned to tokens in last 8 positions
                    probs = F.softmax(logits[0, start - 1 : -1], dim=-1)
                    rp = 0.0
                    for pos_i in range(start, len(ids)):
                        recent = set(ids[max(0, pos_i - 8) : pos_i])
                        rp += probs[pos_i - start, list(recent)].sum().item()
                    rep_probs.append(rp / (len(ids) - start))

                # Counterfactual d=0 and d=32
                cf_d0, cf_d32 = [], []
                filler_str = " " + " ".join(FILLER[:4])
                for p_i, (fam, hA, hB, cA, cB, _) in enumerate(PAIRS):
                    for d_list, prefA, prefB in [(cf_d0, hA, hB), (cf_d32, hA + filler_str, hB + filler_str)]:
                        sAA = score_continuation(model, tok, V, cos_all, sin_all, prefA, cA, device, spec_map, k_ref, seed=200 + p_i)
                        sAB = score_continuation(model, tok, V, cos_all, sin_all, prefA, cB, device, spec_map, k_ref, seed=200 + p_i)
                        sBA = score_continuation(model, tok, V, cos_all, sin_all, prefB, cA, device, spec_map, k_ref, seed=200 + p_i)
                        sBB = score_continuation(model, tok, V, cos_all, sin_all, prefB, cB, device, spec_map, k_ref, seed=200 + p_i)
                        d_list.append((sAA - sAB) + (sBB - sBA))

                res = {
                    "nll": float(np.mean(nlls)),
                    "rep_prob": float(np.mean(rep_probs)),
                    "cf_d0": float(np.mean(cf_d0)),
                    "cf_d32": float(np.mean(cf_d32)),
                }
                eval_results[group_name][mode] = res

    print("\n=== PART 3: ENERGY-MATCHED DIRECTIONAL ABLATIONS (HELD-OUT EVAL) ===")
    for group_name in ["top_mom", "low_mom"]:
        base = eval_results[group_name]["none"]
        print(f"\nGroup: {group_name}")
        print(f"{'Mode':<14} {'NLL':>8} {'dNLL':>8} {'RepProb':>8} {'CF_d0':>8} {'CF_d32':>8}")
        for mode in modes:
            r = eval_results[group_name][mode]
            print(f"{mode:<14} {r['nll']:8.4f} {r['nll'] - base['nll']:+8.4f} {r['rep_prob']:8.4f} {r['cf_d0']:+8.3f} {r['cf_d32']:+8.3f}")

    out = {
        "scale_summary": scale_summary,
        "head_table": head_table,
        "top_mom_heads": [f"L{l}H{h}" for l, h in top_mom_heads],
        "low_mom_heads": [f"L{l}H{h}" for l, h in low_mom_heads],
        "eval_results": eval_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (ROOT / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {ROOT / 'results.json'} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()

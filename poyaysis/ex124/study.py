"""ex124: Residual Discovery on Frozen Whitman SOTA (3 Trainable Attention Heads + 1 FFN).

Freezes Whitman SOTA (All = 7.6110 bits, New = 10.0833 bits on 38 held-out poems /
7,627 known targets) as the base log-probability residual, bolts on:
  - 3 trainable 16-D causal attention heads with independent log-bucketed rel-pos bias
  - 1 trainable 256->32->256 GELU FFN bottleneck
  - Frozen Whitman embedding readout (h @ E^T), zero-initialized residual projections
and trains ONLY those parameters on the 307 construction poems (269 train / 38 dev).

Ablations (3 seeds): base, ffn_only, heads_only, combined, pos_blind.
Dissection: per-head/FFN zero-ablation Delta-bits, lag-attention profile,
top query->key->target contributions, and top FFN feature units.
"""

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
AGI2_DIR = ROOT.parent.parent
WHITMAN_DIR = AGI2_DIR.parent / "whitman"
CORPUS_PATH = AGI2_DIR / "samples" / "whitman.txt"

sys.path.insert(0, str(WHITMAN_DIR))
import compiler as wcomp
from model import WINDOW, Model as WhitmanModel

CTX_LEN = 64
N_BUCKETS = 8  # lag buckets: 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, self(0)


def _lag_bucket_matrix(seq_len: int, device: torch.device) -> torch.Tensor:
    pos = torch.arange(seq_len, device=device)
    diff = (pos[:, None] - pos[None, :]).clamp(min=0)  # i - j >= 0 for causal
    b = torch.zeros_like(diff)
    b = torch.where(diff == 1, torch.tensor(1, device=device), b)
    b = torch.where(diff == 2, torch.tensor(2, device=device), b)
    b = torch.where((diff >= 3) & (diff <= 4), torch.tensor(3, device=device), b)
    b = torch.where((diff >= 5) & (diff <= 8), torch.tensor(4, device=device), b)
    b = torch.where((diff >= 9) & (diff <= 16), torch.tensor(5, device=device), b)
    b = torch.where((diff >= 17) & (diff <= 32), torch.tensor(6, device=device), b)
    b = torch.where(diff >= 33, torch.tensor(7, device=device), b)
    return b


class ResidualDiscoveryModule(nn.Module):
    def __init__(
        self,
        emb_weight: np.ndarray,
        n_heads: int = 3,
        head_dim: int = 16,
        ffn_dim: int = 32,
        use_heads: bool = True,
        use_ffn: bool = True,
        use_pos_bias: bool = True,
        dropout: float = 0.15,
    ):
        super().__init__()
        V, D = emb_weight.shape
        self.D = D
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.use_heads = use_heads
        self.use_ffn = use_ffn
        self.use_pos_bias = use_pos_bias

        # Frozen Whitman 256-D embeddings (unit-normalized per row, <unk>=0)
        e_norm = emb_weight.astype(np.float32).copy()
        norms = np.linalg.norm(e_norm, axis=1, keepdims=True).clip(1e-8)
        e_norm = e_norm / norms
        e_norm[0] = 0.0
        self.register_buffer("E_frozen", torch.from_numpy(e_norm))
        self.ln1 = nn.LayerNorm(D, elementwise_affine=False)
        self.ln2 = nn.LayerNorm(D, elementwise_affine=False)
        self.drop = nn.Dropout(dropout)

        if use_heads:
            hd = n_heads * head_dim
            self.Wq = nn.Linear(D, hd, bias=False)
            self.Wk = nn.Linear(D, hd, bias=False)
            self.Wv = nn.Linear(D, hd, bias=False)
            self.Wo = nn.Linear(hd, D, bias=False)
            nn.init.zeros_(self.Wo.weight)  # exact baseline equivalence at init
            if use_pos_bias:
                self.pos_bias = nn.Parameter(torch.zeros(n_heads, N_BUCKETS))
            else:
                self.register_buffer("pos_bias", torch.zeros(n_heads, N_BUCKETS))

        if use_ffn:
            self.ff1 = nn.Linear(D, ffn_dim)
            self.ff2 = nn.Linear(ffn_dim, D, bias=False)
            nn.init.zeros_(self.ff2.weight)  # exact baseline equivalence at init

        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def forward(
        self,
        ctx_ids: torch.Tensor,
        ablate_head: int = -1,
        ablate_ffn: bool = False,
        return_attn: bool = False,
    ):
        # ctx_ids: (B, L) where last token is prefix[-1]
        B, L = ctx_ids.shape
        x = self.E_frozen[ctx_ids]  # (B, L, D)
        h_last = x[:, -1, :]        # (B, D)
        delta = torch.zeros_like(h_last)
        attn_weights = None

        if self.use_heads:
            xn = self.ln1(x)
            # Only need query at last position!
            q = self.Wq(xn[:, -1:, :]).view(B, 1, self.n_heads, self.head_dim).transpose(1, 2)  # (B, H, 1, d)
            k = self.Wk(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)             # (B, H, L, d)
            v = self.Wv(xn).view(B, L, self.n_heads, self.head_dim).transpose(1, 2)             # (B, H, L, d)
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)                       # (B, H, 1, L)

            # Relative position bias for query at L-1 attending to j in 0..L-1
            lags = _lag_bucket_matrix(L, ctx_ids.device)[-1]  # (L,)
            scores = scores + self.pos_bias[:, lags].unsqueeze(0).unsqueeze(2)
            # Mask <unk> / pad (id == 0)
            valid = (ctx_ids != 0).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, L)
            scores = scores.masked_fill(~valid, -1e9)
            attn = F.softmax(scores, dim=-1)
            attn = torch.where(valid, attn, torch.zeros_like(attn))
            attn_weights = attn.squeeze(2)  # (B, H, L)

            out_h = (self.drop(attn) @ v).squeeze(2)  # (B, H, d)
            if 0 <= ablate_head < self.n_heads:
                out_h[:, ablate_head, :] = 0.0
            delta = delta + self.Wo(out_h.reshape(B, -1))

        if self.use_ffn and not ablate_ffn:
            h_mid = self.ln2(h_last + delta)
            ff_act = F.gelu(self.ff1(h_mid))
            delta = delta + self.ff2(self.drop(ff_act))

        # Project residual through frozen Whitman embedding table
        delta_logits = self.logit_scale * (delta @ self.E_frozen.T)  # (B, V)
        delta_logits[:, 0] = 0.0  # never touch <unk>
        if return_attn:
            return delta_logits, attn_weights
        return delta_logits


def precompute_split(wmodel: WhitmanModel, poems: List[List[str]]):
    """Precompute (ctx_ids[CTX_LEN], target_id, base_logp[V], is_repeated) for every known target."""
    rows = wcomp.encode(poems, list(wmodel.terms))
    ctx_list, tgt_list, logp_list, rep_list = [], [], [], []
    V = len(wmodel.terms)
    for row in rows:
        for i in range(1, len(row)):
            tgt = int(row[i])
            if tgt == 0:
                continue
            prefix = row[:i]
            probs = wmodel.predict(prefix)
            logp = np.log(np.clip(probs, 1e-12, 1.0)).astype(np.float32)
            logp[0] = -1e9
            # Left-pad context to CTX_LEN with 0
            c = np.zeros(CTX_LEN, dtype=np.int64)
            tail = prefix[-CTX_LEN:]
            c[-len(tail) :] = tail
            win_seen = set(int(x) for x in prefix[-WINDOW:] if x != 0)
            ctx_list.append(c)
            tgt_list.append(tgt)
            logp_list.append(logp)
            rep_list.append(tgt in win_seen)
    return (
        np.array(ctx_list, dtype=np.int64),
        np.array(tgt_list, dtype=np.int64),
        np.array(logp_list, dtype=np.float32),
        np.array(rep_list, dtype=bool),
    )


def eval_bits(
    net: ResidualDiscoveryModule,
    ctx: torch.Tensor,
    tgt: torch.Tensor,
    base_lp: torch.Tensor,
    rep: np.ndarray,
    ablate_head: int = -1,
    ablate_ffn: bool = False,
    batch_size: int = 512,
) -> Dict[str, float]:
    net.eval()
    losses = []
    top1_hits, top32_hits = [], []
    with torch.no_grad():
        for i in range(0, len(ctx), batch_size):
            c = ctx[i : i + batch_size]
            t = tgt[i : i + batch_size]
            blp = base_lp[i : i + batch_size]
            logits = blp + net(c, ablate_head=ablate_head, ablate_ffn=ablate_ffn)
            logits[:, 0] = -1e9
            log_probs = F.log_softmax(logits, dim=-1)
            nll = -log_probs[torch.arange(len(t), device=t.device), t] / math.log(2.0)
            losses.append(nll.cpu().numpy())
            top32 = torch.topk(logits, 32, dim=-1).indices
            top1_hits.append((top32[:, 0] == t).cpu().numpy())
            top32_hits.append((top32 == t[:, None]).any(dim=-1).cpu().numpy())
    arr = np.concatenate(losses)
    t1 = np.concatenate(top1_hits)
    t32 = np.concatenate(top32_hits)
    return {
        "all_bits": round(float(arr.mean()), 4),
        "rep_bits": round(float(arr[rep].mean()), 4),
        "new_bits": round(float(arr[~rep].mean()), 4),
        "top1": round(float(t1.mean()), 4),
        "top32": round(float(t32.mean()), 4),
    }


def train_arm(
    emb_weight: np.ndarray,
    tr_data,
    dv_data,
    te_data,
    use_heads: bool,
    use_ffn: bool,
    use_pos_bias: bool,
    seed: int,
    device: torch.device,
    epochs: int = 12,
    batch_size: int = 256,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = ResidualDiscoveryModule(
        emb_weight,
        use_heads=use_heads,
        use_ffn=use_ffn,
        use_pos_bias=use_pos_bias,
    ).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=0.01)

    tr_ctx, tr_tgt, tr_blp, _ = tr_data
    dv_ctx, dv_tgt, dv_blp, dv_rep = dv_data
    te_ctx, te_tgt, te_blp, te_rep = te_data

    best_dev = float("inf")
    best_state = None
    n_tr = len(tr_ctx)

    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n_tr, device=device)
        for i in range(0, n_tr, batch_size):
            idx = perm[i : i + batch_size]
            logits = tr_blp[idx] + net(tr_ctx[idx])
            logits[:, 0] = -1e9
            loss = F.cross_entropy(logits, tr_tgt[idx])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

        dv_res = eval_bits(net, dv_ctx, dv_tgt, dv_blp, dv_rep)
        if dv_res["all_bits"] < best_dev:
            best_dev = dv_res["all_bits"]
            best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}

    net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    te_res = eval_bits(net, te_ctx, te_tgt, te_blp, te_rep)
    return net, best_dev, te_res


def dissect_model(
    net: ResidualDiscoveryModule,
    terms: np.ndarray,
    te_data,
    device: torch.device,
) -> Dict:
    te_ctx, te_tgt, te_blp, te_rep = te_data
    full = eval_bits(net, te_ctx, te_tgt, te_blp, te_rep)

    # 1. Per-head & FFN zero-ablation
    ablations = {}
    for h in range(net.n_heads):
        r = eval_bits(net, te_ctx, te_tgt, te_blp, te_rep, ablate_head=h)
        ablations[f"drop_head_{h}"] = {
            "d_all": round(r["all_bits"] - full["all_bits"], 4),
            "d_rep": round(r["rep_bits"] - full["rep_bits"], 4),
            "d_new": round(r["new_bits"] - full["new_bits"], 4),
        }
    r_ff = eval_bits(net, te_ctx, te_tgt, te_blp, te_rep, ablate_ffn=True)
    ablations["drop_ffn"] = {
        "d_all": round(r_ff["all_bits"] - full["all_bits"], 4),
        "d_rep": round(r_ff["rep_bits"] - full["rep_bits"], 4),
        "d_new": round(r_ff["new_bits"] - full["new_bits"], 4),
    }

    # 2. Learned lag-bias & empirical attention mass by lag bucket
    net.eval()
    lags = _lag_bucket_matrix(CTX_LEN, device)[-1]
    bucket_mass = np.zeros((net.n_heads, N_BUCKETS), dtype=np.float64)
    n_seen = 0
    with torch.no_grad():
        for i in range(0, len(te_ctx), 512):
            _, attn = net(te_ctx[i : i + 512], return_attn=True)  # (B, H, L)
            for b_idx in range(N_BUCKETS):
                mask = lags == b_idx
                if mask.any():
                    bucket_mass[:, b_idx] += attn[:, :, mask].sum(dim=(0, 2)).cpu().numpy()
            n_seen += len(te_ctx[i : i + 512])
    bucket_mass /= max(1, n_seen)
    lag_profiles = {
        f"head_{h}": {
            "learned_bias": [round(float(x), 3) for x in net.pos_bias[h].detach().cpu().numpy()],
            "attn_mass": [round(float(x), 3) for x in bucket_mass[h]],
        }
        for h in range(net.n_heads)
    }

    # 3. Top FFN feature units (promoted & suppressed vocab words via frozen E^T)
    ffn_units = []
    with torch.no_grad():
        # net.ff2.weight is (D, ffn_dim); E_frozen is (V, D)
        W_vocab = (net.E_frozen @ net.ff2.weight).cpu().numpy()  # (V, ffn_dim)
        W_vocab[0, :] = 0.0
        unit_norms = np.linalg.norm(net.ff2.weight.detach().cpu().numpy(), axis=0)
        for u_idx in np.argsort(unit_norms)[::-1][:6]:
            col = W_vocab[:, u_idx]
            top_pos = [str(terms[j]) for j in np.argsort(col)[::-1][:6]]
            top_neg = [str(terms[j]) for j in np.argsort(col)[:4]]
            ffn_units.append({
                "unit": int(u_idx),
                "norm": round(float(unit_norms[u_idx]), 3),
                "promotes": top_pos,
                "suppresses": top_neg,
            })

    return {"full": full, "ablations": ablations, "lag_profiles": lag_profiles, "top_ffn_units": ffn_units}


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ex124 on {device}...")

    with np.load(WHITMAN_DIR / "weights.npz") as bank:
        wmodel = WhitmanModel(bank)
        emb_weight = bank["embedding"].copy()
        terms = bank["terms"].copy()

    train_all, test_poems = wcomp.split(CORPUS_PATH)
    # Match compiler.py: train = train_all[len(test):] (307 construction poems)
    const_poems = train_all[len(test_poems) :]
    # Poem-level dev split inside the 307 construction poems (269 train / 38 dev)
    dev_poems = const_poems[:38]
    tr_poems = const_poems[38:]
    print(f"Poems: {len(tr_poems)} train, {len(dev_poems)} dev, {len(test_poems)} held-out test")

    print("Precomputing frozen Whitman SOTA base log-probs...")
    tr_np = precompute_split(wmodel, tr_poems)
    dv_np = precompute_split(wmodel, dev_poems)
    te_np = precompute_split(wmodel, test_poems)
    print(f"Targets: {len(tr_np[1])} train, {len(dv_np[1])} dev, {len(te_np[1])} test")

    def to_dev(tup):
        return (
            torch.from_numpy(tup[0]).to(device),
            torch.from_numpy(tup[1]).to(device),
            torch.from_numpy(tup[2]).to(device),
            tup[3],
        )

    tr_d, dv_d, te_d = to_dev(tr_np), to_dev(dv_np), to_dev(te_np)

    # Verify exact Whitman SOTA baseline at init
    base_net = ResidualDiscoveryModule(emb_weight, use_heads=False, use_ffn=False).to(device)
    base_res = eval_bits(base_net, *te_d)
    print("Frozen Whitman SOTA baseline (held-out):", base_res)

    configs = [
        ("ffn_only", False, True, False),
        ("heads_only", True, False, True),
        ("combined", True, True, True),
        ("pos_blind", True, True, False),
    ]
    seeds = (42, 43, 44)
    summary = {"base": base_res, "arms": {}}
    best_combined_net = None
    best_combined_bits = float("inf")

    for name, uh, uf, up in configs:
        seed_res = []
        for s in seeds:
            net, dev_b, te_r = train_arm(emb_weight, tr_d, dv_d, te_d, uh, uf, up, s, device)
            seed_res.append(te_r)
            if name == "combined" and te_r["all_bits"] < best_combined_bits:
                best_combined_bits = te_r["all_bits"]
                best_combined_net = net
        mean_r = {k: round(float(np.mean([r[k] for r in seed_res])), 4) for k in seed_res[0]}
        summary["arms"][name] = {"mean": mean_r, "seeds": seed_res}
        print(
            f"  {name:12s}: All={mean_r['all_bits']:.4f} ({mean_r['all_bits']-base_res['all_bits']:+.4f}) | "
            f"Rep={mean_r['rep_bits']:.4f} | New={mean_r['new_bits']:.4f} ({mean_r['new_bits']-base_res['new_bits']:+.4f}) | "
            f"Top1={mean_r['top1']:.4f} Top32={mean_r['top32']:.4f}"
        )

    print("\nDissecting best combined model...")
    summary["dissection"] = dissect_model(best_combined_net, terms, te_d, device)
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2) + "\n")

    print("\n=== Dissection (Zero-Ablation Delta-bits on Held-Out) ===")
    for k, v in summary["dissection"]["ablations"].items():
        print(f"  {k:12s}: d_all={v['d_all']:+.4f} | d_rep={v['d_rep']:+.4f} | d_new={v['d_new']:+.4f}")
    print("\nLag-bucket attention mass [self, 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64]:")
    for h, lp in summary["dissection"]["lag_profiles"].items():
        print(f"  {h}: {lp['attn_mass']}")
    print("\nTop FFN units (promotes -> suppresses):")
    for u in summary["dissection"]["top_ffn_units"]:
        print(f"  unit {u['unit']:2d} (norm={u['norm']:.2f}): +{u['promotes']} / -{u['suppresses']}")


if __name__ == "__main__":
    main()

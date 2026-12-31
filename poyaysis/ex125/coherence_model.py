"""ex125: Pre-norm RoPE Coherence Transformer (sequential vs parallel) + counterfactual suite."""

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def precompute_rope(head_dim: int, max_len: int = 256, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D)
    T = x.size(2)
    c = cos[:T][None, None, :, :].to(x.dtype)
    s = sin[:T][None, None, :, :].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)
    return out.flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.10):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        drop_p = self.dropout if self.training else 0.0
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ffn_dim: int, dropout: float = 0.10):
        super().__init__()
        self.ln1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.ln2 = RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn_dim)
        self.fc2 = nn.Linear(ffn_dim, d_model)
        self.drop = nn.Dropout(dropout)

    def delta(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        a = self.drop(self.attn(self.ln1(x), cos, sin))
        u = x + a
        m = self.drop(self.fc2(F.gelu(self.fc1(self.ln2(u)))))
        return a + m

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return x + self.delta(x, cos, sin)


class CoherenceTransformer(nn.Module):
    def __init__(
        self,
        emb_weight,
        d_model: int = 192,
        n_heads: int = 6,
        ffn_dim: int = 768,
        n_layers: int = 2,
        mode: str = "sequential",
        max_len: int = 256,
        dropout: float = 0.10,
        zero_init_out: bool = True,
    ):
        super().__init__()
        self.mode = mode
        self.max_len = max_len
        vocab_size, emb_dim = emb_weight.shape
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_heads = n_heads
        self.ffn_dim = ffn_dim
        self.n_layers = n_layers

        self.emb = nn.Embedding(vocab_size, emb_dim)
        self.emb.weight.data.copy_(torch.as_tensor(emb_weight, dtype=torch.float32))
        self.emb.weight.requires_grad_(False)

        self.in_proj = nn.Linear(emb_dim, d_model)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ffn_dim, dropout=dropout) for _ in range(n_layers)]
        )
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=True)
        if zero_init_out:
            nn.init.zeros_(self.head.weight)
            nn.init.zeros_(self.head.bias)

        cos, sin = precompute_rope(d_model // n_heads, max_len=max_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.drop(self.in_proj(self.emb(ids)))
        if self.mode == "parallel":
            delta = sum(blk.delta(h, self.rope_cos, self.rope_sin) for blk in self.blocks)
            h = h + delta
        else:
            for blk in self.blocks:
                h = blk(h, self.rope_cos, self.rope_sin)
        return self.head(self.ln_f(h))


# --- Counterfactual paired coherence suite ---

FILLER_SENTENCES = [
    "The sun was bright in the blue sky.",
    "Birds sang in the tall green trees.",
    "A gentle wind blew across the grass.",
    "Clouds drifted slowly over the hill.",
    "Flowers bloomed beside the little path.",
    "The afternoon was warm and quiet.",
    "Leaves rustled softly near the fence.",
    "A small butterfly landed on a stone.",
    "Water sparkled in the distant pond.",
    "The garden smelled fresh after the rain.",
    "Shadows grew long near the wooden bench.",
    "A squirrel climbed up an old oak tree.",
]

COUNTERFACTUAL_PAIRS = [
    # Family 1: lost/found (possession & outstanding search)
    (
        "lost_found",
        "Lily lost her red boat by the river. Ben found his blue kite in the park.",
        "Lily found her red boat by the river. Ben lost his blue kite in the park.",
        " Lily looked everywhere for her boat.",
        " Ben looked everywhere for his kite.",
    ),
    (
        "lost_found",
        "Sam lost his shiny key in the grass. Mia found her warm hat on the bench.",
        "Sam found his shiny key in the grass. Mia lost her warm hat on the bench.",
        " Sam searched the grass for his key.",
        " Mia searched the bench for her hat.",
    ),
    # Family 2: broke/fixed (integrity & repair)
    (
        "broke_fixed",
        "Tom broke his wooden wagon on the hill. Anna fixed her painted doll at home.",
        "Tom fixed his wooden wagon on the hill. Anna broke her painted doll at home.",
        " Tom needed glue to fix his wagon.",
        " Anna needed glue to fix her doll.",
    ),
    (
        "broke_fixed",
        "Leo broke his favorite cup in the kitchen. Sara fixed her little clock on the desk.",
        "Leo fixed his favorite cup in the kitchen. Sara broke her little clock on the desk.",
        " Leo was sad about his broken cup.",
        " Sara was sad about her broken clock.",
    ),
    # Family 3: promised/fulfilled (outstanding commitments)
    (
        "promised_fulfilled",
        "Max promised to bake a cake for Mom. Ella already gave a drawing to Dad.",
        "Max already gave a cake to Mom. Ella promised to make a drawing for Dad.",
        " Max hurried to the kitchen to bake the cake.",
        " Ella hurried to the table to make the drawing.",
    ),
]


def _make_filler(tok, target_tokens: int) -> str:
    if target_tokens <= 0:
        return ""
    out = []
    idx = 0
    while True:
        cand = " " + " ".join(out + [FILLER_SENTENCES[idx % len(FILLER_SENTENCES)]])
        if len(tok.encode(cand).ids) >= target_tokens:
            return cand
        out.append(FILLER_SENTENCES[idx % len(FILLER_SENTENCES)])
        idx += 1


def _seq_logprob(net, wmodel, tok, word_to_id: Dict[str, int], prefix_text: str, cont_text: str, use_base: bool, device) -> float:
    p_toks = tok.encode(prefix_text).tokens
    c_toks = tok.encode(cont_text).tokens
    all_toks = p_toks + c_toks
    ids = [word_to_id.get(t, 0) for t in all_toks]
    # Trim from left if longer than max_len
    max_len = net.max_len if net is not None else 256
    if len(ids) > max_len:
        trim = len(ids) - max_len
        ids = ids[trim:]
        start = max(1, len(p_toks) - trim)
    else:
        start = len(p_toks)

    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    with torch.no_grad():
        delta = net(x)[0] if net is not None else None

    total_lp = 0.0
    for pos in range(start, len(ids)):
        tgt = ids[pos]
        if tgt == 0:
            continue
        if use_base and wmodel is not None:
            bp = wmodel.predict(ids[:pos])
            blp = torch.from_numpy(bp).to(device=device, dtype=torch.float32).clamp_min(1e-12).log()
        else:
            blp = torch.zeros(len(word_to_id), device=device, dtype=torch.float32)
        logits = blp if delta is None else (blp + delta[pos - 1])
        logits[0] = -1e9
        lp = F.log_softmax(logits, dim=-1)
        total_lp += float(lp[tgt].item())
    return total_lp


def eval_counterfactual(
    net,
    wmodel,
    tok,
    word_to_id: Dict[str, int],
    use_base: bool,
    device,
    distances: Tuple[int, ...] = (0, 16, 32, 64, 128),
) -> Dict:
    if net is not None:
        net.eval()
    by_dist = {}
    all_D, all_pref, all_both = [], [], []
    for d in distances:
        filler = _make_filler(tok, d)
        ds, prefs, boths = [], [], []
        for _fam, hA, hB, cA, cB in COUNTERFACTUAL_PAIRS:
            pA_A = _seq_logprob(net, wmodel, tok, word_to_id, hA + filler, cA, use_base, device)
            pB_A = _seq_logprob(net, wmodel, tok, word_to_id, hA + filler, cB, use_base, device)
            pA_B = _seq_logprob(net, wmodel, tok, word_to_id, hB + filler, cA, use_base, device)
            pB_B = _seq_logprob(net, wmodel, tok, word_to_id, hB + filler, cB, use_base, device)
            D = (pA_A - pB_A) - (pA_B - pB_B)
            prefA = (pA_A > pB_A)
            prefB = (pB_B > pA_B)
            ds.append(D)
            prefs.append(0.5 * (float(prefA) + float(prefB)))
            boths.append(float(prefA and prefB))
        by_dist[str(d)] = {
            "mean_D": round(sum(ds) / len(ds), 4),
            "pref_acc": round(sum(prefs) / len(prefs), 4),
            "both_reverse": round(sum(boths) / len(boths), 4),
        }
        all_D.extend(ds)
        all_pref.extend(prefs)
        all_both.extend(boths)
    return {
        "mean_D": round(sum(all_D) / len(all_D), 4),
        "pref_acc": round(sum(all_pref) / len(all_pref), 4),
        "both_reverse": round(sum(all_both) / len(all_both), 4),
        "by_dist": by_dist,
    }

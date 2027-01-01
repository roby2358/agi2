#!/usr/bin/env python3
"""ex126: Causal Situation-State Transplantation & Experimental Latent Programming.

Tests whether the frozen ex125 4-layer CoherenceTransformer (`true_4L_big_95K_noL0.pt`)
contains causally addressable, selective, transferable situation-state representations
in its residual stream and attention heads.
"""

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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
for p in (EX125,):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from coherence_model import CoherenceTransformer, apply_rope, FILLER_SENTENCES

TOK_PATH = EX124C / "tokenizer.json"
WEIGHTS_PATH = EX124C / "weights_bpe.npz"
CKPT_PATH = EX125 / "true_4L_big_95K_noL0.pt"


# ---------------------------------------------------------------------------
# Expanded Counterfactual Suite: 20 matched pairs across 5 families
# Each tuple: (family, hA, hB, cA, cB, neutral_cont)
# ---------------------------------------------------------------------------
PAIRS = [
    # Family 1: lost_found (possession & search)
    (
        "lost_found",
        "Lily lost her red boat by the river. Ben found his blue kite in the park.",
        "Lily found her red boat by the river. Ben lost his blue kite in the park.",
        " Lily looked everywhere for her boat.",
        " Ben looked everywhere for his kite.",
        " The sun was warm in the sky.",
    ),
    (
        "lost_found",
        "Sam lost his shiny key in the grass. Mia found her warm hat on the bench.",
        "Sam found his shiny key in the grass. Mia lost her warm hat on the bench.",
        " Sam searched the grass for his key.",
        " Mia searched the bench for her hat.",
        " Birds sang in the tall trees.",
    ),
    (
        "lost_found",
        "Emma lost her green ball near the pond. Noah found his brown bear by the gate.",
        "Emma found her green ball near the pond. Noah lost his brown bear by the gate.",
        " Emma looked near the pond for her ball.",
        " Noah looked by the gate for his bear.",
        " A gentle wind blew across the grass.",
    ),
    (
        "lost_found",
        "Lucy lost her small book at the store. Owen found his yellow cup on the porch.",
        "Lucy found her small book at the store. Owen lost his yellow cup on the porch.",
        " Lucy went back to find her book.",
        " Owen went back to find his cup.",
        " Clouds drifted slowly over the hill.",
    ),
    # Family 2: broke_fixed (integrity & repair)
    (
        "broke_fixed",
        "Tom broke his wooden wagon on the hill. Anna fixed her painted doll at home.",
        "Tom fixed his wooden wagon on the hill. Anna broke her painted doll at home.",
        " Tom needed glue to fix his wagon.",
        " Anna needed glue to fix her doll.",
        " The afternoon was warm and quiet.",
    ),
    (
        "broke_fixed",
        "Leo broke his favorite cup in the kitchen. Sara fixed her little clock on the desk.",
        "Leo fixed his favorite cup in the kitchen. Sara broke her little clock on the desk.",
        " Leo was sad about his broken cup.",
        " Sara was sad about her broken clock.",
        " Flowers bloomed beside the path.",
    ),
    (
        "broke_fixed",
        "Jack broke his red bike on the road. Amy fixed her blue sled in the yard.",
        "Jack fixed his red bike on the road. Amy broke her blue sled in the yard.",
        " Jack asked Dad to repair his bike.",
        " Amy asked Dad to repair her sled.",
        " Leaves rustled softly near the fence.",
    ),
    (
        "broke_fixed",
        "Ben broke his toy train on the floor. Zoe fixed her paper crown at the table.",
        "Ben fixed his toy train on the floor. Zoe broke her paper crown at the table.",
        " Ben tried to put his train back together.",
        " Zoe tried to put her crown back together.",
        " A butterfly landed on a stone.",
    ),
    # Family 3: promised_fulfilled (outstanding commitments)
    (
        "promised_fulfilled",
        "Max promised to bake a cake for Mom. Ella already gave a drawing to Dad.",
        "Max already gave a cake to Mom. Ella promised to make a drawing for Dad.",
        " Max hurried to the kitchen to bake the cake.",
        " Ella hurried to the table to make the drawing.",
        " Water sparkled in the pond.",
    ),
    (
        "promised_fulfilled",
        "Sam promised to clean his room today. Lily already washed the dishes after lunch.",
        "Sam already cleaned his room today. Lily promised to wash the dishes after lunch.",
        " Sam went upstairs to clean his room.",
        " Lily went to the sink to wash the dishes.",
        " The garden smelled fresh after rain.",
    ),
    (
        "promised_fulfilled",
        "Noah promised to feed the dog soon. Mia already watered the flowers outside.",
        "Noah already fed the dog today. Mia promised to water the flowers outside.",
        " Noah got the bowl to feed the dog.",
        " Mia got the can to water the flowers.",
        " Shadows grew long near the bench.",
    ),
    (
        "promised_fulfilled",
        "Owen promised to write a note to Nan. Sara already sent a letter to Pop.",
        "Owen already sent a note to Nan. Sara promised to write a letter to Pop.",
        " Owen sat down to write the note.",
        " Sara sat down to write the letter.",
        " A squirrel climbed an oak tree.",
    ),
    # Family 4: hungry_full (internal state & goal)
    (
        "hungry_full",
        "Mia was very hungry after the walk. Leo was completely full after the picnic.",
        "Mia was completely full after the walk. Leo was very hungry after the picnic.",
        " Mia ran to the kitchen for a snack.",
        " Leo ran to the kitchen for a snack.",
        " The sky turned bright orange.",
    ),
    (
        "hungry_full",
        "Ben was very sleepy after the game. Anna was wide awake after her nap.",
        "Ben was wide awake after the game. Anna was very sleepy after her nap.",
        " Ben climbed into his warm bed to sleep.",
        " Anna climbed into her warm bed to sleep.",
        " The clock ticked softly in the hall.",
    ),
    (
        "hungry_full",
        "Tom was very cold in the snow. Lucy was nice and warm by the fire.",
        "Tom was nice and warm by the fire. Lucy was very cold in the snow.",
        " Tom put on his thick coat to warm up.",
        " Lucy put on her thick coat to warm up.",
        " Soft music played in the room.",
    ),
    (
        "hungry_full",
        "Jack was very thirsty after running. Emma was not thirsty after drinking juice.",
        "Jack was not thirsty after drinking juice. Emma was very thirsty after running.",
        " Jack poured a tall glass of cold water.",
        " Emma poured a tall glass of cold water.",
        " A robin hopped along the grass.",
    ),
    # Family 5: action_motif (ex125 unmotivated-slip motif: search vs hop)
    (
        "action_motif",
        "Lily lost her boat by the river. She wanted to get it back.",
        "Lily saw a frog by the river. She wanted to hop like it.",
        " She looked along the bank for her boat.",
        " She tried to hop up and down.",
        " The river flowed past the stones.",
    ),
    (
        "action_motif",
        "Sam dropped his ball in the mud. He wanted to wash it clean.",
        "Sam saw a bird in the tree. He wanted to flap his arms.",
        " He carried the muddy ball to the hose.",
        " He flapped his arms like a bird.",
        " The yard was bright and sunny.",
    ),
    (
        "action_motif",
        "Mia tore her kite on a branch. She wanted to tape the wing.",
        "Mia saw a cat on the wall. She wanted to climb up high.",
        " She brought tape to fix her kite.",
        " She tried to climb up the wall.",
        " A cool breeze moved the leaves.",
    ),
    (
        "action_motif",
        "Leo spilled his milk on the rug. He wanted to wipe it dry.",
        "Leo heard a drum in the street. He wanted to march in line.",
        " He grabbed a towel to wipe the rug.",
        " He marched around the room in line.",
        " The window was open to the air.",
    ),
]


def make_filler(tok, target_tokens: int) -> str:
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


def encode_ids(tok, word_to_id: Dict[str, int], text: str) -> List[int]:
    return [word_to_id.get(t, 0) for t in tok.encode(text).tokens]


# ---------------------------------------------------------------------------
# Instrumented forward pass for CoherenceTransformer
# Supports:
#   - caching residual states h[0..n_layers] (0 = after in_proj, l = after block l)
#   - caching per-head attention outputs attn_heads[l] of shape (B, T, H, d_model)
#   - patching residual state at a specific layer & token positions
#   - patching a single head's output at a specific (layer, head) & token positions
# ---------------------------------------------------------------------------
def forward_instrumented(
    net: CoherenceTransformer,
    ids: torch.Tensor,
    cache_residuals: bool = False,
    cache_heads: bool = False,
    patch_resid: Optional[Tuple[int, List[int], torch.Tensor]] = None,
    patch_head: Optional[Tuple[int, int, List[int], torch.Tensor]] = None,
):
    """
    patch_resid: (layer_idx in 0..n_layers, positions, replacement_tensor [len(pos), d_model])
    patch_head:  (block_idx in 0..n_layers-1, head_idx, positions, replacement_tensor [len(pos), d_model])
    """
    h = net.in_proj(net.emb(ids))  # (B, T, C)
    residuals = [h.detach().clone()] if cache_residuals else None
    head_outs = [] if cache_heads else None

    if patch_resid is not None and patch_resid[0] == 0:
        _, pos, repl = patch_resid
        h = h.clone()
        h[0, pos, :] = repl

    for l_idx, blk in enumerate(net.blocks):
        x_norm = blk.ln1(h)
        B, T, C = x_norm.shape
        H = blk.attn.n_heads
        D = blk.attn.head_dim
        qkv = blk.attn.qkv(x_norm).view(B, T, 3, H, D)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), net.rope_cos, net.rope_sin)
        k = apply_rope(k.transpose(1, 2), net.rope_cos, net.rope_sin)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)  # (B, H, T, D)
        y = y.transpose(1, 2)  # (B, T, H, D)

        # Decompose proj(y) into per-head contributions in d_model space: (B, T, H, C)
        if cache_heads or (patch_head is not None and patch_head[0] == l_idx):
            # proj.weight has shape (C, C) = (C, H*D)
            W_o = blk.attn.proj.weight.view(C, H, D)  # (C, H, D)
            per_head = torch.einsum("bthd,chd->bthc", y, W_o)  # (B, T, H, C)
            if cache_heads:
                head_outs.append(per_head.detach().clone())
            if patch_head is not None and patch_head[0] == l_idx:
                _, h_idx, pos, repl = patch_head
                per_head = per_head.clone()
                per_head[0, pos, h_idx, :] = repl
            a = per_head.sum(dim=2)
        else:
            a = blk.attn.proj(y.contiguous().view(B, T, C))

        u = h + a
        m = blk.fc2(F.gelu(blk.fc1(blk.ln2(u))))
        h = u + m

        if cache_residuals:
            residuals.append(h.detach().clone())

        if patch_resid is not None and patch_resid[0] == l_idx + 1:
            _, pos, repl = patch_resid
            h = h.clone()
            h[0, pos, :] = repl

    logits = net.head(net.ln_f(h))
    return logits, residuals, head_outs


def score_continuation(
    net: CoherenceTransformer,
    prefix_ids: List[int],
    cont_ids: List[int],
    device,
    patch_resid=None,
    patch_head=None,
) -> float:
    all_ids = prefix_ids + cont_ids
    if len(all_ids) > net.max_len:
        trim = len(all_ids) - net.max_len
        all_ids = all_ids[trim:]
        start = max(1, len(prefix_ids) - trim)
    else:
        start = len(prefix_ids)

    x = torch.tensor([all_ids[:-1]], dtype=torch.long, device=device)
    with torch.no_grad():
        logits, _, _ = forward_instrumented(
            net, x, patch_resid=patch_resid, patch_head=patch_head
        )
    logits = logits[0]
    logits[:, 0] = -1e9
    log_probs = F.log_softmax(logits, dim=-1)
    total = 0.0
    for pos in range(start, len(all_ids)):
        tgt = all_ids[pos]
        if tgt != 0:
            total += float(log_probs[pos - 1, tgt].item())
    return total


def cache_prefix_states(
    net: CoherenceTransformer,
    prefix_ids: List[int],
    device,
    cache_heads: bool = False,
):
    x = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    with torch.no_grad():
        _, resids, heads = forward_instrumented(
            net, x, cache_residuals=True, cache_heads=cache_heads
        )
    return resids, heads


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(TOK_PATH))
    with np.load(WEIGHTS_PATH) as bank:
        emb_weight = bank["embedding"].copy()
        vocab = bank["terms"].tolist()
    word_to_id = {w: i for i, w in enumerate(vocab)}

    ck = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    net = CoherenceTransformer(emb_weight, max_len=256, dropout=0.0, **ck["cfg"]).to(device)
    net.load_state_dict(ck["state_dict"])
    net.eval()
    cfg = ck["cfg"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    d_model = cfg["d_model"]
    print(f"Loaded {CKPT_PATH.name}: {cfg} (use_base={ck['use_base']}) on {device}")

    # Pre-encode all 20 pairs at d=0 and d=32
    filler32 = make_filler(tok, 32)
    encoded = []
    for fam, hA, hB, cA, cB, neut in PAIRS:
        pA = encode_ids(tok, word_to_id, hA)
        pB = encode_ids(tok, word_to_id, hB)
        pA32 = encode_ids(tok, word_to_id, hA + filler32)
        pB32 = encode_ids(tok, word_to_id, hB + filler32)
        ids_cA = encode_ids(tok, word_to_id, cA)
        ids_cB = encode_ids(tok, word_to_id, cB)
        ids_neut = encode_ids(tok, word_to_id, neut)
        encoded.append({
            "family": fam,
            "pA": pA, "pB": pB,
            "pA32": pA32, "pB32": pB32,
            "cA": ids_cA, "cB": ids_cB, "neut": ids_neut,
            "same_len": len(pA) == len(pB),
        })

    n_same = sum(e["same_len"] for e in encoded)
    print(f"Encoded {len(encoded)} pairs ({n_same}/{len(encoded)} exact same BPE prefix length)")

    # -----------------------------------------------------------------------
    # 1. Baseline counterfactual evaluation (d=0 and d=32)
    # -----------------------------------------------------------------------
    print("\n=== BASELINE COUNTERFACTUAL EVALUATION ===")
    baselines = {}
    for dist_key, kA, kB in [("d0", "pA", "pB"), ("d32", "pA32", "pB32")]:
        Ds, prefs, boths = [], [], []
        per_pair = []
        for e in encoded:
            lp_AA = score_continuation(net, e[kA], e["cA"], device)
            lp_AB = score_continuation(net, e[kA], e["cB"], device)
            lp_BA = score_continuation(net, e[kB], e["cA"], device)
            lp_BB = score_continuation(net, e[kB], e["cB"], device)
            lp_A_neut = score_continuation(net, e[kA], e["neut"], device)
            D = (lp_AA - lp_AB) - (lp_BA - lp_BB)
            prefA = lp_AA > lp_AB
            prefB = lp_BB > lp_BA
            Ds.append(D)
            prefs.append(0.5 * (float(prefA) + float(prefB)))
            boths.append(float(prefA and prefB))
            per_pair.append({
                "lp_AA": lp_AA, "lp_AB": lp_AB,
                "lp_BA": lp_BA, "lp_BB": lp_BB,
                "lp_A_neut": lp_A_neut,
                "margin_A": lp_AA - lp_AB,  # positive prefers cA
                "margin_B": lp_BA - lp_BB,  # negative prefers cB
                "D": D,
            })
        baselines[dist_key] = {
            "mean_D": float(np.mean(Ds)),
            "pref_acc": float(np.mean(prefs)),
            "both_reverse": float(np.mean(boths)),
            "per_pair": per_pair,
        }
        print(f"  [{dist_key}] mean_D={np.mean(Ds):+.4f}  pref_acc={np.mean(prefs):.3f}  both_reverse={np.mean(boths):.3f}")

    # -----------------------------------------------------------------------
    # 2. Experiment 1: Layer x Position Causal Situation-State Transplantation
    #    Patch World B's residual into World A at:
    #      - 'last_tok': only final token of prefix (shared boundary '.')
    #      - 'all_prefix': all aligned prefix tokens (tail-aligned to min len)
    #      - 'diff_toks': only prefix tokens that differ between pA and pB (for same_len pairs)
    # -----------------------------------------------------------------------
    print("\n=== EXPERIMENT 1: LAYER x POSITION TRANSPLANTATION (d=0) ===")
    # Cache all d=0 prefix residuals
    cache_A = [cache_prefix_states(net, e["pA"], device, cache_heads=True) for e in encoded]
    cache_B = [cache_prefix_states(net, e["pB"], device, cache_heads=True) for e in encoded]

    exp1_results = {}
    for scope in ("last_tok", "all_prefix", "diff_toks"):
        exp1_results[scope] = {}
        print(f"\n  Scope: {scope}")
        for layer in range(n_layers + 1):
            shifts, norm_flips, flipped, neut_deltas = [], [], [], []
            for i, e in enumerate(encoded):
                base = baselines["d0"]["per_pair"][i]
                resA = cache_A[i][0][layer][0]  # (LA, d)
                resB = cache_B[i][0][layer][0]  # (LB, d)
                LA, LB = len(e["pA"]), len(e["pB"])

                if scope == "last_tok":
                    posA = [LA - 1]
                    repl = resB[LB - 1 : LB]
                elif scope == "all_prefix":
                    L = min(LA, LB)
                    posA = list(range(LA - L, LA))
                    repl = resB[LB - L : LB]
                elif scope == "diff_toks":
                    if not e["same_len"]:
                        continue
                    posA = [t for t in range(LA) if e["pA"][t] != e["pB"][t]]
                    if not posA:
                        continue
                    repl = resB[posA]

                lp_cA = score_continuation(net, e["pA"], e["cA"], device, patch_resid=(layer, posA, repl))
                lp_cB = score_continuation(net, e["pA"], e["cB"], device, patch_resid=(layer, posA, repl))
                lp_neut = score_continuation(net, e["pA"], e["neut"], device, patch_resid=(layer, posA, repl))

                # Margin shift toward World B: (lp_cB - lp_cA) - (base_AB - base_AA) = base_margin_A - new_margin_A
                new_margin = lp_cA - lp_cB
                shift = base["margin_A"] - new_margin  # positive = moved toward World B
                gap = base["margin_A"] - base["margin_B"]  # = D
                shifts.append(shift)
                if gap > 0.5:
                    norm_flips.append(shift / gap)
                flipped.append(float(lp_cB > lp_cA))
                neut_deltas.append(lp_neut - base["lp_A_neut"])

            res = {
                "mean_shift": round(float(np.mean(shifts)), 4),
                "mean_recovery": round(float(np.mean(norm_flips)), 4) if norm_flips else 0.0,
                "prefer_B_rate": round(float(np.mean(flipped)), 4),
                "neut_lp_delta": round(float(np.mean(neut_deltas)), 4),
                "n": len(shifts),
            }
            exp1_results[scope][f"L{layer}"] = res
            print(
                f"    L{layer}: shift={res['mean_shift']:+.3f}  "
                f"recovery={res['mean_recovery']*100:5.1f}%  "
                f"pref_B={res['prefer_B_rate']*100:5.1f}%  "
                f"neut_dLP={res['neut_lp_delta']:+.3f}"
            )

    # Pick best layer for all_prefix and last_tok
    best_all_L = max(range(n_layers + 1), key=lambda l: exp1_results["all_prefix"][f"L{l}"]["mean_shift"])
    best_last_L = max(range(n_layers + 1), key=lambda l: exp1_results["last_tok"][f"L{l}"]["mean_shift"])
    print(f"\n  Best layers: all_prefix=L{best_all_L}, last_tok=L{best_last_L}")

    # -----------------------------------------------------------------------
    # 3. Mandatory Controls (at best_all_L for all_prefix AND best_last_L for last_tok)
    # -----------------------------------------------------------------------
    print("\n=== MANDATORY CONTROLS ===")
    rng = torch.Generator(device=device)
    rng.manual_seed(42)
    controls = {}
    for scope, layer in [("all_prefix", best_all_L), ("last_tok", best_last_L)]:
        controls[scope] = {}
        print(f"\n  Controls for {scope} @ L{layer}:")
        for ctrl in ("donor_B", "identity", "random_norm", "unrelated_donor", "reversed"):
            shifts, norm_flips, neut_deltas = [], [], []
            for i, e in enumerate(encoded):
                base = baselines["d0"]["per_pair"][i]
                resA = cache_A[i][0][layer][0]
                resB = cache_B[i][0][layer][0]
                resU = cache_B[(i + 5) % len(encoded)][0][layer][0]
                LA, LB, LU = len(e["pA"]), len(e["pB"]), resU.shape[0]

                if scope == "last_tok":
                    posA = [LA - 1]
                    a_slice = resA[LA - 1 : LA]
                    b_slice = resB[LB - 1 : LB]
                    u_slice = resU[LU - 1 : LU]
                else:
                    L = min(LA, LB, LU)
                    posA = list(range(LA - L, LA))
                    a_slice = resA[LA - L : LA]
                    b_slice = resB[LB - L : LB]
                    u_slice = resU[LU - L : LU]

                if ctrl == "donor_B":
                    repl = b_slice
                elif ctrl == "identity":
                    repl = a_slice
                elif ctrl == "unrelated_donor":
                    repl = u_slice
                elif ctrl == "reversed":
                    repl = a_slice - (b_slice - a_slice)
                elif ctrl == "random_norm":
                    diff = b_slice - a_slice
                    noise = torch.randn(diff.shape, generator=rng, device=device, dtype=diff.dtype)
                    noise = noise * (diff.norm(dim=-1, keepdim=True) / noise.norm(dim=-1, keepdim=True).clamp_min(1e-8))
                    repl = a_slice + noise

                lp_cA = score_continuation(net, e["pA"], e["cA"], device, patch_resid=(layer, posA, repl))
                lp_cB = score_continuation(net, e["pA"], e["cB"], device, patch_resid=(layer, posA, repl))
                lp_neut = score_continuation(net, e["pA"], e["neut"], device, patch_resid=(layer, posA, repl))

                shift = base["margin_A"] - (lp_cA - lp_cB)
                gap = base["margin_A"] - base["margin_B"]
                shifts.append(shift)
                if gap > 0.5:
                    norm_flips.append(shift / gap)
                neut_deltas.append(lp_neut - base["lp_A_neut"])

            res = {
                "mean_shift": round(float(np.mean(shifts)), 4),
                "mean_recovery": round(float(np.mean(norm_flips)), 4) if norm_flips else 0.0,
                "neut_lp_delta": round(float(np.mean(neut_deltas)), 4),
            }
            controls[scope][ctrl] = res
            print(
                f"    {ctrl:16s}: shift={res['mean_shift']:+.3f}  "
                f"recovery={res['mean_recovery']*100:5.1f}%  "
                f"neut_dLP={res['neut_lp_delta']:+.3f}"
            )

    # -----------------------------------------------------------------------
    # 4. Experiment 2A: Head-Level Localization (4 layers x n_heads)
    # -----------------------------------------------------------------------
    print(f"\n=== EXPERIMENT 2A: HEAD-LEVEL LOCALIZATION ({n_layers}x{n_heads} heads, all_prefix) ===")
    head_scores = []
    for l_idx in range(n_layers):
        row = []
        for h_idx in range(n_heads):
            shifts, norm_flips = [], []
            for i, e in enumerate(encoded):
                base = baselines["d0"]["per_pair"][i]
                LA, LB = len(e["pA"]), len(e["pB"])
                L = min(LA, LB)
                posA = list(range(LA - L, LA))
                repl = cache_B[i][1][l_idx][0, LB - L : LB, h_idx, :]  # (L, d_model)

                lp_cA = score_continuation(net, e["pA"], e["cA"], device, patch_head=(l_idx, h_idx, posA, repl))
                lp_cB = score_continuation(net, e["pA"], e["cB"], device, patch_head=(l_idx, h_idx, posA, repl))
                shift = base["margin_A"] - (lp_cA - lp_cB)
                gap = base["margin_A"] - base["margin_B"]
                shifts.append(shift)
                if gap > 0.5:
                    norm_flips.append(shift / gap)
            ms = float(np.mean(shifts))
            mr = float(np.mean(norm_flips)) if norm_flips else 0.0
            row.append(ms)
            head_scores.append({"layer": l_idx + 1, "head": h_idx, "mean_shift": round(ms, 4), "mean_recovery": round(mr, 4)})
        print(f"  Block {l_idx+1}: " + "  ".join(f"H{h}={v:+.3f}" for h, v in enumerate(row)))

    head_scores_sorted = sorted(head_scores, key=lambda x: x["mean_shift"], reverse=True)
    print("  Top 6 causal heads:")
    for hs in head_scores_sorted[:6]:
        print(f"    L{hs['layer']}H{hs['head']}: shift={hs['mean_shift']:+.3f}  recovery={hs['mean_recovery']*100:5.1f}%")

    # -----------------------------------------------------------------------
    # 5. Experiment 2B: Low-Rank Subspace & Transferable Steering (last_tok @ best_last_L)
    #    Train/Test split: even indices (10 pairs, 2 per family) vs odd indices (10 pairs)
    # -----------------------------------------------------------------------
    print(f"\n=== EXPERIMENT 2B: LOW-RANK SUBSPACE & ZERO-ORACLE STEERING (last_tok @ L{best_last_L}) ===")
    train_idx = [i for i in range(len(encoded)) if i % 2 == 0]
    test_idx = [i for i in range(len(encoded)) if i % 2 == 1]

    diffs_train = torch.stack([
        cache_B[i][0][best_last_L][0, -1] - cache_A[i][0][best_last_L][0, -1]
        for i in train_idx
    ])  # (10, d_model)

    # Mean steering vector (zero-oracle!)
    mean_vec = diffs_train.mean(dim=0, keepdim=True)  # (1, d_model)
    # SVD of train diffs for rank-k subspace projection
    _, S_vals, Vh = torch.linalg.svd(diffs_train, full_matrices=False)
    sv_energy = (S_vals ** 2) / (S_vals ** 2).sum()

    steering_results = {"singular_value_energy_top5": [round(float(x), 4) for x in sv_energy[:5]]}
    print(f"  Train diff SVD energy (top 5): {steering_results['singular_value_energy_top5']}")

    # Test zero-oracle mean vector on held-out test pairs
    for alpha in (0.5, 1.0, 1.5):
        shifts, norm_flips, neut_deltas = [], [], []
        for i in test_idx:
            e = encoded[i]
            base = baselines["d0"]["per_pair"][i]
            LA = len(e["pA"])
            a_last = cache_A[i][0][best_last_L][0, LA - 1 : LA]
            repl = a_last + alpha * mean_vec
            lp_cA = score_continuation(net, e["pA"], e["cA"], device, patch_resid=(best_last_L, [LA - 1], repl))
            lp_cB = score_continuation(net, e["pA"], e["cB"], device, patch_resid=(best_last_L, [LA - 1], repl))
            lp_neut = score_continuation(net, e["pA"], e["neut"], device, patch_resid=(best_last_L, [LA - 1], repl))
            shift = base["margin_A"] - (lp_cA - lp_cB)
            gap = base["margin_A"] - base["margin_B"]
            shifts.append(shift)
            if gap > 0.5:
                norm_flips.append(shift / gap)
            neut_deltas.append(lp_neut - base["lp_A_neut"])
        res = {
            "mean_shift": round(float(np.mean(shifts)), 4),
            "mean_recovery": round(float(np.mean(norm_flips)), 4) if norm_flips else 0.0,
            "neut_lp_delta": round(float(np.mean(neut_deltas)), 4),
        }
        steering_results[f"zero_oracle_alpha_{alpha}"] = res
        print(
            f"  Zero-oracle mean_vec (alpha={alpha}): shift={res['mean_shift']:+.3f}  "
            f"recovery={res['mean_recovery']*100:5.1f}%  neut_dLP={res['neut_lp_delta']:+.3f}"
        )

    # Test rank-k subspace projection on held-out test pairs
    for k in (1, 2, 4, 8):
        Vk = Vh[:k]  # (k, d_model)
        shifts, norm_flips, neut_deltas = [], [], []
        for i in test_idx:
            e = encoded[i]
            base = baselines["d0"]["per_pair"][i]
            LA, LB = len(e["pA"]), len(e["pB"])
            a_last = cache_A[i][0][best_last_L][0, LA - 1 : LA]
            b_last = cache_B[i][0][best_last_L][0, LB - 1 : LB]
            diff = b_last - a_last
            proj = (diff @ Vk.T) @ Vk
            repl = a_last + proj
            lp_cA = score_continuation(net, e["pA"], e["cA"], device, patch_resid=(best_last_L, [LA - 1], repl))
            lp_cB = score_continuation(net, e["pA"], e["cB"], device, patch_resid=(best_last_L, [LA - 1], repl))
            lp_neut = score_continuation(net, e["pA"], e["neut"], device, patch_resid=(best_last_L, [LA - 1], repl))
            shift = base["margin_A"] - (lp_cA - lp_cB)
            gap = base["margin_A"] - base["margin_B"]
            shifts.append(shift)
            if gap > 0.5:
                norm_flips.append(shift / gap)
            neut_deltas.append(lp_neut - base["lp_A_neut"])
        res = {
            "mean_shift": round(float(np.mean(shifts)), 4),
            "mean_recovery": round(float(np.mean(norm_flips)), 4) if norm_flips else 0.0,
            "neut_lp_delta": round(float(np.mean(neut_deltas)), 4),
        }
        steering_results[f"subspace_rank_{k}"] = res
        print(
            f"  Subspace proj (rank={k}):           shift={res['mean_shift']:+.3f}  "
            f"recovery={res['mean_recovery']*100:5.1f}%  neut_dLP={res['neut_lp_delta']:+.3f}"
        )

    # Save results.json
    out = {
        "checkpoint": str(CKPT_PATH.name),
        "cfg": cfg,
        "n_pairs": len(encoded),
        "baselines": {
            k: {m: round(v[m], 4) for m in ("mean_D", "pref_acc", "both_reverse")}
            for k, v in baselines.items()
        },
        "exp1_transplantation": exp1_results,
        "best_layers": {"all_prefix": best_all_L, "last_tok": best_last_L},
        "controls": controls,
        "exp2_heads_top10": head_scores_sorted[:10],
        "exp2_steering": steering_results,
        "elapsed_s": round(time.time() - t0, 2),
    }
    out_path = ROOT / "results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\nSaved {out_path} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()

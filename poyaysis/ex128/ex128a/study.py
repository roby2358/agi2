#!/usr/bin/env python3
"""ex128a: Inflection Heads & Counterfactual Pivot Suite on Frozen ex125.

Tests whether L2H0, L3H5, and long-range quiet-at-curvature heads (L1H4, L2H1, L2H3)
detect, release, or construct context-appropriate narrative pivots.
Uses 20 counterfactual pivot pairs where the SAME two candidate continuations (S, H)
reverse which is a Productive Inflection vs an Irrelevant Diversion depending on the prefix.
"""

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parent
EX128 = ROOT.parent
AGI2_DIR = EX128.parent.parent
VENV_PY = AGI2_DIR / ".venv" / "bin" / "python"
if VENV_PY.exists() and Path(sys.executable).resolve() != VENV_PY.resolve():
    os.execv(str(VENV_PY), [str(VENV_PY), *sys.argv])

import numpy as np
import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

EX124C = EX128.parent / "ex124" / "ex124c"
EX125 = EX128.parent / "ex125"
sys.path.insert(0, str(EX125))
from coherence_model import CoherenceTransformer, apply_rope, precompute_rope


# ---------------------------------------------------------------------------
# 20 Counterfactual Pivot Pairs: (family, prefixA, prefixB, pivot_marker, contA, contB, neutral_cont)
# In World A, pivot_marker + contA is Productive Inflection, pivot_marker + contB is Irrelevant Diversion.
# In World B, pivot_marker + contB is Productive Inflection, pivot_marker + contA is Irrelevant Diversion.
# ---------------------------------------------------------------------------
PIVOT_PAIRS = [
    ("boat_rabbit",
     "Lily lost her red boat by the river. She walked along the bank looking sad.",
     "Lily wanted to play like a little rabbit in the yard. She watched the bunnies in the grass.",
     " Suddenly, she",
     " spotted the red boat floating near a rock.",
     " started hopping up and down on the grass.",
     " looked up at the bright blue sky."),
    ("key_bird",
     "Sam dropped his shiny key in the tall grass. He bent down to look around.",
     "Sam loved listening to the songbirds in the morning. He stood quietly under the oak tree.",
     " Suddenly, he",
     " saw the shiny key glinting beside his shoe.",
     " heard a tiny robin singing on a branch.",
     " felt a cool breeze on his face."),
    ("kite_cake",
     "Ben was flying his blue kite on the windy hill. The string pulled hard in his hand.",
     "Ben was helping Mom bake a sweet cake in the kitchen. The oven was warm and bright.",
     " Suddenly, he",
     " felt the kite string snap in the wind.",
     " smelled the sweet cake burning in the oven.",
     " heard the clock ticking on the wall."),
    ("dog_rain",
     "Mia was looking for her little brown puppy in the park. She called its name softly.",
     "Mia was walking home from the park without an umbrella. Dark clouds covered the sun.",
     " Suddenly, she",
     " heard a happy bark behind the bushes.",
     " felt cold raindrops falling on her nose.",
     " saw a leaf drift down the path."),
    ("wagon_fish",
     "Tom was pulling his wooden wagon down the rocky hill. One wheel wobbled back and forth.",
     "Tom was sitting by the quiet pond with his fishing pole. He watched the clear water.",
     " Suddenly, he",
     " heard the wooden wheel pop right off.",
     " felt a big fish tug on his line.",
     " noticed a cloud pass over the hill."),
    ("book_cat",
     "Lucy was searching the library for her favorite picture book. She checked the bottom shelf.",
     "Lucy was sitting on the porch drinking warm milk. She heard soft paws on the steps.",
     " Suddenly, she",
     " found the missing book tucked behind a box.",
     " saw a fluffy white cat jump onto her lap.",
     " heard a car drive down the street."),
    ("hat_frog",
     "Noah chased his warm yellow hat across the windy field. It tumbled over the grass.",
     "Noah knelt beside the muddy puddle after the storm. He peered into the dark water.",
     " Suddenly, he",
     " caught his yellow hat before it blew away.",
     " saw a green frog leap out of the water.",
     " heard the wind rustling the tall trees."),
    ("doll_bee",
     "Anna was trying to fix her painted doll at the table. Its wooden arm was loose.",
     "Anna was picking bright yellow flowers in the garden. The sunny yard smelled sweet.",
     " Suddenly, she",
     " snapped the wooden arm right back into place.",
     " saw a fuzzy bee land on a petal.",
     " heard her mother calling from the door."),
    ("ball_bell",
     "Emma kicked her green ball too hard near the fence. It rolled into the thick hedge.",
     "Emma waited on the porch for the ice cream truck. She listened down the quiet road.",
     " Suddenly, she",
     " spotted the green ball under the low branches.",
     " heard the cheerful bell ringing down the street.",
     " saw a squirrel run across the yard."),
    ("train_snow",
     "Leo was building a long toy train track on the rug. The last piece did not fit.",
     "Leo was staring out the bedroom window in winter. The gray sky was very cold.",
     " Suddenly, he",
     " figured out how to connect the last track.",
     " saw soft white snowflakes begin to fall.",
     " heard his sister laughing in the hall."),
    ("cup_star",
     "Sara carried a full cup of apple juice to the table. Her hands were a little shaky.",
     "Sara lay on a blanket in the backyard at night. The dark sky was clear and wide.",
     " Suddenly, she",
     " tripped on the rug and spilled the juice.",
     " saw a bright shooting star cross the sky.",
     " took a deep breath and smiled."),
    ("bike_duck",
     "Jack rode his red bike down the smooth sidewalk. He pedaled faster and faster.",
     "Jack tossed crumbs of bread into the calm lake. The water rippled near the dock.",
     " Suddenly, he",
     " hit a small stone and wobbled sideways.",
     " saw three little ducks swim right toward him.",
     " looked over at the tall green pines."),
    ("crown_thunder",
     "Zoe was gluing shiny stars onto her paper crown. The paper was thin and fragile.",
     "Zoe was reading a story in her cozy bed. The evening sky turned dark outside.",
     " Suddenly, she",
     " tore the paper crown right down the middle.",
     " heard a loud rumble of thunder outside.",
     " turned the page and kept sitting still."),
    ("sled_squirrel",
     "Owen dragged his blue sled up the snowy slope. The hill was steep and slippery.",
     "Owen placed a pile of acorns under the pine tree. He stepped back to watch quietly.",
     " Suddenly, he",
     " slipped on the ice and slid back down.",
     " saw a gray squirrel dash over for the nuts.",
     " heard a distant train whistle blow."),
    ("drawing_paint",
     "Ella was finishing a pretty drawing for Dad on the desk. She reached for the red crayon.",
     "Ella was washing her muddy boots by the garden hose. The faucet was stiff to turn.",
     " Suddenly, she",
     " snapped the red crayon right in half.",
     " sprayed cold water all over her shirt.",
     " looked at the window in surprise."),
    ("cookie_owl",
     "Max reached up to the high shelf for the cookie jar. He stood on his tiptoes.",
     "Max walked along the dark forest trail at dusk. The tall trees were very quiet.",
     " Suddenly, he",
     " knocked the lid off the glass cookie jar.",
     " heard a wise old owl hoot above him.",
     " paused for a moment in the quiet."),
    ("shoe_butterfly",
     "Amy was tying her new running shoes before the race. One lace was badly tangled.",
     "Amy was sitting still on a stone in the meadow. The warm sun shone on her hands.",
     " Suddenly, she",
     " pulled the knot free and tied a neat bow.",
     " saw an orange butterfly rest on her knee.",
     " heard the grass whisper in the breeze."),
    ("block_rainbow",
     "Dan stacked wooden blocks into a very tall tower. The top block leaned to one side.",
     "Dan watched the afternoon rain stop outside the window. The bright sun peeked through.",
     " Suddenly, he",
     " watched the whole wooden tower crash down.",
     " saw a bright rainbow arch across the sky.",
     " clapped his hands and grinned."),
    ("apple_crab",
     "Kate reached for a ripe red apple on the low branch. The branch bounced up and down.",
     "Kate dug a deep moat around her sandcastle at the beach. The waves rolled nearby.",
     " Suddenly, she",
     " watched the ripe apple drop into her basket.",
     " saw a tiny crab scuttle into the moat.",
     " heard seagulls crying far above."),
    ("drum_candle",
     "Eli marched around the living room beating his toy drum. He tapped it louder and louder.",
     "Eli sat at the dining table for his birthday party. Everyone gathered around the cake.",
     " Suddenly, he",
     " dropped the wooden drumstick under the couch.",
     " blew out all the bright candles at once.",
     " smiled at everyone in the room."),
]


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


def encode_ids(tok, text: str, V: int) -> List[int]:
    return [i if i < V else 0 for i in tok.encode(text).ids]


def forward_ablate(model, x_ids, cos_all, sin_all, ablate_heads=None, pos_mask=None):
    """Run ex125 forward pass, zeroing out `ablate_heads` (set of (l, h)) at positions where pos_mask[t] is True."""
    x = model.in_proj(model.emb(x_ids))
    nL, nH = model.n_layers, model.n_heads
    head_dim = model.d_model // nH
    for l in range(nL):
        blk = model.blocks[l]
        u = blk.ln1(x)
        B, T_, C = u.shape
        qkv = blk.attn.qkv(u).view(B, T_, 3, nH, head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos_all, sin_all)
        k = apply_rope(k.transpose(1, 2), cos_all, sin_all)
        v = v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=True)
        W_o = blk.attn.proj.weight
        attn_out = torch.zeros_like(x)
        for h_idx in range(nH):
            W_oh = W_o[:, h_idx * head_dim : (h_idx + 1) * head_dim]
            o_h = F.linear(y[:, h_idx], W_oh)
            if ablate_heads and (l, h_idx) in ablate_heads:
                if pos_mask is None:
                    o_h = torch.zeros_like(o_h)
                else:
                    o_h = o_h * (~pos_mask).unsqueeze(0).unsqueeze(-1).to(o_h.dtype)
            attn_out = attn_out + o_h
        u2 = x + attn_out
        x = u2 + blk.fc2(F.gelu(blk.fc1(blk.ln2(u2))))
    return model.head(model.ln_f(x))


def score_pivot_pair(model, tok, V, cos_all, sin_all, device, pair, ablate_heads=None, phase="all"):
    """Compute D_pivot = [l(cA|A) - l(cB|A)] + [l(cB|B) - l(cA|B)],
    first-token D_pivot_1st, and neutral continuation NLL.
    phase in {'all', 'pre_pivot', 'pivot_marker', 'post_pivot'}.
    """
    _, prefA, prefB, marker, cA, cB, cN = pair

    def score_one(pref, cont):
        p_ids = encode_ids(tok, pref, V)
        m_ids = encode_ids(tok, marker, V)
        c_ids = encode_ids(tok, cont, V)
        ids = (p_ids + m_ids + c_ids)[:250]
        T = len(ids)
        p_len = len(p_ids)
        pm_len = p_len + len(m_ids)
        x_ids = torch.tensor([ids], dtype=torch.long, device=device)
        pos_mask = None
        if ablate_heads is not None and phase != "all":
            pos_mask = torch.zeros(T, dtype=torch.bool, device=device)
            if phase == "pre_pivot":
                pos_mask[:p_len] = True
            elif phase == "pivot_marker":
                pos_mask[p_len:pm_len] = True
            elif phase == "post_pivot":
                pos_mask[pm_len:] = True
        logits = forward_ablate(model, x_ids, cos_all, sin_all, ablate_heads=ablate_heads, pos_mask=pos_mask)
        logp = F.log_softmax(logits[0], dim=-1)
        # Score continuation tokens (after marker)
        tok_lps = [logp[i - 1, ids[i]].item() for i in range(pm_len, T)]
        first_lp = tok_lps[0] if tok_lps else 0.0
        total_lp = sum(tok_lps)
        mean_nll = -total_lp / max(len(tok_lps), 1)
        return total_lp, first_lp, mean_nll

    sAA, fAA, _ = score_one(prefA, cA)
    sAB, fAB, _ = score_one(prefA, cB)
    sBA, fBA, _ = score_one(prefB, cA)
    sBB, fBB, _ = score_one(prefB, cB)
    _, _, nll_NA = score_one(prefA, cN)
    _, _, nll_NB = score_one(prefB, cN)

    d_tot = (sAA - sAB) + (sBB - sBA)
    d_1st = (fAA - fAB) + (fBB - fBA)
    both_ok = 1.0 if (sAA > sAB and sBB > sBA) else 0.0
    neut_nll = 0.5 * (nll_NA + nll_NB)
    return d_tot, d_1st, both_ok, neut_nll


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok, cfg, V = load_ex125(device)
    nL, nH = cfg["n_layers"], cfg["n_heads"]
    head_dim = cfg["d_model"] // nH
    cos_all, sin_all = precompute_rope(head_dim, max_len=256)
    cos_all, sin_all = cos_all.to(device), sin_all.to(device)

    # 1. Baseline & head-group ablations across phases
    head_groups = {
        "baseline": None,
        "L2H0": {(2, 0)},
        "L3H5": {(3, 5)},
        "L2H0+L3H5": {(2, 0), (3, 5)},
        "L1H3": {(1, 3)},
        "long_quiet": {(1, 4), (2, 1), (2, 3)},
        "ctrl_L0H2": {(0, 2)},
    }
    phases = ["all", "pre_pivot", "pivot_marker", "post_pivot"]
    results = {}

    with torch.no_grad():
        for gname, hset in head_groups.items():
            results[gname] = {}
            ph_list = ["all"] if hset is None else phases
            for ph in ph_list:
                ds, d1s, boks, nnlls = [], [], [], []
                for pair in PIVOT_PAIRS:
                    dt, d1, bok, nnll = score_pivot_pair(model, tok, V, cos_all, sin_all, device, pair, hset, ph)
                    ds.append(dt)
                    d1s.append(d1)
                    boks.append(bok)
                    nnlls.append(nnll)
                results[gname][ph] = {
                    "D_pivot": float(np.mean(ds)),
                    "D_1st": float(np.mean(d1s)),
                    "both_acc": float(np.mean(boks)),
                    "neut_nll": float(np.mean(nnlls)),
                }

    base = results["baseline"]["all"]
    print(f"=== ex128a: COUNTERFACTUAL PIVOT SUITE (20 families, ex125 4L) ===")
    print(f"Baseline: D_pivot={base['D_pivot']:+.3f}, D_1st={base['D_1st']:+.3f}, both_acc={base['both_acc']*100:.1f}%, neut_nll={base['neut_nll']:.3f}\n")
    print(f"{'Group':<12} {'Phase':<13} {'D_pivot':>9} {'dD_piv':>8} {'D_1st':>8} {'Both%':>7} {'NeutNLL':>8} {'dNeut':>7}")
    for gname in head_groups:
        if gname == "baseline":
            continue
        for ph in phases:
            r = results[gname][ph]
            print(
                f"{gname:<12} {ph:<13} {r['D_pivot']:+9.3f} {r['D_pivot']-base['D_pivot']:+8.3f} "
                f"{r['D_1st']:+8.3f} {r['both_acc']*100:6.1f}% {r['neut_nll']:8.3f} {r['neut_nll']-base['neut_nll']:+7.3f}"
            )

    # 2. All-24-head single-head ablation scan on phase='all' to see if any other head dominates D_pivot
    scan = []
    with torch.no_grad():
        for l in range(nL):
            for h_idx in range(nH):
                ds, boks, nnlls = [], [], []
                for pair in PIVOT_PAIRS:
                    dt, _, bok, nnll = score_pivot_pair(model, tok, V, cos_all, sin_all, device, pair, {(l, h_idx)}, "all")
                    ds.append(dt)
                    boks.append(bok)
                    nnlls.append(nnll)
                scan.append({
                    "head": f"L{l}H{h_idx}",
                    "D_pivot": float(np.mean(ds)),
                    "dD_pivot": float(np.mean(ds) - base["D_pivot"]),
                    "both_acc": float(np.mean(boks)),
                    "d_neut_nll": float(np.mean(nnlls) - base["neut_nll"]),
                })
    scan.sort(key=lambda d: d["dD_pivot"])
    print("\n=== TOP-6 MOST CAUSAL HEADS FOR D_PIVOT (SINGLE-HEAD ABLATION) ===")
    for s in scan[:6]:
        print(f"  {s['head']:<6} D_pivot={s['D_pivot']:+.3f} (dD={s['dD_pivot']:+.3f}) both={s['both_acc']*100:5.1f}% dNeutNLL={s['d_neut_nll']:+.3f}")

    out = {"baseline": base, "group_results": results, "single_head_scan": scan, "elapsed_s": round(time.time() - t0, 1)}
    (ROOT / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {ROOT / 'results.json'} in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()

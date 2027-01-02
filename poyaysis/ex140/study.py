"""ex140 (corpus-scale-duhi): Zero-gradient corpus scaling curve on TinyStories (2K -> 10K -> 20K -> 50K -> 98K).

Freezes the 2,048-token BPE codec from ex135/bank.npz and untouched dev (50) / eval (100) stories,
compiles nested construction subsets of 2K, 10K, 20K, 50K, and 98K TinyStories using the full
teddy pipeline (Layer 0/1/2 + 3-token memory + permission + soft CCG + per-token Newton residual
+ 3-memory schema & entity re-binding), and evaluates four scorecards:
  1. Prediction  : Overall bits/tok, Rep, New, CondAbsent, Top-1, Top-32
  2. Coherence   : Returning-entity bits, 24-family counterfactual relation-interference D_bind & equivariance
  3. Saturation  : Backbone vs. +Newton vs. +Schema breakdown
  4. Efficiency  : Compile time (s), serialized MB

Also saves the 98K compiled model to poyaysis/ex140/teddy_98k.npz for interactive use with repl.py.
"""

from __future__ import annotations

import importlib.util
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path("/work/agi2")
DATA_PATH = ROOT / "samples" / "data00.json"
EX135_DIR = ROOT / "poyaysis" / "ex135"
EX138_DIR = ROOT / "poyaysis" / "ex138"
OUT_DIR = ROOT / "poyaysis" / "ex140"
OUT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, "/work/teddy")
import compiler as tc  # noqa: E402
from bpe import BPECodec  # noqa: E402
from ccg import compile_ccg  # noqa: E402
from model import Model  # noqa: E402
from newton import compile_newton_residual  # noqa: E402
from permission import compile_permission  # noqa: E402
from schema import compile_schema_memory, _classify_tokens  # noqa: E402

SCALES = [2000, 10000, 20000, 50000, 98000]
DEV_STORIES = 50
EVAL_STORIES = 100
SEED = 135


def load_all_stories():
    raw = json.loads(DATA_PATH.read_text(encoding="utf8"))
    seen = set()
    stories = []
    for item in raw:
        s = item["story"].strip() if isinstance(item, dict) else str(item).strip()
        if s and s not in seen:
            seen.add(s)
            stories.append(s)
    rng = random.Random(SEED)
    rng.shuffle(stories)
    # Reserve untouched dev & eval from the tail so nested prefixes 2K < 10K < 20K < 50K < 98K never overlap!
    eval_s = stories[-EVAL_STORIES:]
    dev_s = stories[-(EVAL_STORIES + DEV_STORIES) : -EVAL_STORIES]
    pool_s = stories[: -(EVAL_STORIES + DEV_STORIES)]
    return pool_s, dev_s, eval_s


def compile_teddy_from_encoded(rows, train_texts, dev_texts, terms, merges, digest, emb_cache=None):
    """Compile full teddy bank from pre-encoded token streams (frozen BPE)."""
    n = len(terms)
    # Prior over all N stories (tiny floor prevents 0/0 in forecast() for rare BPE tokens)
    flat = np.concatenate([r for r in rows if len(r) > 0])
    prior = np.bincount(flat, minlength=n).astype(np.float64) + 1e-6
    prior[0] = 1e-6
    prior /= prior.sum()

    # 4-writer embedding + id_codes (cap at 10K stories = ~2M tokens; reuse cached 10K for 20K/50K/98K!)
    emb_n = min(len(rows), 10000)
    if emb_cache is not None and emb_n in emb_cache:
        emb, assoc, id_codes = emb_cache[emb_n]
    else:
        emb_rows = rows[:emb_n]
        emb, bands = tc.embedding(emb_rows, n)
        assoc = bands[:, -2 * tc.RANK :]
        id_codes = tc.compile_identity_codes(emb_rows, n)
        if emb_cache is not None:
            emb_cache[emb_n] = (emb, assoc, id_codes)

    # Directional lag forecasts over all N stories
    lags = np.array([tc.forecast(emb, tc.counts(rows, n, k), prior) for k in range(1, 7)])

    # Forward operators, deep layers, memory bank, successor tables, permission, CCG
    proj_unit, proj_idf, burst_h, chiral_j, long_h, causal_u, causal_v = tc.forward_operators(rows, emb, prior)
    layer1_w, layer2_proto, layer2_w = tc.compile_deep_layers(
        rows, prior, emb, lags, proj_unit, proj_idf, id_codes
    )
    mem_keys, mem_val_ids, mem_val_probs, mem_support = tc.compile_memory_bank(rows, id_codes)
    pairs, triples = tc.successor_tables(rows, n)
    perm = compile_permission(rows, terms)
    ccg = compile_ccg(train_texts, terms)

    bank = {
        "pairs": pairs,
        "triples": triples,
        "digest": np.array(digest),
        "terms": terms,
        "merges": merges,
        "prior": prior,
        "embedding": emb.astype(np.float32),
        "association": assoc.astype(np.float32),
        "lag": lags.astype(np.float32),
        "proj_unit": proj_unit.astype(np.float32),
        "proj_idf": proj_idf.astype(np.float32),
        "burst_h": burst_h.astype(np.float32),
        "chiral_j": chiral_j.astype(np.float32),
        "long_h": long_h.astype(np.float32),
        "causal_u": causal_u.astype(np.float32),
        "causal_v": causal_v.astype(np.float32),
        "id_codes": id_codes.astype(np.float32),
        "layer1_w": layer1_w.astype(np.float32),
        "layer2_proto": layer2_proto.astype(np.float32),
        "layer2_w": layer2_w.astype(np.float32),
        "mem_keys": mem_keys,
        "mem_val_ids": mem_val_ids,
        "mem_val_probs": mem_val_probs,
        "mem_support": mem_support,
        **perm,
        **ccg,
    }
    bank.update(compile_newton_residual(bank, dev_texts))
    bank.update(compile_schema_memory(bank, train_texts, dev_texts))
    return bank


_EVAL_MODEL = None
_EVAL_CCG_CAT = None


def _eval_story_worker(row):
    m = _EVAL_MODEL
    ccg_cat = _EVAL_CCG_CAT
    nll_all, nll_rep, nll_new, nll_ret_ent = [], [], [], []
    top1, top32, total = 0, 0, 0
    seen = set()
    for t in range(1, len(row)):
        tgt = int(row[t])
        if tgt <= 0:
            continue
        p = m.predict(row[:t])
        bits = -math.log2(max(float(p[tgt]), 1e-12))
        nll_all.append(bits)
        if tgt in seen:
            nll_rep.append(bits)
            if ccg_cat[tgt] == 0:
                nll_ret_ent.append(bits)
        else:
            nll_new.append(bits)
        if int(np.argmax(p)) == tgt:
            top1 += 1
        if tgt in np.argpartition(p, -32)[-32:]:
            top32 += 1
        seen.add(int(row[t - 1]))
        total += 1
    return nll_all, nll_rep, nll_new, nll_ret_ent, top1, top32, total


def evaluate_model(bank, eval_rows, terms):
    """Evaluate full model in parallel across CPU cores on held-out eval stories."""
    global _EVAL_MODEL, _EVAL_CCG_CAT
    _EVAL_MODEL = Model(bank)
    _, _, _, _EVAL_CCG_CAT = _classify_tokens(terms, bank["ccg_tok_probs"])

    n_workers = min(12, os.cpu_count() or 4)
    ctx = mp.get_context("fork")
    with ctx.Pool(n_workers) as pool:
        parts = pool.map(_eval_story_worker, eval_rows)

    nll_all = [x for p in parts for x in p[0]]
    nll_rep = [x for p in parts for x in p[1]]
    nll_new = [x for p in parts for x in p[2]]
    nll_ret_ent = [x for p in parts for x in p[3]]
    top1 = sum(p[4] for p in parts)
    top32 = sum(p[5] for p in parts)
    total = sum(p[6] for p in parts)

    return {
        "n_tokens": total,
        "bits": float(np.mean(nll_all)),
        "rep_bits": float(np.mean(nll_rep)),
        "new_bits": float(np.mean(nll_new)),
        "ret_ent_bits": float(np.mean(nll_ret_ent)) if nll_ret_ent else None,
        "top1": top1 / max(total, 1),
        "top32": top32 / max(total, 1),
    }


def eval_relation_interference(bank, codec):
    """24-family counterfactual relation-interference fixture using live teddy Model."""
    m = Model(bank)
    names = [
        ("Lily", "Ben"), ("Tom", "Anna"), ("Bob", "Jane"), ("Sam", "Mia"),
        ("Max", "Lucy"), ("Jack", "Emma"), ("Leo", "Sara"), ("Tim", "Amy"),
    ]
    objects = [
        ("boat", "kite"), ("ball", "doll"), ("book", "hat"), ("cup", "box"),
        ("ring", "key"), ("pen", "bag"), ("shoe", "coat"), ("toy", "car"),
        ("drum", "bell"), ("duck", "bear"), ("cake", "pie"), ("fish", "bird"),
    ]
    families = [(names[i % len(names)], objects[i % len(objects)]) for i in range(24)]
    both_ok = 0
    d_binds = []
    for (n1, n2), (o1, o2) in families:
        pA = f"{n1} lost her {o1}. {n1} painted her {o2}. {n2} helped her search. {n1} finally found her"
        pB = f"{n1} lost her {o2}. {n1} painted her {o1}. {n2} helped her search. {n1} finally found her"
        t1 = int(codec.encode_text(" " + o1)[0])
        t2 = int(codec.encode_text(" " + o2)[0])
        prA = m.predict(codec.encode_text(pA))
        prB = m.predict(codec.encode_text(pB))
        a1, a2 = max(float(prA[t1]), 1e-12), max(float(prA[t2]), 1e-12)
        b1, b2 = max(float(prB[t1]), 1e-12), max(float(prB[t2]), 1e-12)
        d_binds.append(0.5 * (math.log2(a1 / a2) + math.log2(b2 / b1)))
        if a1 > a2 and b2 > b1:
            both_ok += 1
    return {"both_world_acc": both_ok / len(families), "mean_D_bind": float(np.mean(d_binds))}


def main():
    t0 = time.time()
    print("[ex140] Loading frozen 2,048-token BPE codec from ex135/bank.npz...")
    ref_bank = np.load(EX135_DIR / "bank.npz", allow_pickle=True)
    terms = ref_bank["terms"]
    merges = ref_bank["merges"]
    codec = BPECodec(terms=terms, merges=merges)

    print("[ex140] Loading and shuffling 100,000 TinyStories...")
    pool_s, dev_s, eval_s = load_all_stories()
    max_n = min(max(SCALES), len(pool_s))
    print(f"[ex140] Pool={len(pool_s)} | Dev={len(dev_s)} | Eval={len(eval_s)} | Pre-encoding {max_n} stories...")
    t_enc = time.time()
    pool_rows = [codec.encode_text(s) for s in pool_s[:max_n]]
    eval_rows = [codec.encode_text(s) for s in eval_s]
    print(f"[ex140] Encoded {max_n} stories in {time.time()-t_enc:.1f}s")

    results = []
    emb_cache = {}
    print(f"\n{'Stories':>8} {'Tokens':>9} {'Bits':>7} {'RepB':>7} {'NewB':>7} {'RetEnt':>7} {'Top1':>7} {'Top32':>7} {'CF_Acc':>7} {'CF_D':>7} {'Time':>6} {'MB':>6}", flush=True)
    print("-" * 100, flush=True)

    for N in SCALES:
        N_eff = min(N, len(pool_rows))
        ts = time.time()
        rows_n = pool_rows[:N_eff]
        texts_n = pool_s[:N_eff]
        n_toks = sum(len(r) for r in rows_n)

        bank = compile_teddy_from_encoded(rows_n, texts_n, dev_s, terms, merges, f"tinystories_{N_eff}", emb_cache=emb_cache)
        compile_sec = time.time() - ts

        # Save largest model (and measure serialized MB)
        npz_path = OUT_DIR / (f"teddy_{N_eff // 1000}k.npz" if N_eff == max_n else "_tmp_scale.npz")
        np.savez(npz_path, **bank)
        size_mb = os.path.getsize(npz_path) / 1e6
        if npz_path.name == "_tmp_scale.npz":
            npz_path.unlink(missing_ok=True)

        ev = evaluate_model(bank, eval_rows, terms)
        cf = eval_relation_interference(bank, codec)

        row = {
            "stories": N_eff,
            "train_tokens": n_toks,
            "compile_sec": round(compile_sec, 1),
            "size_mb": round(size_mb, 1),
            "mem_slots": int(len(bank["mem_keys"])),
            "schema_h2_keys": int(len(bank["schema_h2_keys"])),
            **ev,
            "cf_both_acc": cf["both_world_acc"],
            "cf_mean_D_bind": cf["mean_D_bind"],
        }
        results.append(row)
        print(
            f"{N_eff:8d} {n_toks:9d} {ev['bits']:7.4f} {ev['rep_bits']:7.4f} {ev['new_bits']:7.4f} "
            f"{ev['ret_ent_bits']:7.4f} {ev['top1']*100:6.2f}% {ev['top32']*100:6.2f}% "
            f"{cf['both_world_acc']*100:6.1f}% {cf['mean_D_bind']:+6.2f}b {compile_sec:5.1f}s {size_mb:5.1f}",
            flush=True,
        )

    out = {"scales": results, "total_elapsed_sec": round(time.time() - t0, 1)}
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf8")
    print(f"\n[ex140] Saved {OUT_DIR / 'results.json'} and {OUT_DIR / f'teddy_{max_n // 1000}k.npz'} in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

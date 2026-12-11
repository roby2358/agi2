"""Compile the exact Xorshift32 transformer, train standard GPT baseline(s),
save weights to ex05/*.pt, and print a head-to-head comparison.

Usage:
    uv run python ex05/compile_and_train.py
    uv run python ex05/compile_and_train.py --steps 600 --large
    uv run python ex05/compile_and_train.py --skip-train   # compile + eval only
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

EX05_DIR = Path(__file__).resolve().parent
if str(EX05_DIR) not in sys.path:
    sys.path.insert(0, str(EX05_DIR))

from bit_prng import (
    compile_bit_xorshift_transformer,
    save_bit_compiled,
)
from compiled_prng import (
    compile_xorshift_transformer,
    load_compiled,
    save_compiled,
)
from stats_suite import format_stats_report, run_stats_suite
from trained_gpt import (
    PRESETS,
    evaluate_model,
    load_trained,
    save_trained,
    train_gpt,
)
from xorshift import int_to_hex, xorshift32_sequence

COMPILED_PATH = EX05_DIR / "compiled_weights.pt"
BIT_COMPILED_PATH = EX05_DIR / "bit_weights.pt"
SMALL_GPT_PATH = EX05_DIR / "trained_small.pt"
LARGE_GPT_PATH = EX05_DIR / "trained_large.pt"


def rollout_exact_steps(
    model,
    seed: int = 0xDEADBEEF,
    n_states: int = 100,
) -> Tuple[int, List[int], List[int]]:
    """Compare autoregressive rollout against reference Xorshift32."""
    ref = xorshift32_sequence(seed, n_states)[1:]
    gen = model.generate_states(seed, n_states)[1:]
    exact_prefix = 0
    for a, b in zip(ref, gen):
        if a == b:
            exact_prefix += 1
        else:
            break
    return exact_prefix, ref, gen


def main() -> None:
    parser = argparse.ArgumentParser(description="Compile & train ex05 PRNG transformers.")
    parser.add_argument("--steps", type=int, default=500, help="Training steps for small GPT")
    parser.add_argument("--large-steps", type=int, default=400, help="Training steps for large GPT")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size")
    parser.add_argument("--lr", type=float, default=3e-3, help="Learning rate")
    parser.add_argument("--large", action="store_true", help="Also train the larger GPT preset")
    parser.add_argument("--skip-train", action="store_true", help="Load existing trained weights if present")
    parser.add_argument("--stats-n", type=int, default=1000, help="Number of uint32 outputs for stats suite")
    args = parser.parse_args()

    print("=" * 72)
    print("ex05: Compiled Xorshift32 Transformer vs. Trained GPT Baseline")
    print("=" * 72)

    # 1. Compile exact Xorshift32 transformer
    t0 = time.perf_counter()
    compiled = compile_xorshift_transformer()
    save_compiled(compiled, COMPILED_PATH)
    compile_ms = (time.perf_counter() - t0) * 1000.0
    c_stats = compiled.parameter_stats()
    print(
        f"\n[Compiled Hex] Saved to {COMPILED_PATH.name} in {compile_ms:.1f} ms | "
        f"total={c_stats['total_params']:,} params "
        f"(core={c_stats['core_params']:,}, core nonzero={c_stats['core_nonzero']:,})"
    )

    t0 = time.perf_counter()
    bit_compiled = compile_bit_xorshift_transformer()
    save_bit_compiled(bit_compiled, BIT_COMPILED_PATH)
    bit_ms = (time.perf_counter() - t0) * 1000.0
    b_stats = bit_compiled.parameter_stats()
    bit_prefix, _, _ = rollout_exact_steps(bit_compiled, seed=0xDEADBEEF, n_states=100)
    print(
        f"[Compiled Bit] Saved to {BIT_COMPILED_PATH.name} in {bit_ms:.1f} ms | "
        f"total={b_stats['total_params']:,} params "
        f"(core={b_stats['core_params']:,}, core nonzero={b_stats['core_nonzero']:,}) "
        f"| 100-step rollout: {bit_prefix}/100"
    )

    models: List[Tuple[str, object, Dict[str, int]]] = [
        ("Compiled Xorshift32", compiled, c_stats)
    ]

    # 2. Train (or load) small GPT
    if args.skip_train and SMALL_GPT_PATH.exists():
        small_gpt, small_meta = load_trained(SMALL_GPT_PATH)
        print(f"\n[Small GPT] Loaded {SMALL_GPT_PATH.name} (steps={int(small_meta.get('steps', 0))})")
    else:
        print(f"\n[Small GPT] Training standard Pre-LN GPT (d=72, L=4, H=8, ff=144) for {args.steps} steps...")
        small_gpt, small_meta = train_gpt(
            PRESETS["small"],
            steps=args.steps,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        save_trained(small_gpt, SMALL_GPT_PATH, meta=small_meta)
        print(f"[Small GPT] Saved to {SMALL_GPT_PATH.name} ({small_meta['train_seconds']:.1f}s)")
    models.append(("Trained GPT (small)", small_gpt, small_gpt.parameter_stats()))

    # 3. Optionally train (or load) large GPT
    if args.large or (args.skip_train and LARGE_GPT_PATH.exists()):
        if args.skip_train and LARGE_GPT_PATH.exists():
            large_gpt, large_meta = load_trained(LARGE_GPT_PATH)
            print(f"\n[Large GPT] Loaded {LARGE_GPT_PATH.name} (steps={int(large_meta.get('steps', 0))})")
        else:
            print(
                f"\n[Large GPT] Training larger Pre-LN GPT (d=128, L=4, H=8, ff=512) "
                f"for {args.large_steps} steps..."
            )
            large_gpt, large_meta = train_gpt(
                PRESETS["large"],
                steps=args.large_steps,
                batch_size=args.batch_size,
                lr=args.lr,
            )
            save_trained(large_gpt, LARGE_GPT_PATH, meta=large_meta)
            print(f"[Large GPT] Saved to {LARGE_GPT_PATH.name} ({large_meta['train_seconds']:.1f}s)")
        models.append(("Trained GPT (large)", large_gpt, large_gpt.parameter_stats()))

    # 4. Head-to-head evaluation on unseen seeds
    print("\n" + "-" * 72)
    print("Head-to-Head Evaluation (64 unseen seeds x 7 predicted states = 3,584 nibbles)")
    print("-" * 72)
    header = (
        f"{'Model':<22} | {'Params':>9} | {'Loss':>6} | {'NibAcc':>7} | "
        f"{'BitAcc':>7} | {'Exact32':>7} | {'Rollout':>9}"
    )
    print(header)
    print("-" * len(header))

    demo_seed = 0xDEADBEEF
    for name, mdl, pstats in models:
        ev = evaluate_model(mdl, n_sequences=64, n_states_per_seq=8, eval_seed=99991)
        prefix, _, _ = rollout_exact_steps(mdl, seed=demo_seed, n_states=100)
        print(
            f"{name:<22} | {pstats['total_params']:>9,} | {ev['loss']:>6.3f} | "
            f"{ev['nibble_acc'] * 100:>6.2f}% | {ev['bit_acc'] * 100:>6.2f}% | "
            f"{ev['exact_state_acc'] * 100:>6.2f}% | {prefix:>3d}/100"
        )

    # 5. Sample outputs side-by-side from seed 0xDEADBEEF
    print("\n" + "-" * 72)
    print(f"Autoregressive Rollout from Seed 0x{int_to_hex(demo_seed)} (first 5 outputs)")
    print("-" * 72)
    ref5 = xorshift32_sequence(demo_seed, 5)[1:]
    print(f"{'Reference xorshift32':<22}: " + " ".join(int_to_hex(x) for x in ref5))
    for name, mdl, _ in models:
        gen5 = mdl.generate_states(demo_seed, 5)[1:]
        print(f"{name:<22}: " + " ".join(int_to_hex(x) for x in gen5))

    # 6. Statistical randomness suite
    print("\n" + "-" * 72)
    print(f"Statistical Randomness Suite (N = {args.stats_n} generated uint32 states)")
    print("-" * 72)
    for name, mdl, _ in models:
        stream = mdl.generate_states(demo_seed, args.stats_n)[1:]
        report = run_stats_suite(stream)
        print()
        print(format_stats_report(name, report))


if __name__ == "__main__":
    main()

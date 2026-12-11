"""Interactive REPL for ex05: Compiled Xorshift32 Transformer vs. Trained GPT.

Commands:
    :seed <hex>      Set the 32-bit hex seed (default: deadbeef)
    :next [N]        Generate N next uint32 values (default: 5) with compiled transformer
    :compare [N]     Side-by-side rollout: reference vs. compiled vs. trained GPT
    :stats [N]       Run statistical randomness suite on N generated states (default: 500)
    :spec            Print architecture & parameter specs of loaded models
    :quit            Exit the REPL

Pressing Enter on a bare line steps the compiled transformer by 1 state.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

EX05_DIR = Path(__file__).resolve().parent
if str(EX05_DIR) not in sys.path:
    sys.path.insert(0, str(EX05_DIR))

from compiled_prng import (
    CompiledXorshiftTransformer,
    compile_xorshift_transformer,
    load_compiled,
    save_compiled,
)
from stats_suite import format_stats_report, run_stats_suite
from trained_gpt import TrainedPRNGGPT, load_trained
from xorshift import int_to_hex, parse_seed, xorshift32_sequence

COMPILED_PATH = EX05_DIR / "compiled_weights.pt"
SMALL_GPT_PATH = EX05_DIR / "trained_small.pt"
LARGE_GPT_PATH = EX05_DIR / "trained_large.pt"


def _load_models() -> tuple[
    CompiledXorshiftTransformer,
    Optional[TrainedPRNGGPT],
    Optional[TrainedPRNGGPT],
]:
    if COMPILED_PATH.exists():
        compiled = load_compiled(COMPILED_PATH)
    else:
        compiled = compile_xorshift_transformer()
        save_compiled(compiled, COMPILED_PATH)

    small_gpt = load_trained(SMALL_GPT_PATH)[0] if SMALL_GPT_PATH.exists() else None
    large_gpt = load_trained(LARGE_GPT_PATH)[0] if LARGE_GPT_PATH.exists() else None
    return compiled, small_gpt, large_gpt


def _print_spec(
    compiled: CompiledXorshiftTransformer,
    small_gpt: Optional[TrainedPRNGGPT],
    large_gpt: Optional[TrainedPRNGGPT],
) -> None:
    cs = compiled.parameter_stats()
    print("Compiled Xorshift32 Transformer:")
    print("  Vocab       : 16 hex nibbles ('0'..'f'), 8 tokens per uint32")
    print(
        f"  Shape       : d_model={compiled.d_model}, n_layers={compiled.n_layers}, "
        f"n_heads={compiled.n_heads}, d_ff={compiled.d_ff}, max_seq_len={compiled.max_seq_len}"
    )
    print("  Norm / Attn : No LayerNorm; causal 8-head MQA softmax attention + 4 ReLU FFNs")
    print(
        f"  Parameters  : {cs['total_params']:,} total "
        f"(core={cs['core_params']:,}, core nonzero={cs['core_nonzero']:,})"
    )
    for label, mdl in [("Trained GPT (small)", small_gpt), ("Trained GPT (large)", large_gpt)]:
        if mdl is None:
            print(f"{label}: not trained yet (run compile_and_train.py)")
        else:
            ps = mdl.parameter_stats()
            c = mdl.cfg
            print(f"{label}:")
            print(
                f"  Shape       : d_model={c.d_model}, n_layers={c.n_layers}, "
                f"n_heads={c.n_heads}, d_ff={c.d_ff}, max_seq_len={c.max_seq_len}"
            )
            print("  Norm / Attn : Pre-LN LayerNorm + GELU + causal softmax attention")
            print(f"  Parameters  : {ps['total_params']:,} total ({ps['nonzero_params']:,} nonzero)")


def main() -> None:
    compiled, small_gpt, large_gpt = _load_models()
    state = 0xDEADBEEF

    print("ex05: Compiled Xorshift32 Transformer REPL")
    print(f"Current seed/state: 0x{int_to_hex(state)}")
    print("Commands: :seed <hex>, :next [N], :compare [N], :stats [N], :spec, :quit")
    print("(Press Enter to step once, or type a hex seed directly)")

    while True:
        try:
            line = input("\nprng> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            nxt = compiled.generate_states(state, 1)[1]
            ref = xorshift32_sequence(state, 1)[1]
            match = "EXACT" if nxt == ref else "MISMATCH"
            print(f"0x{int_to_hex(state)} -> 0x{int_to_hex(nxt)} ({nxt:>10d}) [{match}]")
            state = nxt
            continue

        parts = line.split()
        cmd = parts[0].lower()

        if cmd in (":quit", ":q", "quit", "exit"):
            break
        elif cmd == ":spec":
            _print_spec(compiled, small_gpt, large_gpt)
        elif cmd == ":seed":
            if len(parts) < 2:
                print("Usage: :seed <hex>  (e.g. :seed deadbeef)")
                continue
            try:
                state = parse_seed(parts[1])
                print(f"Seed set to 0x{int_to_hex(state)}")
            except ValueError as exc:
                print(f"Invalid seed: {exc}")
        elif cmd == ":next":
            n = int(parts[1]) if len(parts) > 1 else 5
            seq = compiled.generate_states(state, n)[1:]
            refs = xorshift32_sequence(state, n)[1:]
            for idx, (g, r) in enumerate(zip(seq, refs), 1):
                tag = "OK" if g == r else f"DIFF(ref={int_to_hex(r)})"
                print(f"  [{idx:3d}] 0x{int_to_hex(g)}  ({g / (1 << 32):.6f})  {tag}")
            state = seq[-1]
        elif cmd == ":compare":
            n = int(parts[1]) if len(parts) > 1 else 5
            refs = xorshift32_sequence(state, n)[1:]
            comp = compiled.generate_states(state, n)[1:]
            print(f"Seed: 0x{int_to_hex(state)}")
            print(f"  {'Reference':<14}: " + " ".join(int_to_hex(x) for x in refs))
            print(f"  {'Compiled':<14}: " + " ".join(int_to_hex(x) for x in comp))
            if small_gpt is not None:
                sm = small_gpt.generate_states(state, n)[1:]
                print(f"  {'GPT (small)':<14}: " + " ".join(int_to_hex(x) for x in sm))
            if large_gpt is not None:
                lg = large_gpt.generate_states(state, n)[1:]
                print(f"  {'GPT (large)':<14}: " + " ".join(int_to_hex(x) for x in lg))
            if small_gpt is None and large_gpt is None:
                print("  (Run compile_and_train.py to compare against trained GPT weights)")
        elif cmd == ":stats":
            n = int(parts[1]) if len(parts) > 1 else 500
            stream = compiled.generate_states(state, n)[1:]
            print(format_stats_report(f"Compiled Xorshift32 (N={n})", run_stats_suite(stream)))
            if small_gpt is not None:
                print()
                s_stream = small_gpt.generate_states(state, n)[1:]
                print(format_stats_report(f"Trained GPT small (N={n})", run_stats_suite(s_stream)))
        else:
            # Allow typing a bare hex seed
            try:
                state = parse_seed(line)
                print(f"Seed set to 0x{int_to_hex(state)}")
            except ValueError:
                print("Unknown command. Try :seed <hex>, :next [N], :compare [N], :stats [N], :spec, :quit")


if __name__ == "__main__":
    main()

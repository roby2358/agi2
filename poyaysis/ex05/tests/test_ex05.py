"""Unit tests for ex05: Compiled Xorshift32 Transformer vs. Trained GPT."""

from __future__ import annotations

import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch

EX05_DIR = Path(__file__).resolve().parent.parent
if str(EX05_DIR) not in sys.path:
    sys.path.insert(0, str(EX05_DIR))

from bit_prng import (
    BitXorshiftTransformer,
    compile_bit_xorshift_transformer,
    load_bit_compiled,
    save_bit_compiled,
    states_to_bits,
)
from compiled_prng import (
    CompiledXorshiftTransformer,
    compile_xorshift_transformer,
    load_compiled,
    save_compiled,
)
from stats_suite import chi2_sf, run_stats_suite
from trained_gpt import (
    PRESETS,
    evaluate_model,
    load_trained,
    save_trained,
    train_gpt,
)
from xorshift import (
    MASK32,
    hex_to_tokens,
    int_to_hex,
    int_to_nibbles,
    nibbles_to_int,
    parse_seed,
    states_to_tokens,
    tokens_to_hex,
    tokens_to_states,
    xorshift32,
    xorshift32_sequence,
)


class TestXorshiftReference(unittest.TestCase):
    def test_known_values(self) -> None:
        # Marsaglia (2003) xorshift32(1):
        # 1 ^ (1 << 13) = 8193; 8193 ^ (8193 >> 17) = 8193; 8193 ^ (8193 << 5) = 270369
        self.assertEqual(xorshift32(1), 270369)
        self.assertEqual(xorshift32(270369), 67634689)
        self.assertEqual(xorshift32(0), 0)

    def test_nibble_roundtrip(self) -> None:
        for val in (1, 0x12345678, 0xDEADBEEF, 0x80000000, 0xFFFFFFFF):
            nibs = int_to_nibbles(val)
            self.assertEqual(len(nibs), 8)
            self.assertEqual(nibbles_to_int(nibs), val)
            self.assertEqual(tokens_to_hex(nibs), int_to_hex(val))
            self.assertEqual(hex_to_tokens(int_to_hex(val)), nibs)

    def test_parse_seed_rejects_zero(self) -> None:
        with self.assertRaises(ValueError):
            parse_seed(0)
        with self.assertRaises(ValueError):
            parse_seed("0x00000000")
        self.assertEqual(parse_seed("0xdead_beef"), 0xDEADBEEF)


class TestCompiledXorshiftTransformer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = compile_xorshift_transformer()

    def test_single_step_bit_exact_edge_and_random_seeds(self) -> None:
        rng = random.Random(2026)
        seeds = [
            1,
            2,
            0x0000000F,
            0x80000000,
            0xFFFFFFFF,
            0xDEADBEEF,
            0xCAFEBABE,
            0x55555555,
            0xAAAAAAAA,
        ] + [rng.randint(1, MASK32) for _ in range(40)]

        for seed in seeds:
            ref = xorshift32_sequence(seed, 3)
            got = self.model.generate_states(seed, 3)
            self.assertEqual(got, ref, f"Mismatch for seed 0x{seed:08x}")

    def test_full_sequence_teacher_forced_long_context(self) -> None:
        """Verify exactness across a full 8-state (64-token) single forward pass."""
        seq = xorshift32_sequence(0xDEADBEEF, 7)  # 8 states = 64 tokens
        tokens = states_to_tokens(seq)
        inp = torch.tensor([tokens[:-1]], dtype=torch.long)
        tgt = torch.tensor([tokens[1:]], dtype=torch.long)
        with torch.no_grad():
            logits = self.model(inp)
            preds = logits[0, 7:].argmax(dim=-1)
        self.assertTrue(torch.equal(preds, tgt[0, 7:]))

    def test_sliding_window_beyond_max_seq_len(self) -> None:
        """Verify sliding-window generation works accurately past max_seq_len."""
        small_ctx_model = compile_xorshift_transformer(max_seq_len=32)
        ref = xorshift32_sequence(0xCAFEBABE, 25)  # 26 states = 208 tokens >> 32
        got = small_ctx_model.generate_states(0xCAFEBABE, 25)
        self.assertEqual(got, ref)

    def test_save_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "compiled.pt"
            save_compiled(self.model, path)
            loaded = load_compiled(path)
            self.assertIsInstance(loaded, CompiledXorshiftTransformer)
            self.assertEqual(
                loaded.generate_states(0x1337C0DE, 5),
                xorshift32_sequence(0x1337C0DE, 5),
            )

    def test_evaluate_model_100_percent(self) -> None:
        ev = evaluate_model(self.model, n_sequences=16, n_states_per_seq=6, eval_seed=7)
        self.assertAlmostEqual(ev["nibble_acc"], 1.0, places=6)
        self.assertAlmostEqual(ev["bit_acc"], 1.0, places=6)
        self.assertAlmostEqual(ev["exact_state_acc"], 1.0, places=6)


class TestTrainedGPTAndStats(unittest.TestCase):
    def test_trained_gpt_smoke_and_save_load(self) -> None:
        model, meta = train_gpt(
            PRESETS["small"], steps=5, batch_size=8, lr=1e-3, seed=1, verbose=False
        )
        self.assertEqual(meta["steps"], 5.0)
        ev = evaluate_model(model, n_sequences=4, n_states_per_seq=4, eval_seed=2)
        self.assertGreater(ev["loss"], 0.0)
        out = model.generate_states(0xDEADBEEF, 2)
        self.assertEqual(len(out), 3)
        self.assertEqual(out[0], 0xDEADBEEF)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "gpt.pt"
            save_trained(model, path, meta=meta)
            loaded, loaded_meta = load_trained(path)
            self.assertEqual(loaded_meta["steps"], 5.0)
            self.assertEqual(loaded.generate_states(0xDEADBEEF, 2), out)

    def test_stats_suite_passes_compiled_xorshift(self) -> None:
        model = compile_xorshift_transformer()
        stream = model.generate_states(0xDEADBEEF, 500)[1:]
        report = run_stats_suite(stream)
        for name, res in report.items():
            self.assertTrue(res["pass"], f"Expected {name} to pass on Xorshift32: {res}")

    def test_stats_suite_fails_degenerate_stream(self) -> None:
        constant_stream = [0x12345678] * 200
        report = run_stats_suite(constant_stream)
        self.assertFalse(report["uniqueness"]["pass"])
        self.assertFalse(report["nibble_chi2"]["pass"])

    def test_chi2_sf_sanity(self) -> None:
        # For df=15, mean is 15; P(Chi2_15 >= 15) is ~0.4514
        p = chi2_sf(15.0, df=15)
        self.assertAlmostEqual(p, 0.4514, places=3)


class TestBitXorshiftTransformer(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = compile_bit_xorshift_transformer()

    def test_parameter_counts(self) -> None:
        stats = self.model.parameter_stats()
        self.assertEqual(stats["total_params"], 1792)
        self.assertEqual(stats["core_params"], 1024)
        self.assertEqual(stats["core_nonzero"], 132)

    def test_bit_exact_edge_and_random_seeds(self) -> None:
        rng = random.Random(2026)
        seeds = [
            1,
            2,
            0x0000000F,
            0x80000000,
            0xFFFFFFFF,
            0xDEADBEEF,
            0xCAFEBABE,
            0x55555555,
            0xAAAAAAAA,
        ] + [rng.randint(1, MASK32) for _ in range(40)]
        for seed in seeds:
            ref = xorshift32_sequence(seed, 3)
            got = self.model.generate_states(seed, 3)
            self.assertEqual(got, ref, f"Bit-level mismatch for seed 0x{seed:08x}")

    def test_full_64bit_single_forward_pass(self) -> None:
        seq = xorshift32_sequence(0xDEADBEEF, 1)  # 2 states = 64 bits
        bits = states_to_bits(seq)
        inp = torch.tensor([bits[:-1]], dtype=torch.long)
        tgt = torch.tensor([bits[1:]], dtype=torch.long)
        with torch.no_grad():
            logits = self.model(inp)
            preds = logits[0, 31:].argmax(dim=-1)
        self.assertTrue(torch.equal(preds, tgt[0, 31:]))

    def test_save_load_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bit.pt"
            save_bit_compiled(self.model, path)
            loaded = load_bit_compiled(path)
            self.assertIsInstance(loaded, BitXorshiftTransformer)
            self.assertEqual(
                loaded.generate_states(0x1337C0DE, 5),
                xorshift32_sequence(0x1337C0DE, 5),
            )

    def test_stats_suite_passes(self) -> None:
        stream = self.model.generate_states(0xDEADBEEF, 500)[1:]
        report = run_stats_suite(stream)
        for name, res in report.items():
            self.assertTrue(res["pass"], f"Expected {name} to pass on BitXorshiftTransformer: {res}")


if __name__ == "__main__":
    unittest.main()

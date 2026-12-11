"""Interactive REPL for the ex04 Looped CCG Transformer + FFN DB + MDL Markov.

Usage:
  /work/agi2/.venv-container/bin/python poyaysis/ex04/chat_ccg.py
  /work/agi2/.venv-container/bin/python poyaysis/ex04/chat_ccg.py "Starbuck, who reports to Ahab, knows Ishmael. Who reports to Ahab?"

REPL commands:
  /sample  Pre-fill the prompt with a rich CCG passage ready to edit or extend
  /spec    Print architecture, parameter, and Markov chain specifications
  /db      Show stored (term0, relation, term1) triples in AssociativeMemoryFFN
  /vocab   Show declared lexicon entries from lexicon.ccg
  /reset   Clear AssociativeMemoryFFN and Markov state
  /exit    Exit
"""

from __future__ import annotations

import argparse
import random
import re
import sys
from pathlib import Path

try:
    import termios
    import tty
except ImportError:  # pragma: no cover
    termios = None
    tty = None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from ccg_transformer import CCGTransformer, D_MODEL, OutOfGrammarError
from compile_ccg import DEFAULT_WEIGHTS
from markov import Markov, tokenize_text

SAMPLE_PASSAGE = (
    "Ahab is Captain. "
    "Pequod is a ship. "
    "A ship is a boat. "
    "Pequod is in Nantucket. "
    "Ahab is on the Pequod. "
    "Ahab has a ship. "
    "The brave first mate Starbuck, who reports directly to Ahab, knows Ishmael. "
    "Starbuck is first mate. "
    "Stubb and Flask report to Ahab. "
    "Ishmael reports to Starbuck. "
    "Queequeg, who knows Starbuck, is on the Pequod. "
    "Queequeg is a harpooneer. "
    "Tashtego and Daggoo are on the Pequod. "
    "Ishmael sails Pequod. "
    "Ahab saw whale. "
    "Starbuck is commanded by Ahab. "
    "Nantucket is followed by Pequod. "
    "Queequeg is met by Ishmael. "
    "Stubb does not report to Starbuck. "
    "Ishmael never knows Fedallah. "
)


def read_line_with_prefill(prompt: str, prefill: str = "") -> str:
    """Read a line from stdin, pre-filling an editable buffer when possible."""
    if not prefill:
        return input(prompt)
    if not sys.stdin.isatty() or termios is None or tty is None:
        print(f"{prompt}{prefill}", end="", flush=True)
        return prefill + input()

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    buf = list(prefill)
    sys.stdout.write(f"{prompt}{prefill}")
    sys.stdout.flush()
    try:
        tty.setraw(fd)
        while True:
            ch = sys.stdin.read(1)
            if ch in ("\r", "\n"):
                sys.stdout.write("\r\n")
                sys.stdout.flush()
                return "".join(buf)
            if ch == "\x03":
                sys.stdout.write("^C\r\n")
                sys.stdout.flush()
                raise KeyboardInterrupt
            if ch == "\x04":
                if not buf:
                    sys.stdout.write("\r\n")
                    sys.stdout.flush()
                    raise EOFError
            elif ch in ("\x7f", "\x08"):
                if buf:
                    buf.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
            elif ch == "\x15":
                if buf:
                    sys.stdout.write("\b \b" * len(buf))
                    sys.stdout.flush()
                    buf.clear()
            elif ch == "\x1b":
                nxt = sys.stdin.read(1)
                if nxt == "[":
                    while True:
                        c = sys.stdin.read(1)
                        if c.isalpha() or c == "~":
                            break
            elif ch >= " ":
                buf.append(ch)
                sys.stdout.write(ch)
                sys.stdout.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.?;])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def process_turn(
    engine: CCGTransformer,
    chain: Markov | None,
    text: str,
    rng: random.Random | None = None,
) -> list[str]:
    """Process one user turn: fold facts, answer questions, or fall back to Markov.

    Uses the compiled `engine.markov` (`MarkovFFN`) when populated from `ccg_weights.pt`,
    falling back to an optional sidecar `Markov` instance when `engine.markov` is empty.
    """
    active_rng = rng if rng is not None else random.Random(17)
    outputs: list[str] = []
    sentences = split_sentences(text)

    def _verbalize(t0: str, rel: str, t1: str) -> str:
        if engine.markov.num_transitions > 0:
            return engine.markov.verbalize_triple(t0, rel, t1, engine.lexicon.bpe, rng=active_rng)
        if chain is not None:
            return chain.verbalize_triple(t0, rel, t1, rng=active_rng)
        return f"{t0} {rel} {t1}."

    def _fallback(prompt_str: str) -> str:
        if engine.markov.num_transitions > 0:
            return engine.markov.fallback_reply(
                prompt_str,
                engine.lexicon.bpe,
                max_tokens=16,
                rng=active_rng,
                semantic=engine.semantic,
            )
        if chain is not None:
            toks = [t for grp in tokenize_text(prompt_str) for t in grp]
            return chain.fallback_reply(toks, max_tokens=14, rng=active_rng)
        return ""

    for sent in sentences:
        is_question = sent.endswith("?") or sent.split()[0] in (
            "Does",
            "Is",
            "Do",
            "Who",
            "What",
            "How",
        )
        if is_question:
            try:
                res = engine.ask(sent, semantic_fallback=True, min_sim=0.65)
                tag = f"[semantic match, sim={res.similarity:.2f}] " if res.semantic_match else ""
                if res.kind == "yes_no":
                    if res.answer and res.triples:
                        t0, rel, t1 = res.triples[0]
                        outputs.append(f"{tag}Yes. {_verbalize(t0, rel, t1)}")
                    else:
                        outputs.append("No.")
                else:
                    if not res.triples:
                        outputs.append("Unknown.")
                    else:
                        rendered = [_verbalize(t0, rel, t1) for t0, rel, t1 in res.triples]
                        outputs.append(tag + " ".join(rendered))
            except OutOfGrammarError:
                fb = _fallback(sent)
                outputs.append(f"[markov fallback] {fb}" if fb else "[markov fallback] (empty)")
        else:
            try:
                before = set(engine.list_triples_readable())
                engine.read(sent)
                after = set(engine.list_triples_readable())
                if chain is not None:
                    chain.add_text(sent)
                added = sorted(after - before)
                if added:
                    formatted = ", ".join(f"({t0}, {r}, {t1})" for t0, r, t1 in added)
                    outputs.append(f"[stored] {formatted}")
                else:
                    extracted = engine.extract_triples(sent)
                    if any(tr.negated for tr in extracted):
                        outputs.append("[negated — not stored]")
                    elif extracted:
                        outputs.append("[already stored]")
                    else:
                        fb = _fallback(sent)
                        outputs.append(
                            f"[markov fallback] {fb}" if fb else "[noted in markov]"
                        )
            except OutOfGrammarError:
                if chain is not None:
                    chain.add_text(sent)
                fb = _fallback(sent)
                outputs.append(f"[markov fallback] {fb}" if fb else "[noted in markov]")

    return outputs


def print_spec(engine: CCGTransformer, chain: Markov | None) -> None:
    total_params = sum(p.numel() for p in engine.parameters())
    mem_params = sum(p.numel() for p in engine.memory.parameters())
    active_slots = len(engine.memory.list_triples())
    print("ex04 Looped CCG Transformer + FFN Associative DB + Compiled MDL Markov:")
    print(f"  Lexicon          : lexicon.ccg ({len(engine.lexicon.entries_by_surface)} entries, {len(engine.lexicon.relations)} relations)")
    print(f"  Tokenizer        : tokenizer.json (frozen BPE, vocab={engine.lexicon.vocab_size})")
    print(f"  Residual dim     : {D_MODEL} (98 cat + 24 feat + 72 bipolar semantic IDs)")
    print(f"  Looped CCGBlock  : max_steps={engine.max_steps} (>, <, >B, rel clauses, coordination)")
    print(f"  AssociativeMemory: W_down @ ReLU(W_up @ x + b), slots={active_slots}/{engine.memory.max_slots} ({mem_params} params)")
    print(f"  Total params     : {total_params}")
    print(f"  Compiled Markov  : MarkovFFN max_n={engine.markov.max_n}, transitions={engine.markov.num_transitions}")
    print(f"  Semantic bank    : PPMI+SVD ({engine.semantic.vocab_size}x{engine.semantic.dim}, populated={engine.semantic.is_populated})")


def print_vocab(engine: CCGTransformer) -> None:
    print("Declared entries in lexicon.ccg (plus open-vocabulary BPE nouns):")
    for surface, entry in sorted(engine.lexicon.entries_by_surface.items()):
        print(f"  {surface:<12} {str(entry.category):<16} lemma={entry.lemma}")


def print_db(engine: CCGTransformer) -> None:
    triples = engine.list_triples_readable()
    if not triples:
        print("(AssociativeMemoryFFN is empty)")
        return
    for t0, rel, t1 in triples:
        print(f"  ({t0}, {rel}, {t1})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive REPL for ex04 CCG Transformer.")
    parser.add_argument(
        "--weights",
        type=Path,
        default=DEFAULT_WEIGHTS,
        help=f"Pre-compiled CCGTransformer weights file (default: {DEFAULT_WEIGHTS})",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="Optional one-shot prompt to evaluate instead of entering interactive mode.",
    )
    args = parser.parse_args()

    if not args.weights.exists():
        raise SystemExit(
            f"Compiled weights not found at {args.weights}.\n"
            f"Run: python {HERE / 'compile_ccg.py'} (or `just compile-ccg` from poyaysis/)"
        )

    engine = CCGTransformer.from_weights(args.weights)
    chain = None if engine.markov.num_transitions > 0 else Markov(max_n=3, rng=random.Random(17))

    if args.prompt:
        text = " ".join(args.prompt)
        for line in process_turn(engine, chain, text):
            print(line)
        return

    print(
        f"ex04 Looped CCG Transformer + FFN DB + Compiled MDL Markov "
        f"(loaded {args.weights.name}, {engine.markov.num_transitions} Markov transitions)"
    )
    print("Type facts + questions (e.g. 'Starbuck, who reports to Ahab, knows Ishmael. Who reports to Ahab?')")
    print("Commands: /sample, /spec, /db, /vocab, /neighbors <word>, /sim <w1> <w2>, /reset, /exit\n")

    prefill = ""
    while True:
        try:
            line = read_line_with_prefill("> ", prefill=prefill).strip()
            prefill = ""
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not line:
            continue
        if line == "/exit":
            break
        if line == "/sample":
            prefill = SAMPLE_PASSAGE
            continue
        if line == "/spec":
            print_spec(engine, chain)
            continue
        if line == "/db":
            print_db(engine)
            continue
        if line == "/vocab":
            print_vocab(engine)
            continue
        if line.startswith("/neighbors "):
            word = line.split(None, 1)[1].strip()
            try:
                tid = engine.lexicon.encode_single_token(word)
                nbrs = engine.semantic.nearest(tid, k=8)
                formatted = ", ".join(
                    f"{engine.lexicon.decode_token_id(i)} ({s:.3f})" for i, s in nbrs
                )
                print(f"  {word} -> {formatted}" if formatted else f"  No semantic vector for {word!r}")
            except ValueError as err:
                print(f"  {err}")
            continue
        if line.startswith("/sim "):
            parts = line.split()
            if len(parts) == 3:
                try:
                    id1 = engine.lexicon.encode_single_token(parts[1])
                    id2 = engine.lexicon.encode_single_token(parts[2])
                    print(f"  sim({parts[1]}, {parts[2]}) = {engine.semantic.similarity(id1, id2):.3f}")
                except ValueError as err:
                    print(f"  {err}")
            else:
                print("  Usage: /sim <word1> <word2>")
            continue
        if line == "/reset":
            engine.memory.reset_memory()
            chain = Markov(max_n=3, rng=random.Random(17))
            print("Memory and Markov chain cleared.")
            continue

        for out in process_turn(engine, chain, line):
            print(out)


if __name__ == "__main__":
    main()

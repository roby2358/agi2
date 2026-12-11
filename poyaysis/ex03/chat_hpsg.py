"""Interactive prompt for the TDL-compiled HPSGTransformer.

Enter either:
  - Facts and a question in one prompt (evaluated fresh):
      Starbuck reports directly to Ahab. Who is above Starbuck?
  - Facts alone (accumulated into session memory), then questions on later lines:
      The brave first mate Starbuck always reports directly to Captain Ahab.
      Who was Starbuck commanded by?

Commands:
  :sample  Pre-fill the prompt with the sample passage so you can append a question
  :spec    Show the specification of the compiled HPSGTransformer
  :vocab   Show words defined in reporting.tdl
  :memory  Show facts currently compiled into session memory
  :reset   Clear session memory
  :quit    Exit
"""

from __future__ import annotations

import sys

try:
    import termios
    import tty
except ImportError:  # pragma: no cover
    termios = None  # type: ignore[assignment]
    tty = None  # type: ignore[assignment]

import torch

from tdl_hpsg import HPSGTransformer, build_scenarios

SAMPLE_PASSAGE = build_scenarios()[0]


def read_prompt(prompt: str, prefill: str = "") -> str:
    if not prefill:
        return input(prompt)
    if not sys.stdin.isatty() or termios is None or tty is None:
        print(f"{prompt}{prefill}", end="", flush=True)
        return prefill + input()

    # Python in this environment links against libedit, which ignores
    # readline.insert_text(). Use a minimal raw-mode line editor for prefill.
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
            if ch == "\x03":  # Ctrl-C
                sys.stdout.write("^C\r\n")
                sys.stdout.flush()
                raise KeyboardInterrupt
            if ch == "\x04":  # Ctrl-D
                if not buf:
                    sys.stdout.write("\r\n")
                    sys.stdout.flush()
                    raise EOFError
            elif ch in ("\x7f", "\x08"):  # Backspace
                if buf:
                    buf.pop()
                    sys.stdout.write("\b \b")
                    sys.stdout.flush()
            elif ch == "\x15":  # Ctrl-U: clear line
                if buf:
                    sys.stdout.write("\b \b" * len(buf))
                    sys.stdout.flush()
                    buf.clear()
            elif ch == "\x1b":  # Consume escape sequence (e.g. arrow keys)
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


def format_answer(result: dict[str, object]) -> str:
    if result["kind"] == "polar":
        return "yes" if result["answer"] else "no"
    answers = result["answers"]
    assert isinstance(answers, list)
    return ", ".join(answers) if answers else "unknown"


def decode_memory(engine: HPSGTransformer) -> list[str]:
    """Decode active (relation, arg1, arg2) entries stored in engine.memory.weight."""
    g = engine.grammar
    w = engine.memory.weight.view(engine.num_preds, engine.num_entities, engine.num_preds, engine.num_entities)
    facts = []
    for p_idx, pred in enumerate(g.pred_leaves):
        edges = torch.nonzero(w[p_idx, :, p_idx, :] > 0.5, as_tuple=False)
        for arg2_idx, arg1_idx in edges.tolist():
            facts.append(f"{pred}({g.entities[arg1_idx]}, {g.entities[arg2_idx]})")
    return facts


def print_spec(engine: HPSGTransformer) -> None:
    g = engine.grammar
    total_params = sum(p.numel() for p in engine.parameters())
    nonzero_base = sum(
        int((p != 0).sum().item())
        for name, p in engine.named_parameters()
        if name != "memory.weight"
    )
    nonzero_mem = int((engine.memory.weight != 0).sum().item())
    vocab_size = engine.embedding.num_embeddings

    print("HPSGTransformer Specification")
    print(f"  Grammar         : reporting.tdl ({len(g.types)} types, {len(g.lexicon)} lexicon entries)")
    print(f"  Relations ({engine.num_preds})   : {', '.join(g.pred_leaves)}")
    print(f"  Entities ({engine.num_entities})   : {', '.join(g.entities)}")
    print(f"  Tokenizer       : tokenizer.json (frozen BPE, vocab={vocab_size})")
    print(f"  Construction    : deterministic TDL -> PyTorch compiler (0 training steps, no SGD)")
    print(f"  Embedding       : nn.Embedding({vocab_size}, {engine.embed_dim})")
    print(
        f"    banks         : CAT({engine.num_cats}) | ENTITY({engine.num_entities}) | "
        f"PRED({engine.num_preds}) | ROLE_INV(1) | TRANS(1) | POL_NEG(1) | SF_QUES(1) | CLAUSE_END(1)"
    )
    print("  Attention       : 1 stick-breaking HPSG type-unification layer (Tan et al., 2025; 8 heads)")
    print("    scoping       : implicit CLAUSE_END stick barrier (no positional embeddings or clause masks)")
    print("    heads         : SUBJ(left), COMP(right), WH(left), NEG(bidir), DIRECT(bidir),")
    print("                    BE(left), BY(right), QUES(bidir)")
    print("  Unification MLP : ReLU gates for passive XOR, wh filler-gap, role swap,")
    print("                    negation suppression, and transitivity (trans & ~directly)")
    print(f"  Fact Memory FFN : nn.Linear({engine.mem_dim}, {engine.mem_dim}, bias=False)  [PRED (x) ENTITY]")
    print(f"    traversal     : 1 hop (direct/intrans) or up to {engine.num_entities - 1} recurrent hops (transitive)")
    print(f"  Parameters      : {total_params:,} total ({nonzero_base:,} nonzero base, {nonzero_mem} active memory edges)")


def print_vocab(engine: HPSGTransformer) -> None:
    g = engine.grammar
    groups: dict[str, list[str]] = {}
    for stem, feats in g.lexicon.items():
        head = str(feats["HEAD"])
        groups.setdefault(head, []).append(stem)
    print("Supported words from reporting.tdl:")
    for head in sorted(groups):
        print(f"  {head:12s}: {', '.join(groups[head])}")


@torch.inference_mode()
def handle_line(engine: HPSGTransformer, line: str) -> str:
    ids = engine.tokenize(line)
    state = engine.encode(ids)
    n_facts = int(state["is_fact"].sum().item())
    n_queries = int(state["is_query"].sum().item())
    n_neg = int(state["has_neg"].sum().item())
    has_session = bool(engine.memory.weight.abs().sum().item() > 0)

    if n_queries > 1:
        raise ValueError("Please ask one question per prompt.")

    if n_queries == 1 and not has_session:
        # Stateless one-shot prompt: compile any facts in this line into a fresh memory.
        saved = engine.memory.weight.clone()
        try:
            engine.memory.weight.copy_(engine.compile_facts(line))
            return format_answer(engine(ids))
        finally:
            engine.memory.weight.copy_(saved)

    if n_queries == 0:
        # Facts-only line: fold into persistent session memory.
        delta = engine.compile_facts(line)
        engine.memory.weight.copy_((engine.memory.weight + delta).clamp_max(1))
        total = int((engine.memory.weight > 0.5).sum().item())
        if n_facts == 0 and n_neg > 0:
            return f"(negated statement ignored; session memory has {total} fact(s))"
        if n_facts == 0:
            return "(no declarative fact detected — end statements with '.' and questions with '?')"
        return f"(compiled {n_facts} fact(s); session memory has {total} fact(s))"

    # Session memory is active and the line has a question (and possibly new facts).
    if n_facts > 0:
        delta = engine.compile_facts(line)
        engine.memory.weight.copy_((engine.memory.weight + delta).clamp_max(1))
    return format_answer(engine(ids))


def main() -> None:
    torch.set_num_threads(1)
    engine = HPSGTransformer().eval()

    # Optional single-prompt CLI mode: python chat_hpsg.py "Starbuck reports to Ahab. Who is above Starbuck?"
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
        print(handle_line(engine, prompt))
        return

    print("HPSG Transformer (compiled from reporting.tdl)")
    print("Type facts + a question (e.g. 'Starbuck reports to Ahab. Who is above Starbuck?')")
    print("Commands: :sample, :spec, :vocab, :memory, :reset, :quit\n")

    prefill = ""
    while True:
        try:
            line = read_prompt("> ", prefill).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        prefill = ""
        if not line:
            continue
        if line in (":quit", ":q", "quit", "exit"):
            break
        if line == ":sample":
            prefill = SAMPLE_PASSAGE + " "
            continue
        if line == ":spec":
            print_spec(engine)
            continue
        if line == ":vocab":
            print_vocab(engine)
            continue
        if line == ":memory":
            facts = decode_memory(engine)
            print("  " + ("\n  ".join(facts) if facts else "(empty)"))
            continue
        if line == ":reset":
            engine.memory.weight.zero_()
            print("(memory cleared)")
            continue
        try:
            print(handle_line(engine, line))
        except ValueError as err:
            print(f"Error: {err}")
            print("Tip: type :vocab to see supported words, and end sentences with '.' or '?'.")


if __name__ == "__main__":
    main()

"""Compare matched ex97 draws and check the lexical readout exhaustively."""

import json
import numpy as np
from lexical import draw, language, load_head, tokenizer
from corpus import BUILD, ROOT, START, V, decode, encode, split, words
from evaluate import PROMPTS, Style
from model import T, generate, load


def check(head, legal):
    prefixes = list(legal)
    span = len(head.attention)
    worst = 0
    wrong = 0
    for start in range(0, len(prefixes), 128):
        batch = prefixes[start : start + 128]
        recent = np.array(
            [list(reversed(p)) + [START] * (span - len(p)) for p in batch]
        )
        states = head.detect(recent)
        states[np.arange(len(batch)), start + np.arange(len(batch))] -= 1
        worst = max(worst, float(np.abs(states).max()))
        mask = head.mask(recent)
        for row, prefix in zip(mask, batch):
            wrong += len(set(np.flatnonzero(row)) ^ legal[prefix])
    return dict(
        states=len(prefixes),
        decisions=V * len(prefixes),
        errors=wrong,
        max_state_error=worst,
    )


def main():
    tok = tokenizer()
    head = load_head(tok)
    seqs, legal = language(tok)
    results = dict(words=len(seqs), **check(head, legal))
    print(results, flush=True)
    if results["errors"]:
        raise AssertionError("reference mismatch")
    train, held = split()
    style = Style(train)
    model = load("loop")
    results["held_unavailable"] = sum(
        w not in style.lexicon for poem in held for w in words(poem)
    )
    for name in ["original", "lexical"]:
        samples = []
        for i, text in enumerate(PROMPTS * 4):
            prompt = encode(tok, text)
            rng = np.random.default_rng(9700 + i)
            if name == "original":
                ids = generate(prompt, model, rng, T, True)
            else:
                ids = draw(prompt, model, head, rng, T)
                assert all(
                    w in style.lexicon for w in words(decode(tok, ids[len(prompt) :]))
                )
            samples.append(decode(tok, ids))
        (BUILD / (name + ".txt")).write_text("\n\n---\n\n".join(samples) + "\n")
        complete = ["\n".join(s.split("\n")[1:-1]) for s in samples]
        results[name] = style.report(complete)
        print(name, results[name], flush=True)
    (ROOT / "lexical_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

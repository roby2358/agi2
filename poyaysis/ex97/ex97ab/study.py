"""Compile all three value maps from observed first-pass pools and successors."""

import json
from pathlib import Path

import numpy as np

from compile_model import chunks, readout, statistics
from corpus import SPECIAL, V, decode, encode, split
from evaluate import Style, evaluation_batches
from lexical import draw, load_head, tokenizer
from model import (
    distribution,
    HEAD_WIDTH,
    WINDOW,
    load,
    norm,
    relation_maps,
    relation_queries,
)
from persistence import OPENINGS, score


def sufficient_statistics(seqs, model):
    """One row per transition, even where input chunks overlap."""
    hidden = norm(model["embed"])
    width = hidden.shape[-1]
    columns = (1 + len(model["values"])) * width
    gram = np.zeros((columns, columns))
    cross = np.zeros((columns, width))
    count = 0
    for ids, y, valid in chunks(seqs, WINDOW, WINDOW // 2):
        x = hidden[ids]
        maps = relation_maps(ids, model, relation_queries(ids, model))
        pools = np.concatenate([x] + [a @ x for a in maps], axis=-1)
        design = pools[valid].astype(float)
        gram += design.T @ design
        cross += design.T @ hidden[y[valid]]
        count += len(design)
    assert count == sum(len(seq) - 1 for seq in seqs)
    return gram, cross, count


def energy(op, gram):
    return float(np.sum(op * (gram @ op)))


def factor(op, gram, reference, width):
    """Best rank-width Frobenius approximation, then match write energy."""
    u, s, vh = np.linalg.svd(op, full_matrices=False)
    value = u[:, :width] * s[:width]
    out = vh[:width]
    new = energy(value @ out, gram)
    if new <= 0:
        raise ValueError("No signal in this head")
    gain = np.sqrt(energy(reference, gram) / new)
    value *= gain
    return (
        value,
        out,
        {
            "gain": float(gain),
            "retained_squared_norm": float(s[:width] @ s[:width] / (s @ s)),
            "energy_ratio": energy(value @ out, gram) / energy(reference, gram),
        },
    )


def compile_writes(model, gram, cross):
    # The nuisance predictor is the current token, on the residual path.
    fit = np.linalg.solve(gram + 10 * np.eye(len(gram)), cross)
    d = fit.shape[-1]
    values, outputs, diagnostics = [], [], []
    for i, reference in enumerate(model["values"] @ model["out"], start=1):
        rows = slice(i * d, (i + 1) * d)
        value, out, info = factor(fit[rows], gram[rows, rows], reference, HEAD_WIDTH)
        values.append(value)
        outputs.append(out)
        diagnostics.append(info)
    return (
        dict(model, values=np.array(values, "f"), out=np.array(outputs, "f")),
        diagnostics,
    )


def recompile_readout(seqs, arm, lift):
    # Mirror compile_model.compile_head, which attaches topics after readout.
    bare = {k: v for k, v in arm.items() if k not in ("topics", "salience")}
    return dict(arm, read=readout(seqs, bare, lift))


def paired_draws(train, tok, baseline, treatment):
    lexical = load_head(tok)
    style = Style(train)
    anchors = [style.content(text) for text in OPENINGS]
    samples = []
    for seed in range(97300, 97303):
        for j, prompt in enumerate(OPENINGS):
            row = dict(prompt=prompt, seed=seed, draws={}, margins={})
            for name, arm in (("baseline", baseline), ("treatment", treatment)):
                ids = draw(
                    encode(tok, prompt), arm, lexical, np.random.default_rng(seed), 96
                )
                poem = decode(tok, ids)
                row["draws"][name] = poem
                row["margins"][name] = score(style, anchors, j, poem)
            samples.append(row)
        print("Paired draws", seed, flush=True)
    return samples


def summarize(samples):
    eligible = [r for r in samples if None not in r["margins"].values()]
    baseline, treatment = np.array(
        [[r["margins"][name] for r in eligible] for name in ("baseline", "treatment")]
    )
    delta = treatment - baseline
    by_prompt = {
        p: float(np.mean([d for d, r in zip(delta, eligible) if r["prompt"] == p]))
        for p in OPENINGS
        if any(r["prompt"] == p for r in eligible)
    }
    rng = np.random.default_rng(97028)
    groups = [
        np.array([d for d, r in zip(delta, eligible) if r["prompt"] == p])
        for p in by_prompt
    ]
    idx = rng.integers(len(groups), size=(10000, len(groups)))
    boot = np.array([g.sum() for g in groups])[idx].sum(1) / np.array(
        [len(g) for g in groups]
    )[idx].sum(1)
    return dict(
        paired=len(delta),
        wins=int((delta > 0).sum()),
        margins=dict(
            baseline=float(baseline.mean()), treatment=float(treatment.mean())
        ),
        difference=float(delta.mean()),
        prompt_bootstrap=np.quantile(boot, [0.025, 0.975]).tolist(),
        prompt_changes=by_prompt,
    )


def held_scores(test, model, tok):
    """As evaluate.bits, with a post hoc split by BPE word position."""
    boundary = np.array(
        [i < len(SPECIAL) or tok.id_to_token(i).endswith("</w>") for i in range(V)]
    )
    totals = np.zeros(3)
    counts = np.zeros(3, dtype=int)
    for ids, y, valid, active in evaluation_batches(test, model):
        probs, _ = distribution(ids, active, True, False)
        prob = np.take_along_axis(probs, y[..., None], axis=-1)[..., 0]
        losses = -np.log2(prob[valid].astype(float))
        group = np.where(y < len(SPECIAL), 0, np.where(boundary[ids], 1, 2))[valid]
        totals += np.bincount(group, weights=losses, minlength=3)
        counts += np.bincount(group, minlength=3)
    return dict(
        mean=float(totals.sum() / counts.sum()),
        **{
            name: dict(count=int(n), bits=float(total / n))
            for name, n, total in zip(
                ("marks", "word_starts", "internal"), counts, totals
            )
        },
    )


def main():
    train, held = split()
    tok = tokenizer()
    seqs = [np.asarray(encode(tok, p)) for p in train]
    test = [np.asarray(encode(tok, p)) for p in held]
    baseline = load("loop")
    gram, cross, count = sufficient_statistics(seqs, baseline)
    frozen, diagnostics = compile_writes(baseline, gram, cross)
    print("Compiled", count, diagnostics, flush=True)
    _, lift, _ = statistics(seqs)
    treatment = recompile_readout(seqs, frozen, lift)
    n = sum(len(seq) - 1 for seq in test)
    by_position = {
        name: held_scores(test, arm, tok)
        for name, arm in dict(
            baseline=baseline, frozen=frozen, treatment=treatment
        ).items()
    }
    held_bits = {name: item["mean"] for name, item in by_position.items()}
    print("Held", n, by_position, flush=True)
    samples = paired_draws(train, tok, baseline, treatment)
    summary = summarize(samples)
    print(summary, flush=True)
    result = dict(
        train_count=count,
        held_count=n,
        heads=diagnostics,
        held_bits=held_bits,
        **summary,
        samples=samples,
        by_position=by_position,
    )
    Path(__file__).with_name("results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

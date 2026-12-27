"""Hold token history fixed and isolate what the second pass retrieves."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import model as core
from compile_model import readout, statistics
from corpus import encode, split
from evaluate import bits
from lexical import tokenizer, draw, load_head
from persistence import OPENINGS, TokenProfiles
from corpus import decode


def address_probe(tok, model):
    # Hold positions, final suffix and its embedding fixed. Compare the
    # actual score between two positions before positional and theme biases.
    prefixes = ("the sea", "the sun")
    suffix = " and the wind and the rain"
    prompts = [p + suffix for p in prefixes]
    ids = np.array([encode(tok, prompt) for prompt in prompts])
    assert np.array_equal(ids[0, -4:], ids[1, -4:])
    x = core.input_state(ids, model, core.token_context(ids, model))
    q = core.relation_queries(ids, model)
    maps = core.relation_maps(ids, model, q)
    z = core.write_pass(x, maps, model)
    np.testing.assert_array_equal(x[0, -2:], x[1, -2:])
    np.testing.assert_array_equal(q[:, 0, -1], q[:, 1, -1])
    qs, ql, ks, kl = core.contextual_addresses(z, model)
    result = dict(prompts=prompts, ids=ids.tolist())
    for name, a, b in (("short", qs, ks), ("long", ql, kl)):
        query, key = a[:, -1], b[:, -2]
        result[name] = dict(
            query_change=float(np.linalg.norm(query[0] - query[1])),
            key_change=float(np.linalg.norm(key[0] - key[1])),
            scores=(np.sum(query * key, axis=1) / np.sqrt(core.HEAD_WIDTH)).tolist(),
        )
    return result


def fixed(ids, model, state):
    return core.relation_maps(ids, model, core.relation_queries(ids, model))


def before_write(ids, model, state):
    x = core.input_state(ids, model, core.token_context(ids, model))
    qs, ql, ks, kl = core.contextual_addresses(x, model)
    return core.addressed_maps(ids, (qs, ql), (ks, kl))


def paired(tok, control, model, intervention):
    profiles = TokenProfiles(split()[0], tok)
    head = load_head(tok)

    def samples(m):
        for seed in range(97300, 97303):
            for j, prompt in enumerate(OPENINGS):
                ids = encode(tok, prompt)
                full = draw(ids, m, head, np.random.default_rng(seed), 96)
                yield decode(tok, full), profiles.margin(full[len(ids) :], j)

    with intervention:
        old = list(samples(control))
    new = list(samples(model))
    margins = np.array(
        [
            (a, b)
            for (_, a), (_, b) in zip(old, new, strict=True)
            if a is not None and b is not None
        ]
    )
    delta = margins[:, 1] - margins[:, 0]
    return dict(
        pairs=len(old),
        identical=sum(a[0] == b[0] for a, b in zip(old, new, strict=True)),
        scored=len(delta),
        fixed_mean=float(margins[:, 0].mean()),
        contextual_mean=float(margins[:, 1].mean()),
        wins=int(sum(delta > 0)),
        losses=int(sum(delta < 0)),
        ties=int(sum(delta == 0)),
    )


def main():
    tok = tokenizer()
    model = core.load("loop")
    model.pop("bridge_ptr", None)
    model.pop("transition", None)
    train, held = [[np.asarray(encode(tok, p)) for p in seqs] for seqs in split()]
    n = sum(len(s) - 1 for s in held)
    probe = address_probe(tok, model)
    print(probe, flush=True)

    def loss(m):
        return float(bits(held, m, True) / n)

    # Compile the control readout against the unchanged first-pass maps.
    with patch.object(core, "second_maps", fixed):
        control = dict(model, read=readout(train, model, statistics(train)[1]))
        old = loss(control)
        fixed_new = loss(model)
    with patch.object(core, "second_maps", before_write):
        no_writes = loss(model)
    result = dict(
        probe=probe,
        targets=n,
        fixed=old,
        fixed_new_decoder=fixed_new,
        projected_before_write=no_writes,
        contextual_old_decoder=loss(control),
        contextual=loss(model),
        paired=paired(tok, control, model, patch.object(core, "second_maps", fixed)),
    )
    print(result, flush=True)
    Path(__file__).with_name("address_results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()

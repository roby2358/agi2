"""Decompose error on the exact incoming state history."""

import numpy as np
from core import (
    CACHE,
    EMPTY,
    assessment,
    calibration,
    capture,
    draw,
    first,
    generate,
    replay,
    rollout,
    sample,
    save,
    split_error,
    tv,
)


def strata(data, errors, noise):
    ref = data["ref"]
    agree = ref.argmax(-1) == data["full"].argmax(-1)
    same = sample(ref, noise) == sample(data["full"], noise)
    out = {}
    for label, mask in [
        ("agree", agree),
        ("differ", ~agree),
        ("first_top", first(~agree)),
        ("first_sample", first(~same)),
    ]:
        out[label] = dict(
            n=int(mask.sum()),
            tv=float(tv(ref, data["full"])[mask].mean()),
            **{
                k: float(np.linalg.norm(v[mask], axis=-1).mean())
                for k, v in errors.items()
            },
        )
    return out


def main():
    frame = calibration()
    np.savez(CACHE / "space.npz", **frame)
    noise, output, tokens = draw(9901, 48)
    data = capture(tokens)
    ref = data["ref"]
    assert np.array_equal(output, sample(ref, noise))
    np.testing.assert_allclose(replay(data, data["clean"], False), ref, atol=1e-12)
    errors = split_error(data, frame["u"])
    np.testing.assert_allclose(
        data["rounded"] + sum(errors.values()), data["clean"], atol=1e-12
    )
    full = generate(noise, 1, EMPTY)
    same_prefix = first(sample(ref, noise) != sample(data["full"], noise))
    assert np.array_equal(first(output != full), same_prefix)
    summary = dict(
        seed=9901,
        positions=tokens.size,
        full=assessment(ref, data["full"], noise),
        recursive=rollout(output, full),
        strata=strata(data, errors, noise),
        energy={k: float(np.sum(v * v)) for k, v in errors.items()},
        first_sample=np.where(
            same_prefix.any(1), same_prefix.argmax(1) + 1, -1
        ).tolist(),
    )
    changes = dict(
        rounded=data["rounded"],
        floating=data["floating"],
        missing_only=data["clean"] - errors["discarded"],
        retained_only=data["clean"] - errors["retained"],
    )
    for key, write in changes.items():
        summary[key] = {
            label: assessment(ref, replay(data, write, local), noise)
            for label, local in [("all", False), ("current", True)]
        }
    np.savez(
        CACHE / "base.npz", **data, **errors, noise=noise, output=output, recursive=full
    )
    save(".", summary)
    print(summary)


if __name__ == "__main__":
    main()

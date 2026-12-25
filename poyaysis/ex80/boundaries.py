"""Inspect the signed C program at each residual boundary on the ex84 splits."""

import ctypes as c
import sys
import torch
from common_scores import ROOT, run, energy
from hard_positions import paired

STAGES = ("attention0", "ffn0", "attention1", "ffn1")


def trace(ids, mask, flags):
    func = c.CDLL(str(ROOT / "build/bridge.so")).trace_batch
    func.argtypes = [
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_int,
        c.c_int,
        c.c_void_p,
        c.c_void_p,
    ]
    ids = ids.cpu().int().contiguous()
    b, n = ids.shape
    state = torch.empty(b, 5, n, 128, dtype=torch.double)
    p = torch.empty(b, n, 384, dtype=torch.double)
    if func(b, n, ids.data_ptr(), mask, flags, state.data_ptr(), p.data_ptr()):
        raise ValueError("Invalid trace input")
    return state, p.exp_()


def inspect(r, arms, scores):
    exact, p = trace(r.ids, 15, 0)
    torch.testing.assert_close(p, r.ref, atol=1e-10, rtol=0)
    # Public simulation and old ex85 controls are distinct bridge slots.
    for name in ("table", "cut", "combined", "discrete", "state64"):
        del scores[name]
    for base, flags in [("intertwined", 0), ("discrete", 3)]:
        cases = [(base, 0, flags)] + [
            (base + "+" + stage, 1 << i, flags) for i, stage in enumerate(STAGES)
        ]
        if flags:
            cases += [("discrete+pointer", 0, 2), ("discrete+decoder", 0, 1)]
        for name, mask, f in cases:
            state, p = trace(r.ids, mask, f)
            if not mask and name == base:
                baseline = p
                x, a, output = r.sim(r.ids, 4 + int(bool(f)), f)
                for actual, expected in (
                    (state[:, 1], x),
                    (state[:, 4], a),
                    (p, output),
                ):
                    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=0)
            result = r.score(state[:, 1], state[:, 4], p)
            for key, subset in r.masks.items():
                result[key]["delta"] = paired(p, baseline, r.ref, subset)
                result[key]["boundaries"] = {
                    stage: float(
                        (
                            energy(state[:, i] - exact[:, i])[subset].sum()
                            / energy(exact[:, i])[subset].sum()
                        ).sqrt()
                    )
                    for i, stage in enumerate(STAGES)
                }
            scores[name] = result
            print(name, result["miss"]["top"], flush=True)


def prompt(text):
    from common_scores import Daughter

    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    if not text.startswith("~"):
        text = "~" + text
    if len(text) > 128:
        print("+ Use at most 128 characters including ~")
        return
    ids = torch.tensor([m.encode(text)])
    exact, ref = trace(ids, 15, 0)

    def choice(p):
        return repr(m.vocab[int(p[0, -1].argmax())])

    print("+ Daughter", choice(ref), "· relative residual errors at final position")
    print("+ Restore           Top   TV      attention0   ffn0 attention1   ffn1")
    for base, flags in [("intertwined", 0), ("discrete", 3)]:
        cases = [(base, 0, flags)] + [
            ("+ " + stage, 1 << i, flags) for i, stage in enumerate(STAGES)
        ]
        if flags:
            cases += [("+ pointer", 0, 2), ("+ decoder", 0, 1)]
        for name, mask, f in cases:
            rows, p = trace(ids, mask, f)
            err = (rows - exact)[0, :4, -1].norm(dim=1) / exact[0, :4, -1].norm(dim=1)
            tv = (p - ref)[0, -1].abs().sum() / 2
            print(f"+ {name:17} {choice(p):5} {tv:.4f}", *(f"{v:8.4f}" for v in err))


if __name__ == "__main__" and len(sys.argv) > 1:
    prompt(sys.argv[1])
elif __name__ == "__main__":
    run(ROOT / "boundaries.json", inspect)

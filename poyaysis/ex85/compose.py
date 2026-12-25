"""Compose the ex84 attention reduction with the actual ex80 simulator."""

import ctypes as c
from pathlib import Path
import torch
from common_scores import run, expand, reduced_update
from hard_positions import paired, position_only


class Routes:
    def __init__(self, matrix, limit):
        if not 1 <= limit <= 127:
            raise ValueError("Invalid signed magnitude")
        self.limit = limit
        matrix = matrix.cpu().double().T.contiguous()
        self.scale = matrix.abs().amax(1) / limit
        self.codes = (
            (matrix / self.scale.masked_fill(self.scale == 0, 1)[:, None])
            .round()
            .to(torch.int8)
        )
        self.route = c.CDLL(str(Path(__file__).parent / "build/signed.so")).route
        self.route.argtypes = [c.c_int] * 4 + [c.c_void_p] * 4
        self.route.restype = None

    def __call__(self, h):
        h = h.cpu().double().contiguous()
        out, n = self.codes.shape
        if h.shape[-1] != n:
            raise ValueError("Wrong input width")
        y = h.new_empty(*h.shape[:-1], out)
        self.route(
            h.numel() // n,
            n,
            out,
            self.limit,
            h.data_ptr(),
            self.codes.data_ptr(),
            self.scale.data_ptr(),
            y.data_ptr(),
        )
        return y


def signed_update(y, compiled, limit):
    norm, heads = compiled
    t = y.shape[1]
    z = torch.cat([y, torch.ones_like(y[:, :, :1])], 2)
    h = z / ((z @ norm * z).sum(2, keepdim=True) + 1e-6).sqrt()
    mask = torch.ones(t, t, dtype=torch.bool).triu(1)
    total = torch.zeros_like(y)
    for prior, current, write, pos in heads:
        score = Routes(current, limit)(h) @ h.transpose(1, 2)
        score[:, :, 1:] += Routes(prior, limit)(h) @ h[:, :-1].transpose(1, 2)
        a = (score + pos[:t, :t]).masked_fill(mask, -torch.inf).softmax(-1)
        total += a @ Routes(write, limit)(h)
    return total


def compose(r, arms, scores):
    outputs = {k: v[2] for k, v in arms.items()}

    def evaluate(name, mode, x, y, flags, *controls):
        a = expand(y, r.u, r.mean)
        p = r.sim(r.ids, mode, flags, (x, a))[2]
        outputs[name] = p
        scores[name] = r.score(x, a, p)
        scores[name]["gain"] = {
            key: paired(p, outputs[key], r.ref, r.masks["miss"]) for key in controls
        }
        print(name, scores[name]["gain"], flush=True)

    x = arms["corrected"][0]
    evaluate(
        "position",
        1,
        x,
        reduced_update(x @ r.u, position_only(r.compiled)),
        0,
        "combined",
    )
    evaluate(
        "intertwined",
        1,
        x,
        reduced_update(x @ r.u, r.compiled),
        0,
        "combined",
        "position",
        "corrected",
    )
    x = arms["discrete"][0]
    y = reduced_update(x @ r.u, r.compiled)
    evaluate("routed", 3, x, y, 0, "intertwined")
    evaluate("dense_rules", 3, x, y, 3, "discrete")
    y = signed_update(x @ r.u, r.compiled, 15)
    evaluate("signed", 3, x, y, 0, "routed", "discrete")
    evaluate("copy", 3, x, y, 1, "signed")
    evaluate("decoder", 3, x, y, 2, "signed")
    evaluate("full", 3, x, y, 3, "discrete", "dense_rules", "signed", "copy", "decoder")
    for limit in (3, 31, 63):
        evaluate(
            f"levels{2*limit+1}",
            3,
            x,
            signed_update(x @ r.u, r.compiled, limit),
            3,
            "full",
        )


if __name__ == "__main__":
    run("results.json", compose)

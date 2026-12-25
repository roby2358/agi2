"""Follow-up on L1 units 58 and 123. Replace recognition and expression separately."""

import json
from pathlib import Path

from families import Daughter, interval, poems, torch


def replace(model, rms, recipient, donor, mode):
    weights = model.W.copy()
    for key in ("layers.1.first", "layers.1.second"):
        weights[key] = weights[key].clone()
    read = weights["layers.1.first"]
    write = weights["layers.1.second"]
    if mode == "silence":
        write[:, recipient] = 0
    if mode in ("recognition", "both"):
        read[recipient] = read[donor] * (rms[recipient] / rms[donor])
    if mode in ("expression", "both"):
        write[:, recipient] = write[:, donor] * (
            write[:, recipient].norm() / write[:, donor].norm()
        )
    return Daughter(weights, {"config": model.c, "vocab": model.vocab})


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../ex76")
    ids = poems()
    cache = {}
    ref = m.forward(ids, cache)[64:].exp()
    valid = ~torch.isin(ids, torch.tensor(m.encode("~，。！？\n ＊")))
    rms = cache["layers.1.mlp"][:64][valid[:64]].square().mean(0).sqrt()
    test = ids[64:]
    eligible = valid[64:]
    pronoun = torch.isin(test, torch.tensor(m.encode("我你妳她們他")))
    result = {}
    for u, v in [(58, 123), (123, 58)]:
        data = {}
        for mode in ("silence", "expression", "recognition", "both"):
            p = replace(m, rms, u, v, mode).forward(test).exp()
            tv = (ref - p).abs().sum(2) / 2
            sequence = (tv * eligible).sum(1) / eligible.sum(1).clamp_min(1)
            if mode == "silence":
                baseline = sequence
            data[mode] = dict(
                tv=float(tv[eligible].mean()),
                pronoun=float(tv[eligible & pronoun].mean()),
                other=float(tv[eligible & ~pronoun].mean()),
                vs_silence=interval(sequence - baseline),
            )
        result[u] = data
        print(u, data, flush=True)
    Path("swap.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

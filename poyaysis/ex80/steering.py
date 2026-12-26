"""Inspect the second layer using the checkpoint's complete decoder."""

from functools import lru_cache
from intertwine import Daughter, first, update, rms_norm, torch


def stages(m, ids):
    x = first(m, ids)
    h = rms_norm(x)
    y = x + sum(update(m, h, 1, i) for i in range(2))

    def ff(z):
        return (
            z
            + (rms_norm(z) @ m.W["layers.1.first"].T).relu() @ m.W["layers.1.second"].T
        )

    return dict(early=x, attention=y, ff_only=ff(x), full=ff(y))


def decode(m, x, ids):
    h = rms_norm(x)
    vocab = h @ m.unembed.T + m.W["bias"][: ids.shape[1]]
    joint = torch.cat([vocab, m._scores(h, "pointer", 2)], -1).softmax(-1)
    p, copy = joint.split([len(m.vocab), ids.shape[1]], -1)
    return p.scatter_add(2, ids[:, None, :].expand_as(copy), copy)


@lru_cache(maxsize=1)
def checkpoint():
    return Daughter.load("../ex76")


def show(arg):
    fields = arg.split()
    if len(fields) not in (1, 2) or (len(fields) == 2 and len(fields[1]) != 1):
        print("+ Try /steer ~我愛你，你愛 我")
        return
    prompt = fields[0]
    target = fields[1] if len(fields) == 2 else None
    m = checkpoint()
    if not prompt.startswith("~") or len(prompt) > m.c["period"]:
        print("+ Start with ~ and use at most 128 characters.")
        return
    unknown = set("".join(fields)) - set(m.id)
    if unknown:
        print("+ Outside Daughter's vocabulary:", "".join(sorted(unknown)))
        return
    ids = torch.tensor([m.encode(prompt)])
    table = {k: decode(m, x, ids)[0, -1] for k, x in stages(m, ids).items()}
    early = table["early"]
    print("+ Checkpoint · TV from early · top three next characters")
    for k, p in table.items():
        tv = float((p - early).abs().sum() / 2)
        top = "  ".join(
            f"{m.vocab[i]!r} {p[i]:.2%}" for i in p.topk(3).indices.tolist()
        )
        extra = f"  target {target} {p[m.id[target]]:.3%}" if target else ""
        print(f"+ {k:10} {tv:.3f}  {top}{extra}")
    print("+ ff_only bypasses second-layer attention. Full runs both operations.")

"""Audit one paired direction at a time against the intact pointer."""

from pathlib import Path
import json
import numpy as np
from echo import Daughter, torch, states, project, factors, dot, combine, ROOT as SOURCE

ROOT = Path(__file__).resolve().parent
GROUPS = {
    "boundary": ("。，？！", "日影名字"),
    "speaker": ("我你她他", "聽問知記"),
    "speech": ("唱問說答", "枝月花雪"),
    "time": ("年歲日夜", "手身頭眼"),
    "motion": ("來去走歸", "愛想忘知"),
    "particles": ("也還亦又", "春秋冬夏"),
    "question": ("嗎呢何誰", "聲影花夢"),
    "music": ("琴歌音弦", "枝木葉樹"),
    "weather": ("風雨雪雲", "娘兒姊妹"),
    "season": ("春花草暖", "冬雪霜寒"),
    "water": ("舟江水潮", "星月光夜"),
    "affection": ("愛情戀心", "酒杯醉盞"),
}


def frames(groups, seed, count):
    rng = np.random.default_rng(seed)
    pool = [
        c
        for c in "昨今故明清長晚初見笑相小燈門山夢在有不開起遠路江留白衣"
        if c not in "".join(groups)
    ]
    for _ in range(count):
        base = ["~", *rng.choice(pool, 15, replace=False)]
        for slot in [0, 1]:
            for order in [0, 1]:
                for swap in [0, 1]:
                    cues = [g[swap] for g in groups]
                    ids = base.copy()
                    ids[3 + slot], ids[9 + slot] = cues[:: 1 - 2 * order]
                    for alternate in [0, 1]:
                        for g in groups:
                            ids[-1] = g[swap ^ alternate]
                            yield "".join(ids)


def contrast(m, l, r, groups, seed, count=16):
    texts = list(frames(groups, seed, count))
    ids = torch.tensor([m.encode(t) for t in texts])
    assert not (ids == 1).any()
    q, k = project(m, states(m, ids)[0])
    query = q[:, -1]
    delta = k[:, 4] - k[:, 10]
    total = (query * delta).sum(1, keepdim=True)
    parts = (query @ l) * (delta @ r)
    cube = torch.cat([parts, total], 1).reshape(count, 2, 2, 2, 2, 2, 25) / 128**0.5
    # Half of the cue-swap change, oriented toward the matching source.
    effect = (cube[..., 0, :] - cube[..., 1, :]) / 2
    effect[:, :, 1] *= -1
    return effect.mean((0, 2, 3)).numpy()


def decision(ids, logits, s):
    p, c = combine(ids, logits, s)
    p[:, :, 1] = 0
    return s.argmax(-1), p.argmax(-1), p, c.sum(2)


def natural(m, ids, h, q, k, l, r):
    Q, K = q @ l, k @ r
    mask = torch.ones(64, 64, dtype=torch.bool).tril()
    s = dot(q, k) + m.W["position.2"][:64, :64].masked_fill(~mask, -torch.inf)
    logits = h @ m.unembed.T + m.W["bias"][:64]
    win, best, p, mass = decision(ids, logits, s)

    boundary = torch.isin(ids, torch.tensor(m.encode("。，？！")))
    opener = boundary.roll(1, 1) & ~boundary
    opener[:, 0] = False
    eligible = boundary & (opener.cumsum(1) > 0)

    def hits(w, source):
        return int((eligible & source.gather(1, w)).sum())

    def flips_at_fixed_mass(scores, reference):
        # A common shift changes total copy mass but leaves conditional shares intact.
        delta = reference.logsumexp(2, keepdim=True) - scores.logsumexp(2, keepdim=True)
        new = decision(ids, logits, scores + delta)[1]
        return int((best[:, 1:] != new[:, 1:]).sum())

    def delete(cols):
        cut = s - dot(Q[:, :, cols], K[:, :, cols])
        w, b, v, a = decision(ids, logits, cut)
        flips = b != best
        flips[:, 0] = False
        gap = p.gather(2, best[:, :, None]) - p.gather(2, b[:, :, None])
        gap[~flips] = 0
        i, t = divmod(int(gap.argmax()), 64)
        return dict(
            unchanged_source=int((flips & (w == win)).sum()),
            redistribute=flips_at_fixed_mass(cut, s),
            mass_only=flips_at_fixed_mass(s, cut),
            boundary=dict(
                n=int(eligible.sum()),
                after=[hits(z, opener) for z in (win, w)],
                punctuation=[hits(z, boundary) for z in (win, w)],
            ),
            position=int((w[:, 1:] != win[:, 1:]).sum()),
            character=int(flips.sum()),
            mass_pp=float((mass - a)[:, 1:].mean() * 100),
            absolute_mass_pp=float((mass - a)[:, 1:].abs().mean() * 100),
            example=(
                dict(
                    text=m.decode(ids[i, : t + 1].tolist()),
                    intact=m.vocab[best[i, t]],
                    cut=m.vocab[b[i, t]],
                    gap=float(gap.max()),
                )
                if flips.any()
                else None
            ),
        )

    table = [delete([i]) for i in range(24)]
    for side, values in [("query", Q), ("key", K)]:
        counts = torch.bincount(ids.flatten(), minlength=384)
        keep = torch.where(counts >= 20)[0]
        sums = values.new_zeros(384, 24).index_add_(
            0, ids.flatten(), values.flatten(0, 1)
        )
        seq = keep[(sums[keep] / counts[keep, None]).argsort(dim=0)]
        for i, row in enumerate(table):
            row[side] = [
                m.decode(ix.tolist()) for ix in [seq[:4, i], seq[-4:, i].flip(0)]
            ]
    return table, {str(i): delete(list(range(i, 24))) for i in [8, 16]}


def main():
    m = Daughter.load("../ex76")
    texts = json.loads((SOURCE / "histories.json").read_text())
    ids = torch.tensor([m.encode(t) for t in texts])
    h, _ = states(m, ids)
    q, k = project(m, h)
    l, r = factors(q[:96], k[:96])
    l, r = l[:, :24], r[:, :24]
    table, tail = natural(m, ids[96:], h[96:], q[96:], k[96:], l, r)
    print(
        [(i + 1, row["position"], row["character"]) for i, row in enumerate(table)],
        flush=True,
    )
    out = dict(axes=table, tail=tail, groups=GROUPS, probes={})
    for i, (name, g) in enumerate(GROUPS.items()):
        out["probes"][name] = [
            contrast(m, l, r, [s[j : j + 2] for s in g], 8070 + i + j * 100).tolist()
            for j in (0, 2)
        ]
    (ROOT / "results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()

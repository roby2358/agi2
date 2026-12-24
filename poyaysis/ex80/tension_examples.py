"""Find naturally generated prefixes where the feed-forward interaction changes the winner."""

import json
from pathlib import Path

from tension import Daughter, draw, states, intervene, torch


def main():
    m = Daughter.load("../ex76")
    ids = draw(m, 8112, 96)
    full = states(m, ids)
    ref = m.forward(ids).exp()
    blocks = []
    examples = []
    for t in range(2, 65):
        base = tuple(z[:, :t] for z in full)
        metrics, probs = intervene(
            m, ids[:, :t], base, base[1][:, -1], base[2][:, -1], False
        )
        torch.testing.assert_close(probs[3], ref[:, t - 1])
        blocks.append(metrics)
        for i in torch.where(metrics["new_requires_ff"])[0].tolist():
            both = probs[3][i]
            examples.append(
                {
                    "prefix": m.decode(ids[i, :t].tolist()),
                    "winners": [m.vocab[int(p[i].argmax())] for p in probs],
                    "winner_probs": [float(p[i, both.argmax()]) for p in probs],
                    "effect": float(metrics["ff_effect"][i]),
                }
            )
    result = {
        k: float(torch.cat([b[k] for b in blocks]).double().mean()) for k in blocks[0]
    }
    result["examples"] = sorted(examples, key=lambda r: -r["effect"])
    Path("tension_examples.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=1) + "\n"
    )
    print(result["new_winner"], len(examples))


if __name__ == "__main__":
    main()

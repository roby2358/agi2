"""Path patching at one value source, with second-layer attention held fixed."""

from trace_sound import (
    CUE,
    END,
    Daughter,
    backgrounds,
    batch,
    ff,
    final,
    gaps,
    interval,
    json,
    layer_writes,
    midpoint,
    np,
    Path,
    rms_norm,
    synthetic,
    torch,
)


def route_states(m, x):
    _, w0 = layer_writes(m, x, 0)
    y = x + sum(w0)
    z = y + ff(m, y, 0)
    av, w1 = layer_writes(m, z, 1)
    pre = z + sum(w1)
    yield "intact", final(m, pre)
    for i in range(2):
        alt = x + w0[1 - i] + midpoint(w0[i])
        changed = rms_norm(alt + ff(m, alt, 0))
        for j, (a, v) in enumerate(av):
            key = f"layers.1.heads.{j}"
            patched = changed @ m.W[key + ".v"].T @ m.W[key + ".o"].T
            delta = a[:, -1, :, None] * (patched - v)
            for pos in range(CUE, END + 1):
                yield f"{i}{j}.{pos-CUE}", final(
                    m, pre[:, -1:] + delta[:, pos : pos + 1]
                )
            yield f"{i}{j}.all", final(m, pre[:, -1:] + delta.sum(1, keepdim=True))


def measure(m, x, mask):
    results = {}
    for name, state in route_states(m, x):
        logits = rms_norm(state) @ m.unembed.T + m.W["bias"][END]
        results[name] = float(gaps(logits, mask).mean())
    return results


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    m = Daughter.load("../../ex76")
    reference = json.loads(Path("results.json").read_text())
    out = {}
    for name in reference:
        base = backgrounds(m) if name == "poems" else synthetic(m)
        rows = {}
        for chars, prior in reference[name]["pairs"].items():
            row = measure(m, *batch(m, base, m.encode(chars), name == "stop"))
            assert abs(row["intact"] - prior["intact"]) < 1e-12
            rows[chars] = row
        losses = {
            k: interval([r["intact"] - r[k] for r in rows.values()])
            for k in row
            if k != "intact"
        }
        out[name] = dict(loss=losses, pairs=rows)
        for k, v in losses.items():
            print(name, k, np.round(v, 5))
    Path("relay.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()

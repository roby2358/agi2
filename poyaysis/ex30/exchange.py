import sys, json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.extend(str(root / f"ex{i}") for i in [27, 28, 29])
from spans import chunk
from events import read
from updates import resolve

path = Path("exchange.json")
if "compile" in sys.argv:
    sys.path.insert(0, str(root / "ex23"))
    import replay

    h = replay.load()
    f = h["kingdom-fleet"]
    direct = {x: h["pack-fleet"].query(h["kingdom-pack"].query(x)) for x in f.src}
    path.write_text(
        json.dumps(
            dict(
                groups=json.loads((root / "ex27/groups.json").read_text()),
                events=json.loads((root / "ex28/operator.json").read_text()),
                rules=json.loads((root / "ex29/rules.json").read_text()),
                src=f.src,
                dst=f.dst,
                weights=f.matrix().tolist(),
            )
        )
        + "\n"
    )
    Path("oracle.json").write_text(json.dumps(direct) + "\n")
else:
    m = json.loads(path.read_text())
    oracle = json.loads(Path("oracle.json").read_text())

    def ask(event, q):
        chunks = chunk(event, m["groups"])
        triple = read(event, m["events"], m["groups"])
        meaning = resolve(["Who helps the pilot?"], q, m["rules"])
        role = None
        if triple and meaning == [
            "who " + triple[1] + " " + ("" if " " in triple[2] else "the ") + triple[2]
        ]:
            role = triple[0].split()[-1]
        answer = None
        if role in m["src"]:
            w = np.array(m["weights"])[: len(m["dst"]), m["src"].index(role)]
            if w.max() > 1e-7 and np.isclose(w, w.max()).sum() == 1:
                answer = m["dst"][w.argmax()]
        print(chunks, triple, meaning, role, answer)
        assert answer == oracle.get(role)
        return answer

    for x in m["src"]:
        assert ask(f"chief navigator is helped by {x}", "And the navigator?") is None
        assert ask(f"{x} helps guard", "And the guard?") == oracle[x]
    assert ask("chief navigator is helped by king", "And chief navigator?") == "admiral"
    assert ask("by king guard is helped", "And the guard?") is None
    assert ask("chief king helps guard", "And the guard?") == "admiral"

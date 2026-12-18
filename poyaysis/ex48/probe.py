from itertools import product
from functools import lru_cache
import sys
from discover import ROOT, compile_rules

sys.path.insert(0, str(ROOT / "ex04"))
import torch
import ccg_transformer as ccg
from ccg_lexicon import Atom, Slash, encode_category, decode_category

torch.set_num_threads(1)
block = ccg.CCGBlock()


def tree(c):
    return c.name if isinstance(c, Atom) else [c.direction, tree(c.result), tree(c.arg)]


@lru_cache(None)
def vector(c):
    return encode_category(c)


def oracle(a, b):
    h = torch.zeros(2, ccg.D_MODEL)
    h[:, ccg.F_ACTIVE] = 1
    h[:, ccg.SL_CAT] = torch.stack([vector(a), vector(b)])
    out, changed = block(h, torch.zeros(2, dtype=torch.long), [])
    if changed:
        (cat,) = out[out[:, ccg.F_ACTIVE] > 0.5, ccg.SL_CAT]
        return decode_category(cat)


def pairs(names):
    atoms = list(map(Atom, names.split()))
    cats = atoms + [Slash(a, d, b) for a, d, b in product(atoms, ("/", "\\"), atoms)]
    for a, b in product(cats, repeat=2):
        yield a, b, oracle(a, b)


if __name__ == "__main__":
    rows = [(tree(a), tree(b), tree(c)) for a, b, c in pairs("AUX WH NEG MOD") if c]
    print(len(rows), compile_rules(rows))

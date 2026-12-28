from corpus import split
from spaces import corpus, evaluate, save, embedding, credit, margin
from joint import leading, joint
from select_space import select

if __name__ == "__main__":
    data = corpus(*split())
    ops = data[-1]
    pool = joint(ops)
    base = credit(margin(embedding(leading(pool)), data[2]))
    space, trace = select(pool, ops, 64)
    save(dict(search=trace, **evaluate(data, space, base)))

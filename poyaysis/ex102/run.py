from corpus import split
from spaces import corpus, reference, evaluate, save, embedding, credit, margin
from joint import leading, joint

if __name__ == "__main__":
    data = corpus(*split())
    ops = data[-1]
    base = credit(margin(embedding(reference(ops)), data[2]))
    save(evaluate(data, leading(joint(ops)), base))

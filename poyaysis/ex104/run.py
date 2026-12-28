from corpus import split
from spaces import corpus, save, reference
from write import candidates, choose, contextual

if __name__ == "__main__":
    train, test = split()
    choice = choose(train)
    data = corpus(train, test)
    ops = data[-1]
    chosen = candidates(ops)[choice["selected"]]
    save(
        dict(
            validation=choice,
            association_control=contextual(data, reference(ops)),
            **contextual(data, chosen),
        )
    )

import numpy as np
from corpus import split
from spaces import corpus, reference, evaluate, save

if __name__ == "__main__":
    data = corpus(*split())
    save(evaluate(data, reference(data[-1]), np.full(len(data[2]), 0.5)))

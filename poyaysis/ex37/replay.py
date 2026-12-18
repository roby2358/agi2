import sys
import numpy as np
from experiment import analogy, graph

with np.load(sys.argv[1] if len(sys.argv) > 1 else "model.npz") as data:
    z, words, p = data["z"], list(data["words"]), data["probes"]
    t = graph(data, len(words), "in")
    state = z[p[:, 0]].T
    exact = np.zeros((len(p), len(words)), dtype="f")
    exact[np.arange(len(p)), p[:, 0]] = 1
    for hop in [1, 2]:
        state = data["op"] @ state
        exact = (t @ exact.T).T
        assert np.all(exact[np.arange(len(p)), p[:, hop]] > 0)
        print(hop, int(sum((z @ state).argmax(0) == p[:, hop])), len(p))
    assert analogy(z, words)["orbit"][0] == 12
    # Separate teaching fixture, with no third edge.
    ids = [words.index(w) for w in ["king", "pilot", "princess"]]
    x = z[ids].T
    helps = x @ np.eye(3, k=-1) @ np.linalg.pinv(x)
    state = x[:, 0]
    for i in ids[1:]:
        state = helps @ state
        assert (z @ state).argmax() == i
        print(words[i])

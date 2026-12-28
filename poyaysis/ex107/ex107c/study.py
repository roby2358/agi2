"""Read a frozen map from call words to observed successors."""

import numpy as np


def score(bank):
    x, y = bank["x"], bank["y"]
    preceding = np.empty_like(y)
    preceding[:, :, 0] = x[:, None, -1]
    preceding[:, :, 1:] = y[:, :, :-1]

    left = x[:, None, None, :-1]
    right = x[:, None, None, 1:]
    key = preceding[..., None]
    value = y[..., None]
    known = (key != 0) & (value != 0)
    hit = ((key == left) & (value == right) & known).any(-1)
    reverse = ((key == right) & (value == left) & known).any(-1)

    content = bank["content"]
    with_content = hit & (content[preceding] | content[y])
    familiar = ((key == left) & known & (right != 0)).any(-1)
    miss = content[preceding] & familiar & ~hit
    return {
        "induction": hit.sum(-1),
        "content_pair": with_content.sum(-1),
        "net": with_content.sum(-1) - miss.sum(-1),
        "reversed": reverse.sum(-1),
    }

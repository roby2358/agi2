from spaces import basis


def joint(ops):
    return basis([block for t in ops.values() for block in (t, t.T)], 128)


def leading(space):
    return tuple(x[..., :64] for x in space)

import json

DOMAINS = {"color": ("red", "blue"), "shape": ("circle", "square", "triangle")}


def oracle(raw, query):
    group = query["group_by"]
    rows = []
    for line in raw.removesuffix(b"\n").split(b"\n"):
        obj = json.loads(line)
        keep = obj[query["where_field"]] == query["equals"]
        rows.append([int(keep and obj[group] == v) for v in DOMAINS[group]])
    return rows, [sum(column) for column in zip(*rows)]

"""Did the assignments actually change which words received fast updates?"""

import json
import numpy as np
from ex110k.windows import ROWS
from .rates import Adaptive, NAMES, ROOT, align, V


def audit(name):
    values = []
    for row in ROWS:
        if len(row) < 28:
            continue
        n = (len(row) - 16) // 12 * 12
        flags = Adaptive(row[: 16 + n], name, V.T, None).flags
        values.extend(zip(flags, align(row)[8 : 8 + n], row[16 : 16 + n] == 0))
    f, s, u = np.array(values).T
    return dict(
        n=len(f),
        fast_cosine=s[f == 1].mean(),
        slow_cosine=s[f == 0].mean(),
        fast_unknown=u[f == 1].mean(),
    )


if __name__ == "__main__":
    result = {name: audit(name) for name in (*NAMES, "known_break", "known_reinforce")}
    (ROOT / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)

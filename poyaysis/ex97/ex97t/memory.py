"""Counterbalanced sensory recall from fixed Whitman prefixes."""

from collections import Counter
from pathlib import Path
import json
import re
import numpy as np
from soundings import codec, e, distribution
from model import T
from corpus import words

ROOT = Path(__file__).resolve().parent
PEOPLE = [
    ("mother", "father"),
    ("girl", "boy"),
    ("sister", "brother"),
    ("sailor", "soldier"),
    ("farmer", "pilot"),
    ("poet", "singer"),
]
SCENES = {
    "birds": (("heard", "saw"), ("sound", "sight"), "wings"),
    "modal": (("could hear", "could see"), ("sound", "sight"), "wings"),
    "rain": (("heard", "felt"), ("sound", "touch"), "rain"),
}
DICTIONARY = dict(heard="sound", hear="sound", saw="sight", see="sight", felt="touch")
LINE = " the days go by and the years go by."
DELAYS = {"near": "", "line": LINE, "far": LINE * 18}
ARMS = [
    "ending",
    "native",
    "successor",
    "record",
    "parsed",
    "swapped",
    "record_key",
    "parsed_key",
    "swapped_key",
]
X = e.model["embed"][:, 80:104].astype(float)
X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)


def encode(text):
    return [0] + codec.encode(text)


def facts(text):
    # No list of subjects or verbs. This parser knows the two sentence templates.
    memory = {}
    for sentence in text.split("."):
        ws = words(sentence)
        if len(ws) < 5 or ws[0] != "the":
            continue
        i = 3 if ws[2] == "could" else 2
        if ws[i + 1] == "the":
            memory.setdefault(ws[1], set()).add(ws[i])
    return memory


def recall(text, skip_modal=True):
    match = re.search(r"the (\w+) would remember the$", text)
    if not match:
        return set()
    history = text[: match.start()]
    if skip_modal:
        return facts(history).get(match[1], set())
    hits = [w for w in re.findall(r"\b" + match[1] + r" (\w+)", history)]
    return set(hits)


def vote(cues, key=False):
    if not cues:
        return np.zeros(len(X))
    if key:
        z = np.zeros(len(X))
        for cue in sorted(cues):
            if cue in DICTIONARY:
                z[codec.ids[DICTIONARY[cue]]] += 2 / len(cues)
        return z
    return 2 * X @ np.mean([X[codec.ids[w]] for w in sorted(cues)], axis=0)


def native(h):
    return distribution(np.array([h[-T:]]), e.model, True, True)[0][0, 0].astype(float)


def apply(p, z):
    weights = p * np.exp(z)
    return weights / weights.sum()


def prompt(people, actions, scene, reverse, who, delay):
    obj = "rain" if scene == "rain" else "birds"
    events = list(zip(people, actions))
    if reverse:
        events.reverse()
    opening = " ".join(f"the {person} {verb} the {obj}." for person, verb in events)
    ending = DELAYS[delay] + f" years after, the {who} would remember the"
    return opening + ending, ending.strip()


def choices(text, ending, right, wrong):
    z = native(encode(text))
    parsed = recall(text)
    cues = [recall(text, False), right, parsed, wrong]
    return np.stack(
        [native(encode(ending)), z]
        + [apply(z, vote(c)) for c in cues]
        + [apply(z, vote(c, True)) for c in cues[1:]]
    )


def compare(text, ending, right, wrong, scene):
    _, nouns, obj = SCENES[scene]
    h = encode(text)
    probs = choices(text, ending, right, wrong)
    targets = [codec.encode(f"{n} of the {obj}") for n in nouns]
    first = probs[:, [s[0] for s in targets]]

    def tail(prefix, s):
        assert codec.labels[s[0]] in nouns
        return sum(np.log(native(prefix + s[:j])[t]) for j, t in enumerate(s[1:], 1))

    def contrast(prefix):
        return tail(prefix, targets[0]) - tail(prefix, targets[1])

    gap = np.log(first[:, 0] / first[:, 1])
    full = gap + contrast(h)
    full[ARMS.index("ending")] = gap[0] + contrast(encode(ending))
    return np.stack([gap, full], axis=1), first


def paired(people, scene, reverse, who, delay):
    verbs = SCENES[scene][0]
    out = []
    for v in (verbs, verbs[::-1]):
        acts = v if who == people[0] else v[::-1]
        text, ending = prompt(people, acts, scene, reverse, who, delay)
        right, wrong = ({a.split()[-1]} for a in v)
        out.append((text, *compare(text, ending, right, wrong, scene)))
    assert Counter(encode(out[0][0])) == Counter(encode(out[1][0]))
    return out


def measure(scene, delay, people):
    pairs = [
        paired(ps, scene, rev, who, delay)
        for ps in people
        for rev in (False, True)
        for who in ps
    ]
    a, b = (np.stack([pair[i][1] for pair in pairs]) for i in range(2))
    first = np.stack([[p[0][2][:, 0], p[1][2][:, 1]] for p in pairs])
    result = dict(pairs=len(pairs), target_probability=first.mean((0, 1)).tolist())
    for i, key in enumerate(("word", "phrase")):
        u, v = a[:, :, i], b[:, :, i]
        result[key] = dict(
            shift=(u - v).mean(0).tolist(),
            positive=((u - v) > 1e-7).mean(0).tolist(),
            reversal=((u > 0) & (v < 0)).mean(0).tolist(),
        )
    return result


def draws():
    ps = PEOPLE[0]
    out = {}
    for v in (SCENES["birds"][0], SCENES["birds"][0][::-1]):
        text, ending = prompt(ps, v, "birds", False, ps[0], "near")
        probs = choices(text, ending, {v[0]}, {v[1]})
        out[text] = {}
        for arm in ["native", "parsed", "parsed_key"]:
            p = probs[ARMS.index(arm)]
            samples = []
            for seed in range(972200, 972208):
                rng = np.random.default_rng(seed)
                h = encode(text)
                offset = len(h)
                for j in range(32):
                    q = native(h) if j else p
                    h.append(
                        int(
                            np.argmax(
                                np.log(np.maximum(q, 1e-100)) + rng.gumbel(size=len(q))
                            )
                        )
                    )
                samples.append(codec.decode(h[offset:]))
            out[text][arm] = samples
    return out


IMAGES = [
    ["voice", "music", "song", "echo", "whisper"],
    ["shape", "color", "light", "face", "sky"],
]


def image_mass(p):
    return np.stack(
        [p[:, [codec.ids[w] for w in group]].sum(1) for group in IMAGES], axis=1
    )


def followup():
    shifts = []
    distances = []
    for ps in PEOPLE:
        for rev in (False, True):
            for who in ps:
                panel = []
                for v in [("heard", "saw"), ("saw", "heard")]:
                    text, end = prompt(
                        ps, v if who == ps[0] else v[::-1], "birds", rev, who, "near"
                    )
                    panel.append(choices(text, end, {v[0]}, {v[1]}))
                a, b = panel
                if not distances:
                    first = panel
                distances.append(np.abs(a - b).sum(1) / 2)
                groups = np.stack([image_mass(p) for p in panel])
                gaps = np.log(groups[:, :, 0] / groups[:, :, 1])
                shifts.append(gaps[0] - gaps[1])
    rng = np.random.default_rng(972300)
    logits = np.log(np.maximum(1e-100, np.stack(first)))
    changes = np.zeros(len(ARMS), int)
    for _ in range(512):
        y = np.argmax(logits + rng.gumbel(size=len(X)), axis=2)
        changes += y[0] != y[1]
    return dict(
        groups=IMAGES,
        mean_shift=np.mean(shifts, 0).tolist(),
        mean_tv=np.mean(distances, 0).tolist(),
        changed_of_512=changes.tolist(),
    )


def main():
    assert len(codec.encode(DELAYS["far"])) >= T
    results = {
        "arms": ARMS,
        "delays": {k: len(codec.encode(v)) for k, v in DELAYS.items()},
    }
    for scene in SCENES:
        for delay in DELAYS:
            results[scene + "_" + delay] = measure(scene, delay, PEOPLE)
            print(
                scene, delay, results[scene + "_" + delay]["word"]["shift"], flush=True
            )
    text, end = prompt(
        ("mother", "mother"), ("heard", "saw"), "birds", False, "mother", "near"
    )
    results["ambiguous"] = dict(
        text=text,
        verbs=sorted(recall(text)),
        odds=compare(text, end, {"heard", "saw"}, {"heard", "saw"}, "birds")[0][
            :, 0
        ].tolist(),
    )
    results["followup"] = followup()
    for name, d in [("results", results), ("samples", draws())]:
        (ROOT / f"{name}.json").write_text(
            json.dumps(d, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()

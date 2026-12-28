"""Generate terse word groups first, then rewrite them as independent statements."""

from pathlib import Path
from random import Random

BUILD = Path(__file__).parent / "build"
# Each row gives compatible nouns, adjectives, actions, adverbs, emotions
# and a location preposition. These are loose associations.
SCENES = [
    (
        "sea ocean bay lake river stream",
        "stormy dark deep rough blue gray cold wide",
        "rose moved stirred rolled",
        "slowly suddenly wildly gently",
        "afraid restless lonely free",
        "beside",
    ),
    (
        "field meadow garden pasture farm",
        "green quiet sunny open wet wide warm",
        "lay stretched",
        "quietly still",
        "happy peaceful glad hopeful",
        "in",
    ),
    (
        "wood forest grove orchard",
        "dark green deep silent wild cool",
        "stood stirred",
        "quietly gently silently",
        "alone calm afraid safe",
        "in",
    ),
    (
        "hill mountain rock cliff",
        "high steep bare gray great cold",
        "stood rose",
        "silently proudly",
        "small free weary strong",
        "on",
    ),
    (
        "shore beach bank coast",
        "sandy bright white empty wet long",
        "lay stretched",
        "quietly silently",
        "lonely glad peaceful free",
        "on",
    ),
    (
        "street road path lane",
        "long narrow dusty empty dark winding",
        "turned ended",
        "suddenly sharply",
        "lost tired curious alone",
        "on",
    ),
    (
        "city town village harbor",
        "busy noisy great little crowded old",
        "grew changed",
        "quickly slowly steadily",
        "excited lonely proud afraid",
        "in",
    ),
    (
        "room house home cabin",
        "warm quiet small dark empty old",
        "stood remained",
        "still empty",
        "safe sad happy lonely",
        "in",
    ),
    (
        "fire flame sun light",
        "bright warm hot red golden clear",
        "shone burned",
        "brightly fiercely steadily",
        "warm glad hopeful afraid",
        "near",
    ),
    (
        "snow ice frost rain",
        "cold wet pale white heavy",
        "melted fell",
        "slowly softly silently",
        "cold lonely sad tired",
        "in",
    ),
    (
        "wind storm thunder",
        "wild loud strong sudden cold",
        "came passed",
        "quickly suddenly slowly",
        "afraid restless brave small",
        "in",
    ),
    (
        "night evening dawn morning",
        "quiet dark pale clear still cool",
        "came ended",
        "slowly softly suddenly",
        "peaceful lonely hopeful calm",
        "in",
    ),
    (
        "winter autumn",
        "cold dark long gray late",
        "came passed",
        "quickly slowly quietly",
        "sad cold weary alone",
        "in",
    ),
    (
        "summer spring",
        "warm green bright early sunny",
        "came passed",
        "quickly slowly quietly",
        "happy glad hopeful free",
        "in",
    ),
    (
        "ship boat vessel",
        "white small great heavy old",
        "sailed turned moved",
        "slowly swiftly steadily",
        "free afraid excited proud",
        "on",
    ),
    (
        "tree flower grass leaf",
        "green young tall dry yellow",
        "grew bent moved",
        "slowly gently quietly",
        "happy calm peaceful glad",
        "near",
    ),
    (
        "bird eagle swallow",
        "little wild young black white",
        "flew rose turned",
        "high swiftly freely",
        "free happy excited calm",
        "near",
    ),
    (
        "fish whale",
        "great small dark blue wild",
        "swam turned rose",
        "deep slowly swiftly",
        "afraid excited curious happy",
        "near",
    ),
    (
        "child boy girl baby",
        "little young quiet tired happy",
        "laughed cried slept",
        "softly quietly suddenly",
        "happy tender sad hopeful",
        "near",
    ),
    (
        "father mother son daughter brother sister",
        "kind tired happy dear gentle",
        "spoke smiled sang",
        "softly kindly quietly",
        "safe happy proud loved",
        "near",
    ),
    (
        "man woman soldier sailor farmer",
        "young old strong weary brave",
        "walked stood spoke",
        "slowly quietly proudly",
        "proud sad safe curious",
        "near",
    ),
    (
        "battle war",
        "long terrible fierce bloody loud",
        "began ended",
        "suddenly slowly",
        "afraid angry sad brave",
        "in",
    ),
    (
        "song voice music",
        "sweet loud soft sad clear",
        "rose faded",
        "slowly softly suddenly",
        "happy sad calm glad",
        "in",
    ),
]
NOUNS, ADJECTIVES, VERBS, ADVERBS, EMOTIONS = [
    {w: scene[i].split() for scene in SCENES for w in scene[0].split()}
    for i in range(5)
]
WHERE = {w: scene[5] for scene in SCENES for w in scene[0].split()}
TEMPLATES = {
    "quality": "The {a} {n} was {b}.",
    "feeling": "I felt {e} {where} the {n}.",
    "place": "I was {e} {where} the {a} {n}.",
    "motion": "The {a} {n} {v} {d}.",
    "witness": "I watched as the {n} {v} {d}.",
    "memory": "I remember the {a} {n} and how {e} I felt.",
    "change": "When the {n} {v} I felt {e}.",
    "description": "I saw the {a} {n} and it was {b}.",
}
FIELDS = {
    "quality": "anb",
    "feeling": "en",
    "place": "ean",
    "motion": "anvd",
    "witness": "nvd",
    "memory": "ane",
    "change": "nve",
    "description": "anb",
}


def raw_groups():
    yield "quality", "stormy sea dark"
    yield "feeling", "happy field"
    rng = Random(97)
    while True:
        n = rng.choice(list(NOUNS))
        a, b = rng.sample(ADJECTIVES[n], 2)
        values = {
            "n": n,
            "a": a,
            "b": b,
            "e": rng.choice(EMOTIONS[n]),
            "v": rng.choice(VERBS[n]),
            "d": rng.choice(ADVERBS[n]),
        }
        kind = rng.choice(list(FIELDS))
        yield kind, " ".join(values[f] for f in FIELDS[kind])


def rewrite(kind, raw):
    fields = dict(zip(FIELDS[kind], raw.split(), strict=True))
    return TEMPLATES[kind].format(**fields, where=WHERE[fields["n"]])


def generate():
    BUILD.mkdir(exist_ok=True)
    seen = set()
    statements = []
    size = 0
    with (BUILD / "raw.tsv").open("w") as raw_file:
        for kind, raw in raw_groups():
            sentence = rewrite(kind, raw)
            if sentence in seen:
                continue
            seen.add(sentence)
            print(kind, raw, sep="\t", file=raw_file)
            statements.append(sentence)
            size += len(sentence.split())
            if size >= 50000:
                break
    (BUILD / "grounding.txt").write_text("\n".join(statements) + "\n")
    return statements

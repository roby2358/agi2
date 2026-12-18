"""Generate one decimal MB of Jack and Jane reading exercises."""

from collections import Counter
import random, re, json
from pathlib import Path
from itertools import product

root = Path(__file__).resolve().parent
rng = random.Random(451)


def terms(s):
    return re.findall("[a-z]+", s.lower())


pairs = "red blue green yellow black white orange silver gold pink purple brown gray".split()
places = "shed kitchen garden park beach pond barn farm lake bridge field stream shop school library station market".split()
things = "shells buttons leaves stones apples pears plums flowers seeds beads blocks sticks cards bells hats books socks bags cups spoons baskets towels flags boats balls pencils".split()
nums = "zero one two three four five six seven eight nine ten eleven twelve".split()


def story(i):
    a, b = ("Jack", "Jane") if rng.randrange(2) else ("Jane", "Jack")
    x, y, z = rng.sample(pairs, 3)
    p, q, r = rng.sample(places, 3)
    u, v = rng.sample(things, 2)
    n = rng.randint(2, 6)
    m = rng.randrange(1, n)
    return rng.choice(
        [
            f'{a} met {b} at the {p}. "I have {nums[n]} {u}," said {a}. "Take {nums[m]} for your collection." How many did {a} keep? {nums[n - m].capitalize()}. Count them back together and you get {nums[n]}.',
            f"At the {p}, {a} put the {u} in a {x} bag and the {v} in a {y} bag. {b} wanted the {v}. Which bag did {b} need? The {y} one. The {x} one held the {u}.",
            f'"Meet me at the {q} after lunch," said {a}. {b} heard "{p}" instead. Who went to the wrong place? {b} did. Next time {b} could say, "Did you say the {p}?"',
            f"The path from the {p} to the {r} goes past the {q}. {a} ran all the way. {b} stopped at the {q}. Who got to the {r}? Only {a}. Where did {b} stop? At the {q}.",
            f"{a} drew a {x} circle above a {y} square. {b} added a {z} star below the square. What is between the star and the circle? The {y} square. Which shape is on top? The circle.",
            f'Two boxes sat by the {p}. "The {u} are in one of them," said {b}. {a} looked in the {x} box. It was empty. Where should {a} look now? In the other box.',
            f"{a} saw {nums[n]} {u} near the {p}. {b} saw {nums[m]} near the {q}. Did they see the same ones? We cannot tell. Someone might have moved them.",
            f"{b} made a map. First came the {p}, then the {q}, then the {r}. {a} walked back along the same path. What did {a} pass first after leaving the {r}? The {q}.",
            f'"There are no {u} here," said {b} at the {p}. "Then what are those under the bench?" asked {a}. They found {nums[n]} {u}. Was the first guess right? No. A new look changed their minds.',
            f"The {x} string was longer than the {y} string. The {z} string was shorter than the {y} string. {a} chose the longest. {b} chose the shortest. Which did they take? {a} took {x} and {b} took {z}.",
        ]
    )


stories = list(dict.fromkeys(story(i) for i in range(15000)))
needed = set(
    terms(
        " ".join(stories)
        + " or seven eight nine ten eleven twelve asked Jack Jane read the word which comes first in a dictionary before after starts ends with same different longer shorter letters count how many has than both have length as is it that are they comes last"
    )
)
# Only word counts, never story text, enter the vocabulary file.
vocab = root / "primer_words.txt"
if not vocab.exists():
    sample = root.parents[2] / "samples/data00.json"
    counts = Counter(
        w
        for obj in json.loads(sample.read_text())[:15000]
        for w in terms(obj["story"])
        if len(w) >= 3
    )
    for w, _ in counts.most_common():
        if len(needed) >= 3000:
            break
        needed.add(w)
    vocab.write_text("\n".join(sorted(needed)) + "\n")
words = vocab.read_text().split()
rng.shuffle(words)
lines = []
for i, a in enumerate(words):
    b = words[i - 1]
    if i % 3 == 0:
        first, last = sorted([a, b])
        line = f'Jack read "{a}" and Jane read "{b}". Which comes first in a dictionary? "{first}" comes before "{last}".'
    elif i % 3 == 1:
        n = len(a)
        line = (
            f'Jane read "{a}". Jack asked, "How many letters?" "{nums[n]}," said Jane.'
            if n < len(nums)
            else f'Jane read "{a}" after Jack read "{b}".'
        )
    else:
        longer = max([a, b], key=len)
        answer = (
            "They have the same length."
            if len(a) == len(b)
            else f'"{longer}" is longer.'
        )
        line = f'Jack asked Jane, "Which word is longer, {a} or {b}?" {answer}'
    lines.extend([line, stories.pop()])
rng.shuffle(lines)
text = "\n\n".join(lines) + "\n"
while len(text) < 999700:
    text += "\n" + stories.pop() + "\n"
# Close with a short reading exercise that fits the remaining bytes.
remaining = 1000000 - len(text)
while remaining > 49:
    last = f'Jack read "{words.pop()}".\n'
    text += last
    remaining -= len(last)
for a, b in product(words, repeat=2):
    last = f'Jane read "{a}" after "{b}".\n'
    if len(last) == remaining:
        break
else:
    raise ValueError(remaining)
text += last
assert len(text.encode()) == 1000000 and len(set(terms(text))) == 3000
(root / "primer.txt").write_text(text)

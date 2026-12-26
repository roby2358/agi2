"""Fixed, unfiltered draws. Compare cross-line associations to shuffled lines."""

from collections import Counter
import json
import numpy as np
from scipy.sparse import csr_matrix
from tokenizers import Tokenizer
from compile_model import indexed_chunks, windows, statistics
from corpus import BUILD, V, START, encode, decode, split, words
from model import distribution, generate, load, T, WINDOW, poem_state

PROMPTS = [
    "i see",
    "i hear",
    "the sea",
    "o my soul",
    "the body",
    "where the",
    "i sing",
    "and you",
]


class Trigram:
    def __init__(self, seqs):
        p, lift, _ = statistics(seqs)
        self.bigram = np.exp(lift) * p
        self.count = Counter(
            tuple(seq[i - 2 : i + 1]) for seq in seqs for i in range(2, len(seq))
        )
        self.total = Counter(
            tuple(seq[i - 2 : i]) for seq in seqs for i in range(2, len(seq))
        )

    def bigram_draw(self, prompt, rng):
        ids = list(prompt)
        for _ in range(T):
            p = self.bigram[ids[-1]].copy()
            p[START] = 0
            ids.append(int(np.argmax(np.log(p + 1e-35) + rng.gumbel(size=V))))
        return ids

    def probability(self, seq):
        for i in range(1, len(seq)):
            pair = tuple(seq[i - 2 : i])
            yield (
                8 * self.bigram[seq[i - 1], seq[i]] + self.count[pair + (seq[i],)]
            ) / (8 + self.total[pair])

    def draw(self, prompt, rng):
        ids = list(prompt)
        for _ in range(T):
            p = 8 * self.bigram[ids[-1]].copy()
            p += np.array([self.count[ids[-2], ids[-1], j] for j in range(V)])
            p[START] = 0
            ids.append(int(np.argmax(np.log(p + 1e-35) + rng.gumbel(size=V))))
        return ids


def evaluation_batches(seqs, model):
    if "pair_queries" not in model:
        for ids, y, valid in windows(seqs):
            yield ids, y, valid, model
        return
    traces = None
    if "topics" in model:
        traces = [poem_state(s[None, :-1], model)[0] for s in seqs]
    for ids, y, valid, locations in indexed_chunks(seqs, WINDOW, WINDOW // 2):
        active = model
        if traces is not None:
            batch = np.zeros((*ids.shape, traces[0].shape[-1]), "f")
            for j, (k, left, n) in enumerate(locations):
                batch[j, :n] = traces[k][left : left + n]
            active = dict(model, trace=batch)
        yield ids, y, valid, active


def bits(seqs, model, pointer):
    total = 0
    for ids, y, valid, active in evaluation_batches(seqs, model):
        p, _ = distribution(ids, active, pointer, False)
        prob = np.take_along_axis(p, y[..., None], axis=-1)[..., 0]
        total -= np.log2(prob[valid].astype(float)).sum()
    return total


def grams(text, n):
    w = words(text)
    return zip(*(w[i:] for i in range(n)))


class Style:
    def __init__(self, train):
        counts = Counter(w for poem in train for w in words(poem))
        self.lexicon = set(counts)
        self.phrases = set(g for poem in train for g in grams(poem, 8))
        self.index = {
            w: i for i, (w, n) in enumerate(counts.most_common()[100:]) if n >= 4
        }
        # Independent line occurrence profiles. IDF downweights generic contexts.
        rows = [self.content(line) for poem in train for line in poem.splitlines()]
        indices = [(i, j) for i, row in enumerate(rows) for j in row]
        m = csr_matrix(
            (np.ones(len(indices)), tuple(zip(*indices))),
            shape=(len(rows), len(self.index)),
        )
        profile = (m.T @ m).toarray()
        profile *= np.log(len(rows) / np.maximum(1, profile.diagonal()))
        np.fill_diagonal(profile, 0)
        self.profile = profile / np.maximum(
            1, np.linalg.norm(profile, axis=1, keepdims=True)
        )

    def content(self, line):
        return {self.index[w] for w in words(line) if w in self.index}

    def similarity(self, a, b):
        if not a - b or not b - a:
            return None
        x = self.profile[list(a - b)].sum(0)
        y = self.profile[list(b - a)].sum(0)
        return x @ y / max(1e-12, np.linalg.norm(x) * np.linalg.norm(y))

    def report(self, samples):
        vocab = [w for s in samples for w in words(s)]
        lines = [[l for l in s.splitlines() if words(l)] for s in samples]
        pairs = [(a, b) for group in lines for a, b in zip(group, group[1:])]
        content = [[self.content(l) for l in group] for group in lines]
        rng = np.random.default_rng(197)

        def adjacent():
            return [
                v
                for group in content
                for a, b in zip(group, group[1:])
                if (v := self.similarity(a, b)) is not None
            ]

        original = adjacent()
        shuffled = []
        for _ in range(100):
            for group in content:
                rng.shuffle(group)
            sims = adjacent()
            if sims:
                shuffled.append(float(np.mean(sims)))
        phrases = [g for s in samples for g in grams(s, 8)]
        return dict(
            words=len(vocab),
            known_pct=100 * sum(w in self.lexicon for w in vocab) / len(vocab),
            words_per_line=len(vocab) / sum(map(len, lines)),
            pairs=len(pairs),
            parallel=sum(
                words(a)[:2] == words(b)[:2]
                and len(words(a)) >= 2
                and words(a) != words(b)
                for a, b in pairs
            ),
            repeated=sum(a == b for a, b in pairs),
            copied_8grams=sum(g in self.phrases for g in phrases),
            eligible=len(original),
            cosine=float(np.mean(original)) if original else None,
            shuffled_mean=float(np.mean(shuffled)) if shuffled else None,
            shuffled95=float(np.percentile(shuffled, 95)) if shuffled else None,
        )


def prior_middle(model):
    return {key: value for key, value in model.items() if key != "topics"}


def without_middle(model):
    out = model["out"].copy()
    out[1] = 0
    return dict(prior_middle(model), out=out)


def compare_heads(test, model):
    # Disable residual writes across both passes while holding the fitted readout fixed.
    scores = {}
    for name, enabled in (
        ("none", (0, 0, 0)),
        ("short_long", (1, 1, 0)),
        ("short_pair", (1, 0, 1)),
        ("long_pair", (0, 1, 1)),
        ("all", (1, 1, 1)),
    ):
        out = model["out"] * np.asarray(enabled, dtype="f")[:, None, None]
        scores[name] = bits(
            test, dict(model if enabled[1] else prior_middle(model), out=out), True
        ) / sum(len(s) - 1 for s in test)
    scores["prior_middle"] = bits(test, prior_middle(model), True) / sum(
        len(s) - 1 for s in test
    )
    # Preserve the value write and the same visible positions with flat attention.
    uniform = dict(model, pair_queries=np.zeros_like(model["pair_queries"]))
    scores["uniform_pair"] = bits(test, uniform, True) / sum(len(s) - 1 for s in test)
    return scores


def main():
    train, held = split()
    tok = Tokenizer.from_file(str(BUILD / "tokens.json"))
    seqs = [np.array(encode(tok, s)) for s in train]
    test = [np.array(encode(tok, s)) for s in held]
    chars = sum(map(len, held))
    style = Style(train)
    trigram = Trigram(seqs)
    loop = load("loop")
    results = {
        "held": style.report(held),
        "pairs": dict(
            rule=str(loop["pair_rule"]),
            total=int(loop["pair_total"]),
            distinct=int(loop["pair_distinct"]),
        ),
        "head_bits": compare_heads(test, loop),
    }
    print(results["head_bits"], flush=True)
    print("held", results["held"], flush=True)
    for name in ("bigram", "trigram", "loop", "no_pointer"):
        if name == "bigram":
            loss = -sum(np.log2(trigram.bigram[s[:-1], s[1:]]).sum() for s in test)
            draw = trigram.bigram_draw
        elif name == "trigram":
            loss = -sum(np.log2(list(trigram.probability(s))).sum() for s in test)
            draw = trigram.draw
        else:
            model = loop
            loss = bits(test, model, name != "no_pointer")
            draw = lambda prompt, rng: generate(
                prompt, model, rng, T, name != "no_pointer"
            )
        samples = []
        for i, text in enumerate(PROMPTS * 4):
            prompt = encode(tok, text)
            ids = draw(prompt, np.random.default_rng(9700 + i))
            samples.append(decode(tok, ids))
        (BUILD / (name + ".txt")).write_text("\n\n---\n\n".join(samples) + "\n")
        # Omit the supplied opening line and unfinished last line.
        complete = ["\n".join(s.split("\n")[1:-1]) for s in samples]
        results[name] = dict(bpc=loss / chars, **style.report(complete))
        print(name, results[name], flush=True)
    (BUILD.parent / "results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()

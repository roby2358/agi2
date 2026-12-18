"""Frequency-selected character n-grams with greedy longest matching."""

from collections import Counter


class NGramTokenizer:
    special = ("<PAD>", "<UNK>", "<BOS>", "<EOS>", "<|endoftext|>", "<|break|>")

    def __init__(self, n=4, limit=4096):
        if n < 1 or limit < len(self.special):
            raise ValueError("Invalid order or vocabulary limit")
        self.n = n
        self.limit = limit
        self.vocab = {}

    def chunks(self, text):
        import re

        return re.split("(" + "|".join(map(re.escape, self.special)) + ")", text)

    def fit(self, texts):
        counts = Counter()
        chars = set()
        for text in texts:
            for chunk in self.chunks(text):
                if chunk in self.special:
                    continue
                chars.update(chunk)
                for size in range(2, self.n + 1):
                    counts.update(
                        chunk[i : i + size] for i in range(len(chunk) - size + 1)
                    )
        units = list(self.special) + sorted(chars)
        if len(units) > self.limit:
            raise ValueError("Vocabulary limit cannot cover the alphabet")
        grams = sorted(
            (w for w, c in counts.items() if c >= 2 and w not in self.special),
            key=lambda w: (-counts[w], w),
        )
        units += grams[: self.limit - len(units)]
        self.vocab = {w: i for i, w in enumerate(units)}
        self.vocab_size = len(units)
        self.reverse_vocab = dict(enumerate(units))

    def encode(self, text):
        if not self.vocab:
            raise ValueError("Fit the tokenizer first")
        ids = []
        for chunk in self.chunks(text):
            if chunk in self.special:
                ids.append(self.vocab[chunk])
                continue
            i = 0
            while i < len(chunk):
                for width in range(min(self.n, len(chunk) - i), 0, -1):
                    part = chunk[i : i + width]
                    if part in self.vocab or width == 1:
                        break
                ids.append(self.vocab.get(part, self.vocab["<UNK>"]))
                i += width
        return ids

    def decode(self, ids):
        return "".join(self.reverse_vocab.get(i, "<UNK>") for i in ids)

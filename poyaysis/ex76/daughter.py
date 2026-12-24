"""PyTorch port of the "Daughter" character model that OpenAI's poetry sampler runs in JavaScript.

    from daughter import Daughter
    m = Daughter.load(".")            # folder with model.safetensors and config.json
    print(m.generate("~今夜的月", 80, temperature=0.85, seed=0))
"""
import json, os
import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def rms_norm(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


class Daughter:
    def __init__(self, weights, config, dtype=torch.float64):
        self.W = {k: v.to(dtype) for k, v in weights.items()}
        self.c, self.vocab = config["config"], config["vocab"]
        self.id = {ch: i for i, ch in enumerate(self.vocab)}
        W = self.W
        # every character: its own vector plus a projection of a fixed descriptor
        self.embed = (W["input.word"] + W["input.meaning"] @ W["descriptors"]).T
        self.unembed = (W["output.word"] + W["output.meaning"] @ W["descriptors"]).T

    @classmethod
    def load(cls, folder=".", dtype=torch.float64):
        config = json.load(open(os.path.join(folder, "config.json"), encoding="utf8"))
        return cls(load_file(os.path.join(folder, "model.safetensors")), config, dtype)

    def encode(self, text):
        return [self.id.get(ch, 1) for ch in text]          # 1 = unknown character

    def decode(self, ids):
        return "".join(self.vocab[i] for i in ids)

    def _scores(self, x, name, index):
        """Attention scores. The first half of a key comes from the character before."""
        W, T, half = self.W, x.shape[1], self.c["width"] // 2
        q, k = x @ W[name + ".q"].T, x @ W[name + ".k"].T
        k = torch.cat([F.pad(k[:, :-1, :half], (0, 0, 1, 0)), k[:, :, half:]], -1)
        s = q @ k.transpose(1, 2) / self.c["width"] ** 0.5 + W[f"position.{index}"][:T, :T]
        return s.masked_fill(~torch.ones(T, T, dtype=torch.bool, device=x.device).tril(), -torch.inf)

    def forward(self, ids, cache=None):
        """ids [batch, time <= 128] -> log-probabilities of the next character [batch, time, 384].
        Pass a dict as cache to get the hidden activations, attention patterns and the copy part."""
        W, c = self.W, self.c
        T = ids.shape[1]
        assert T <= c["period"], "at most 128 characters"
        x = self.embed[ids]
        for l in range(c["layers"]):
            h, add = rms_norm(x), 0
            for i in range(c["heads"]):
                n = f"layers.{l}.heads.{i}"
                a = self._scores(h, n, i).softmax(-1)
                add = add + a @ (h @ W[n + ".v"].T) @ W[n + ".o"].T
                if cache is not None: cache[n] = a
            x = x + add
            act = (rms_norm(x) @ W[f"layers.{l}.first"].T).relu()
            if cache is not None: cache[f"layers.{l}.mlp"] = act
            x = x + act @ W[f"layers.{l}.second"].T
        x = rms_norm(x)
        logits = x @ self.unembed.T + W["bias"][:T]
        both = torch.cat([logits, self._scores(x, "pointer", c["heads"])], -1).softmax(-1)
        p, copy = both[..., : c["vocab"]], both[..., c["vocab"] :]
        copied = torch.zeros_like(p).scatter_add_(2, ids[:, None, :].expand(-1, T, -1), copy)
        if cache is not None: cache["copy"] = copy
        return (p + copied).log()

    @torch.no_grad()
    def generate(self, text="~", n=80, temperature=0.85, seed=None):
        g = torch.Generator().manual_seed(seed) if seed is not None else None
        ids, window = self.encode(text), []
        for i in ids[:-1]: window = self._push(window, i)
        nxt = ids[-1]
        for _ in range(n):
            window = self._push(window, nxt)
            lp = self.forward(torch.tensor([window]))[0, -1]
            lp[1] = -torch.inf                              # never write the unknown character
            nxt = int(torch.multinomial((lp / temperature).softmax(-1), 1, generator=g))
            ids.append(nxt)
        return self.decode(ids)

    def _push(self, window, i):
        """When 128 characters are full, the sampler keeps the last 64 and goes on."""
        return (window[-(self.c["period"] // 2):] if len(window) == self.c["period"] else window) + [i]

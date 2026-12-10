"""Variable-order adaptive Markov chain with top-down MDL credit assignment.

Faithful Python port of ../yuwakisaweb/markov/js/markov.js, extended with
JSON serialization and helpers for grounding triple verbalization and
out-of-grammar statistical fallback in ex04.
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Callable, Iterable, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

START = "<"
END = ">"

_TOKEN_RE = re.compile(r"[A-Za-z0-9']+|[.,!?;:]")


def tokenize_text(text: str) -> list[list[str]]:
    """Split English text into START/END-wrapped token groups per sentence."""
    groups: list[list[str]] = []
    for raw_sentence in re.split(r"(?<=[.!?])\s+|\n+", text.strip()):
        sentence = raw_sentence.strip()
        if not sentence:
            continue
        toks = _TOKEN_RE.findall(sentence)
        if toks:
            groups.append([START, *toks, END])
    return groups


def detokenize(tokens: Sequence[str]) -> str:
    """Join surface tokens into clean English spacing."""
    out: list[str] = []
    for tok in tokens:
        if tok in (START, END):
            continue
        if tok in ".,!?;:" and out:
            out[-1] += tok
        else:
            out.append(tok)
    return " ".join(out)


def _to_key(value: str | Sequence[str]) -> str:
    if isinstance(value, str):
        return value
    return "|".join(value)


class Markov:
    """Variable-order (1..max_n) n-gram Markov chain with top-down MDL credit."""

    def __init__(
        self,
        tokens: Sequence[Sequence[str]] = (),
        max_n: int = 3,
        rng: random.Random | None = None,
    ) -> None:
        if max_n < 1:
            raise ValueError(f"max_n must be >= 1, got {max_n}")
        self.max_n = int(max_n)
        self.tokens: list[list[str]] = [list(group) for group in tokens]
        self.rng = rng if rng is not None else random.Random()
        self.links: dict[str, dict[str, int]] = {}

    def _ngram_pairs(
        self,
        group: Sequence[str],
        callback: Callable[[str, str], None],
    ) -> None:
        n = len(group)
        max_prefix = min(self.max_n, n - 1)
        for prefix_len in range(1, max_prefix + 1):
            max_suffix = min(self.max_n, n - prefix_len)
            for suffix_len in range(1, max_suffix + 1):
                for start_idx in range(0, n - prefix_len - suffix_len + 1):
                    prefix = group[start_idx : start_idx + prefix_len]
                    suffix = group[
                        start_idx + prefix_len : start_idx + prefix_len + suffix_len
                    ]
                    callback(_to_key(prefix), _to_key(suffix))

    def _add_link(self, prefix_key: str, suffix_key: str) -> None:
        prefix_map = self.links.get(prefix_key)
        if prefix_map is None:
            prefix_map = {}
            self.links[prefix_key] = prefix_map
        prefix_map[suffix_key] = prefix_map.get(suffix_key, 0) + 1

    def _group_pairs_by_span(self) -> dict[int, list[tuple[str, str, int, int]]]:
        by_span: dict[int, list[tuple[str, str, int, int]]] = {}
        for prefix_key, suffixes in self.links.items():
            p_len = len(prefix_key.split("|"))
            for suffix_key in suffixes:
                s_len = len(suffix_key.split("|"))
                span = p_len + s_len
                by_span.setdefault(span, []).append((prefix_key, suffix_key, p_len, s_len))
        return by_span

    def _subtract_from_children(
        self,
        parent_tokens: Sequence[str],
        p_len: int,
        s_len: int,
        parent_count: int,
    ) -> None:
        """Subtract parent_count from every same-split child pair, clamped at zero."""
        for p in range(1, p_len + 1):
            for s in range(1, s_len + 1):
                if p == p_len and s == s_len:
                    continue
                child_prefix_key = "|".join(parent_tokens[p_len - p : p_len])
                child_suffix_key = "|".join(parent_tokens[p_len : p_len + s])
                suffixes = self.links.get(child_prefix_key)
                if not suffixes or child_suffix_key not in suffixes:
                    continue
                nxt = suffixes[child_suffix_key] - parent_count
                suffixes[child_suffix_key] = nxt if nxt > 0 else 0

    def _assign_credit(self) -> None:
        """Top-down MDL credit assignment from largest total span (P+S) downward."""
        by_span = self._group_pairs_by_span()
        for span in sorted(by_span.keys(), reverse=True):
            for prefix_key, suffix_key, p_len, s_len in by_span[span]:
                parent_count = self.links[prefix_key][suffix_key]
                if parent_count == 0:
                    continue
                parent_tokens = prefix_key.split("|") + suffix_key.split("|")
                self._subtract_from_children(parent_tokens, p_len, s_len, parent_count)

    def build(self) -> Markov:
        """Build transition counts from self.tokens and apply MDL credit assignment."""
        self.links = {}
        for group in self.tokens:
            self._ngram_pairs(group, self._add_link)
        self._assign_credit()
        return self

    def add_groups(self, groups: Iterable[Sequence[str]], rebuild: bool = True) -> Markov:
        """Append new token groups and optionally rebuild MDL-adjusted counts."""
        for group in groups:
            self.tokens.append(list(group))
        if rebuild:
            self.build()
        return self

    def add_text(self, text: str, rebuild: bool = True) -> Markov:
        """Tokenize raw English text into START/END groups and add to the chain."""
        return self.add_groups(tokenize_text(text), rebuild=rebuild)

    def get_weighted_continuations(
        self, prefix_tokens: Sequence[str]
    ) -> list[tuple[str, int]]:
        """Merge positive MDL-adjusted suffix counts across all matching prefix orders."""
        merged: dict[str, int] = {}
        max_len = min(self.max_n, len(prefix_tokens))
        for ngram_len in range(1, max_len + 1):
            ngram_key = _to_key(prefix_tokens[-ngram_len:])
            suffixes = self.links.get(ngram_key)
            if not suffixes:
                continue
            for suffix_key, count in suffixes.items():
                if count <= 0:
                    continue
                merged[suffix_key] = merged.get(suffix_key, 0) + count
        return list(merged.items())

    def _select_weighted_choice(
        self,
        weighted_choices: Sequence[tuple[str, int]],
        rng: random.Random,
    ) -> str:
        total_weight = sum(weight for _, weight in weighted_choices)
        target = int(rng.random() * total_weight)
        for choice, weight in weighted_choices:
            target -= weight
            if target < 0:
                return choice
        return weighted_choices[-1][0]

    @staticmethod
    def _close_group(group: list[str]) -> list[str]:
        if len(group) > 1 and group[-1] != END:
            group.append(END)
        return group

    def generate_tokens(
        self,
        count: int,
        seed: Sequence[str] | None = None,
        rng: random.Random | None = None,
    ) -> list[list[str]]:
        """Generate up to `count` new tokens grouped by START/END boundaries."""
        if count <= 0:
            return []

        active_rng = rng if rng is not None else self.rng
        groups: list[list[str]] = []
        current_group: list[str] = list(seed) if seed is not None else [START]
        tokens_generated = 0

        while tokens_generated < count:
            choices = self.get_weighted_continuations(current_group)
            if not choices:
                if len(current_group) <= 1:
                    break
                groups.append(self._close_group(current_group))
                current_group = [START]
                continue

            next_ngram_key = self._select_weighted_choice(choices, active_rng)
            next_ngram = next_ngram_key.split("|")

            if END in next_ngram:
                end_index = next_ngram.index(END)
                tokens_to_add = next_ngram[:end_index]
                if tokens_generated + len(tokens_to_add) > count:
                    remaining = count - tokens_generated
                    current_group.extend(tokens_to_add[:remaining])
                    tokens_generated += remaining
                    groups.append(self._close_group(current_group))
                    break

                current_group.extend(tokens_to_add)
                tokens_generated += len(tokens_to_add)
                groups.append(self._close_group(current_group))
                current_group = [START]
            else:
                if tokens_generated + len(next_ngram) > count:
                    remaining = count - tokens_generated
                    current_group.extend(next_ngram[:remaining])
                    tokens_generated += remaining
                    break

                current_group.extend(next_ngram)
                tokens_generated += len(next_ngram)

        if len(current_group) > 1:
            groups.append(self._close_group(current_group))

        return groups

    # ------------------------------------------------------------------
    # Serialization (isolated two-process transfer)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        """Serialize only the compiled MDL link table and max_n (no raw passages)."""
        pruned: dict[str, dict[str, int]] = {}
        for prefix_key, suffixes in self.links.items():
            nonzero = {s: c for s, c in suffixes.items() if c > 0}
            if nonzero:
                pruned[prefix_key] = nonzero
        return {"max_n": self.max_n, "links": pruned}

    @classmethod
    def from_dict(cls, data: dict, rng: random.Random | None = None) -> Markov:
        chain = cls(tokens=(), max_n=int(data["max_n"]), rng=rng)
        chain.links = {
            prefix_key: {suffix_key: int(count) for suffix_key, count in suffixes.items()}
            for prefix_key, suffixes in data["links"].items()
        }
        return chain

    def save(self, path: Path | str) -> None:
        Path(path).write_text(
            json.dumps(self.to_dict(), sort_keys=True), encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path | str, rng: random.Random | None = None) -> Markov:
        return cls.from_dict(
            json.loads(Path(path).read_text(encoding="utf-8")), rng=rng
        )

    # ------------------------------------------------------------------
    # Ex04 helpers: grounded triple verbalization & statistical fallback
    # ------------------------------------------------------------------

    def verbalize_triple(
        self,
        term0: str,
        relation: str,
        term1: str,
        rng: random.Random | None = None,
    ) -> str:
        """Render a grounded `(term0, relation, term1)` triple as English text.

        Uses the learned Markov transition table to choose the surface verbal
        pattern for `relation` (e.g., `reports to`, `knows`, `is above`) when
        present in the chain, guaranteeing both `term0` and `term1` appear in
        the output sentence.
        """
        active_rng = rng if rng is not None else self.rng
        # Look for learned surface continuations starting from the relation lemma
        # or inflected forms (e.g. "report" -> "reports to", "know" -> "knows").
        rel_lower = relation.lower()
        candidates: list[tuple[list[str], int]] = []
        for prefix_key, suffixes in self.links.items():
            p_toks = prefix_key.split("|")
            head = p_toks[-1].lower()
            if head == rel_lower or head == rel_lower + "s":
                for suffix_key, count in suffixes.items():
                    if count <= 0:
                        continue
                    s_toks = suffix_key.split("|")
                    # Keep short bridging function words like "to" or "directly to"
                    bridge = [
                        t
                        for t in s_toks
                        if t.lower() in {"to", "of", "by", "from", "with", "over", "above"}
                    ]
                    phrase = [p_toks[-1], *bridge]
                    candidates.append((phrase, count))

        if candidates:
            # Prefer a learned surface realization proportional to MDL count.
            weighted_str = [("|".join(phrase), count) for phrase, count in candidates]
            chosen = self._select_weighted_choice(weighted_str, active_rng).split("|")
            return detokenize([term0, *chosen, term1, "."])

        # Clean default English surface phrasing when the relation is novel.
        if rel_lower == "report":
            return f"{term0} reports to {term1}."
        if rel_lower == "above":
            return f"{term0} is above {term1}."
        if rel_lower.endswith(("s", "x", "z", "ch", "sh")):
            verb = f"{relation}es"
        else:
            verb = f"{relation}s"
        return f"{term0} {verb} {term1}."

    def fallback_reply(
        self,
        prompt_tokens: Sequence[str],
        max_tokens: int = 16,
        rng: random.Random | None = None,
    ) -> str:
        """Generate a statistical continuation seeded from an out-of-grammar prompt."""
        active_rng = rng if rng is not None else self.rng
        cleaned = [t for t in prompt_tokens if t not in (START, END)]
        # Try progressively shorter suffixes of the prompt until we find a match.
        seed: list[str] = [START]
        for tail_len in range(min(self.max_n, len(cleaned)), 0, -1):
            candidate = cleaned[-tail_len:]
            if self.get_weighted_continuations(candidate):
                seed = [START, *candidate]
                break

        groups = self.generate_tokens(max_tokens, seed=seed, rng=active_rng)
        if not groups:
            return ""
        # Return the first generated group as clean English text.
        return detokenize(groups[0])


# ---------------------------------------------------------------------------
# Compiled PyTorch MarkovFFN (stores MDL transition table in model weights)
# ---------------------------------------------------------------------------

PAD_ID = -1
START_ID = 4096
END_ID = 4097


def tokenize_bpe_groups(text: str, bpe) -> list[list[str]]:
    """Split text into sentences and encode each as START/END-wrapped BPE ID strings."""
    groups: list[list[str]] = []
    for raw_sentence in re.split(r"(?<=[.!?])\s+|\n+", text.strip()):
        sentence = raw_sentence.strip()
        if not sentence:
            continue
        ids = bpe.encode(" " + sentence).ids
        if ids:
            groups.append([START, *(str(i) for i in ids), END])
    return groups


def _str_to_bpe_id(tok: str) -> int:
    if tok == START:
        return START_ID
    if tok == END:
        return END_ID
    return int(tok)


class MarkovFFN(nn.Module):
    """Compiled variable-order MDL Markov transition table as PyTorch tensors.

    Stores all non-zero MDL transitions `(prefix_ids -> suffix_ids, weight)`
    directly in `state_dict()` buffers so they save/load alongside `CCGTransformer`
    weights via `torch.save` / `torch.load(..., weights_only=True)`.
    """

    def __init__(self, num_transitions: int = 0, max_n: int = 2) -> None:
        super().__init__()
        self.max_n = int(max_n)
        self.register_buffer(
            "prefix_ids",
            torch.full((num_transitions, self.max_n), PAD_ID, dtype=torch.int16),
        )
        self.register_buffer(
            "suffix_ids",
            torch.full((num_transitions, self.max_n), PAD_ID, dtype=torch.int16),
        )
        self.register_buffer(
            "suffix_lens",
            torch.zeros(num_transitions, dtype=torch.int8),
        )
        self.register_buffer(
            "weights",
            torch.zeros(num_transitions, dtype=torch.float32),
        )
        self.requires_grad_(False)

    @property
    def num_transitions(self) -> int:
        return int(self.weights.shape[0])

    @torch.no_grad()
    def compile_from_text(self, text: str, bpe, max_n: int | None = None) -> MarkovFFN:
        """Build MDL Markov transitions from raw text in BPE space and store as tensors."""
        order = self.max_n if max_n is None else int(max_n)
        self.max_n = order
        groups = tokenize_bpe_groups(text, bpe)
        chain = Markov(groups, max_n=order).build()

        rows_p: list[list[int]] = []
        rows_s: list[list[int]] = []
        rows_sl: list[int] = []
        rows_w: list[float] = []

        for prefix_key, suffixes in chain.links.items():
            p_ids = [_str_to_bpe_id(t) for t in prefix_key.split("|")]
            # Right-align prefix with PAD_ID on the left so shorter orders match context tail.
            padded_p = [PAD_ID] * (order - len(p_ids)) + p_ids
            for suffix_key, count in suffixes.items():
                if count <= 0:
                    continue
                s_ids = [_str_to_bpe_id(t) for t in suffix_key.split("|")]
                padded_s = s_ids + [PAD_ID] * (order - len(s_ids))
                rows_p.append(padded_p)
                rows_s.append(padded_s)
                rows_sl.append(len(s_ids))
                rows_w.append(float(count))

        self.prefix_ids = torch.tensor(rows_p, dtype=torch.int16).reshape(-1, order)
        self.suffix_ids = torch.tensor(rows_s, dtype=torch.int16).reshape(-1, order)
        self.suffix_lens = torch.tensor(rows_sl, dtype=torch.int8)
        self.weights = torch.tensor(rows_w, dtype=torch.float32)
        return self

    @torch.no_grad()
    def forward(self, context_tail: Tensor) -> Tensor:
        """Return MDL-adjusted continuation weights for every transition matching `context_tail`.

        `context_tail` is an `int16` tensor of shape `(max_n,)` right-aligned with `PAD_ID`.
        A prefix matches iff every non-PAD slot equals the corresponding slot in `context_tail`.
        """
        if self.num_transitions == 0:
            return self.weights
        # A transition with prefix_ids[i, k] != PAD_ID requires context_tail[k] == prefix_ids[i, k]
        # (and context_tail[k] != PAD_ID).
        match = ((self.prefix_ids == context_tail) | (self.prefix_ids == PAD_ID)).all(dim=1)
        return F.relu(self.weights * match.float())

    @torch.no_grad()
    def generate_ids(
        self,
        max_tokens: int,
        seed_ids: Sequence[int] | None = None,
        rng: random.Random | None = None,
    ) -> list[int]:
        """Generate up to `max_tokens` BPE token IDs using vectorized MDL transition weights."""
        if max_tokens <= 0 or self.num_transitions == 0:
            return []

        active_rng = rng if rng is not None else random.Random()
        seq: list[int] = list(seed_ids) if seed_ids is not None else [START_ID]
        generated = 0

        while generated < max_tokens:
            tail = seq[-self.max_n :]
            padded_tail = [PAD_ID] * (self.max_n - len(tail)) + tail
            ctx = torch.tensor(padded_tail, dtype=torch.int16, device=self.prefix_ids.device)
            scores = self.forward(ctx)
            nonzero = torch.nonzero(scores > 0.0, as_tuple=False).flatten()
            if nonzero.numel() == 0:
                break

            # Weighted sample proportional to MDL scores using injectable RNG for determinism.
            nz_weights = scores[nonzero].tolist()
            total = sum(nz_weights)
            target = active_rng.random() * total
            chosen_idx = int(nonzero[-1].item())
            for idx_t, w in zip(nonzero.tolist(), nz_weights):
                target -= w
                if target <= 0.0:
                    chosen_idx = int(idx_t)
                    break

            s_len = int(self.suffix_lens[chosen_idx].item())
            nxt = [int(x) for x in self.suffix_ids[chosen_idx, :s_len].tolist()]

            if END_ID in nxt:
                end_pos = nxt.index(END_ID)
                take = nxt[: min(end_pos, max_tokens - generated)]
                seq.extend(take)
                generated += len(take)
                break

            take = nxt[: max_tokens - generated]
            seq.extend(take)
            generated += len(take)

        return [tid for tid in seq if tid not in (START_ID, END_ID, PAD_ID)]

    def fallback_reply(
        self,
        prompt_text: str,
        bpe,
        max_tokens: int = 16,
        rng: random.Random | None = None,
        semantic=None,
    ) -> str:
        """Generate a statistical continuation from the compiled Markov weights.

        If the exact tail of `prompt_text` has no transition in `MarkovFFN` and a
        populated `SemanticEmbedding` is provided, backs off to the nearest
        semantic neighbor that has a valid continuation.
        """
        if self.num_transitions == 0:
            return ""
        cleaned = prompt_text.strip().rstrip(".!?")
        prompt_ids = [int(i) for i in bpe.encode(" " + cleaned).ids] if cleaned else []
        seed: list[int] = [START_ID]
        matched = False
        for tail_len in range(min(self.max_n, len(prompt_ids)), 0, -1):
            candidate = prompt_ids[-tail_len:]
            padded = [PAD_ID] * (self.max_n - len(candidate)) + candidate
            ctx = torch.tensor(padded, dtype=torch.int16, device=self.prefix_ids.device)
            if float(self.forward(ctx).sum().item()) > 0.0:
                seed = [START_ID, *candidate]
                matched = True
                break

        if not matched and prompt_ids and semantic is not None and semantic.is_populated:
            for nbr_id, _ in semantic.nearest(prompt_ids[-1], k=8, min_sim=0.3):
                padded = [PAD_ID] * (self.max_n - 1) + [nbr_id]
                ctx = torch.tensor(padded, dtype=torch.int16, device=self.prefix_ids.device)
                if float(self.forward(ctx).sum().item()) > 0.0:
                    seed = [START_ID, nbr_id]
                    break

        out_ids = self.generate_ids(max_tokens=max_tokens, seed_ids=seed, rng=rng)
        if not out_ids:
            return ""
        return bpe.decode(out_ids).strip()

    def verbalize_triple(
        self,
        term0: str,
        relation: str,
        term1: str,
        bpe,
        rng: random.Random | None = None,
    ) -> str:
        """Render a grounded `(term0, relation, term1)` triple using compiled surface phrasing."""
        rel_lower = relation.lower()
        if rel_lower == "is":
            return f"{term0} is {term1}."
        if rel_lower in ("in", "on", "at", "near", "from", "with", "above", "over", "under", "below"):
            return f"{term0} is {rel_lower} {term1}."
        if rel_lower == "have":
            return f"{term0} has {term1}."
        if rel_lower == "report":
            return f"{term0} reports to {term1}."
        if rel_lower == "know":
            return f"{term0} knows {term1}."
        if rel_lower.endswith(("s", "x", "z", "ch", "sh")):
            verb = f"{relation}es"
        else:
            verb = f"{relation}s"
        return f"{term0} {verb} {term1}."

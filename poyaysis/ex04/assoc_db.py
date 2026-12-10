"""Key-value FFN slot memory storing open (term0, relation, term1) triples.

Every BPE token ID in [0, 4095] is encoded as an exact 12-bit bipolar code in
{-1, +1}^12. For any two token IDs a, b:
    code(a) . code(b) == 12   iff a == b
    code(a) . code(b) <= 10   iff a != b

An active FFN slot s storing (t0, r, t1) has:
    W_up[s]   = [code(t0), code(r), code(t1), -12.0]   (dim 37)
    b_up[s]   = +1.0                                    (-1000.0 if empty)
    W_down[:, s] = [code(t0), code(r), code(t1), 1.0]  (dim 37)

Given query x = [q0, qr, q1, k] where bound fields carry code(id), wildcard
fields carry 0, and k is the number of bound fields (1, 2, or 3):
    ReLU(W_up @ x + b_up)[s] == 1.0  iff slot s matches all k bound fields
                             == 0.0  otherwise.

All stored state lives strictly in the PyTorch module parameters (`state_dict`).
"""

from __future__ import annotations

from collections import deque
from typing import Iterable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

BITS = 12
VOCAB_LIMIT = 1 << BITS  # 4096
FIELD_DIM = BITS
TRIPLE_DIM = 3 * FIELD_DIM  # 36
FFN_DIM = TRIPLE_DIM + 1    # 37 (last dim = arity / match count)
EMPTY_BIAS = -1000.0


def encode_id(token_id: int) -> Tensor:
    """Encode an integer token ID in [0, 4095] as a {-1.0, +1.0}^12 vector."""
    tid = int(token_id)
    if tid < 0 or tid >= VOCAB_LIMIT:
        raise ValueError(f"Token ID {tid} out of range [0, {VOCAB_LIMIT - 1}]")
    bits = [(1.0 if (tid >> b) & 1 else -1.0) for b in range(BITS)]
    return torch.tensor(bits, dtype=torch.float32)


def decode_id(vec: Tensor) -> int:
    """Decode a {-1.0, +1.0}^12 vector back to its integer token ID."""
    tid = 0
    for b in range(BITS):
        if float(vec[b].item()) > 0.0:
            tid |= 1 << b
    return tid


class AssociativeMemoryFFN(nn.Module):
    """Exact thresholded ReLU key-value FFN storing (term0, rel, term1) triples."""

    def __init__(self, max_slots: int = 256) -> None:
        super().__init__()
        self.max_slots = int(max_slots)
        self.w_up = nn.Linear(FFN_DIM, self.max_slots, bias=True)
        self.w_down = nn.Linear(self.max_slots, FFN_DIM, bias=False)
        self.reset_memory()
        self.requires_grad_(False)

    @torch.no_grad()
    def reset_memory(self) -> None:
        self.w_up.weight.zero_()
        self.w_up.bias.fill_(EMPTY_BIAS)
        self.w_down.weight.zero_()

    def _build_query(
        self,
        term0: int | None = None,
        rel: int | None = None,
        term1: int | None = None,
    ) -> Tensor:
        x = torch.zeros(FFN_DIM, dtype=torch.float32)
        k = 0.0
        if term0 is not None:
            x[0:FIELD_DIM] = encode_id(term0)
            k += 1.0
        if rel is not None:
            x[FIELD_DIM : 2 * FIELD_DIM] = encode_id(rel)
            k += 1.0
        if term1 is not None:
            x[2 * FIELD_DIM : TRIPLE_DIM] = encode_id(term1)
            k += 1.0
        x[TRIPLE_DIM] = k
        return x

    def forward(self, query_vec: Tensor) -> tuple[Tensor, Tensor]:
        """Run the FFN layer: returns `(down_out, slot_activations)`."""
        hidden = F.relu(self.w_up(query_vec))
        out = self.w_down(hidden)
        return out, hidden

    def _active_slot_indices(self) -> list[int]:
        return [int(i) for i in torch.nonzero(self.w_up.bias > 0.0, as_tuple=False).flatten().tolist()]

    def _first_free_slot(self) -> int:
        free = torch.nonzero(self.w_up.bias <= 0.0, as_tuple=False).flatten()
        if free.numel() == 0:
            raise RuntimeError(f"AssociativeMemoryFFN is full ({self.max_slots} slots)")
        return int(free[0].item())

    @torch.no_grad()
    def _clear_slot(self, slot: int) -> None:
        self.w_up.weight[slot].zero_()
        self.w_up.bias[slot] = EMPTY_BIAS
        self.w_down.weight[:, slot].zero_()

    @torch.no_grad()
    def _write_slot(self, slot: int, term0: int, rel: int, term1: int) -> None:
        c0 = encode_id(term0)
        cr = encode_id(rel)
        c1 = encode_id(term1)
        self.w_up.weight[slot, 0:FIELD_DIM] = c0
        self.w_up.weight[slot, FIELD_DIM : 2 * FIELD_DIM] = cr
        self.w_up.weight[slot, 2 * FIELD_DIM : TRIPLE_DIM] = c1
        self.w_up.weight[slot, TRIPLE_DIM] = -float(FIELD_DIM)
        self.w_up.bias[slot] = 1.0

        self.w_down.weight[0:FIELD_DIM, slot] = c0
        self.w_down.weight[FIELD_DIM : 2 * FIELD_DIM, slot] = cr
        self.w_down.weight[2 * FIELD_DIM : TRIPLE_DIM, slot] = c1
        self.w_down.weight[TRIPLE_DIM, slot] = 1.0

    @torch.no_grad()
    def write_triple(
        self,
        term0: int,
        rel: int,
        term1: int,
        replace_subject_rel: bool = False,
    ) -> int:
        """Compile a `(term0, rel, term1)` triple into an FFN slot.

        Idempotent if the exact triple already exists. When `replace_subject_rel`
        is True, any prior slot with the same `(term0, rel)` is cleared first
        (supporting functional edits such as changing a manager assignment).
        """
        # Exact duplicate check via FFN forward pass.
        out, hidden = self.forward(self._build_query(term0=term0, rel=rel, term1=term1))
        if float(out[TRIPLE_DIM].item()) > 0.5:
            existing = int(torch.nonzero(hidden > 0.5, as_tuple=False).flatten()[0].item())
            return existing

        if replace_subject_rel:
            _, prev_hidden = self.forward(self._build_query(term0=term0, rel=rel))
            for idx in torch.nonzero(prev_hidden > 0.5, as_tuple=False).flatten().tolist():
                self._clear_slot(int(idx))

        slot = self._first_free_slot()
        self._write_slot(slot, term0, rel, term1)
        return slot

    @torch.no_grad()
    def write_batch(
        self,
        triples: Iterable[tuple[int, int, int]],
        replace_subject_rel: bool = False,
    ) -> None:
        for term0, rel, term1 in triples:
            self.write_triple(term0, rel, term1, replace_subject_rel=replace_subject_rel)

    def _decode_slot(self, slot: int) -> tuple[int, int, int]:
        col = self.w_down.weight[:, slot]
        return (
            decode_id(col[0:FIELD_DIM]),
            decode_id(col[FIELD_DIM : 2 * FIELD_DIM]),
            decode_id(col[2 * FIELD_DIM : TRIPLE_DIM]),
        )

    def list_triples(self) -> list[tuple[int, int, int]]:
        """Decode all active triples directly from the FFN weights."""
        return [self._decode_slot(s) for s in self._active_slot_indices()]

    def _matching_triples(
        self,
        term0: int | None = None,
        rel: int | None = None,
        term1: int | None = None,
    ) -> list[tuple[int, int, int]]:
        _, hidden = self.forward(self._build_query(term0=term0, rel=rel, term1=term1))
        slots = torch.nonzero(hidden > 0.5, as_tuple=False).flatten().tolist()
        return [self._decode_slot(int(s)) for s in slots]

    def query_object(
        self,
        term0: int,
        rel: int,
        direct_only: bool = False,
        transitive: bool = False,
        max_hops: int = 16,
    ) -> list[int]:
        """Answer `(term0, rel, ?)`, with cycle-safe multi-hop rollout if transitive."""
        direct = [t1 for _, _, t1 in self._matching_triples(term0=term0, rel=rel)]
        if direct_only or not transitive:
            return list(dict.fromkeys(direct))

        visited: list[int] = []
        seen: set[int] = {int(term0)}
        queue: deque[tuple[int, int]] = deque((t1, 1) for t1 in direct)
        while queue:
            node, depth = queue.popleft()
            if node in seen:
                continue
            seen.add(node)
            visited.append(node)
            if depth >= max_hops:
                continue
            for _, _, nxt in self._matching_triples(term0=node, rel=rel):
                if nxt not in seen:
                    queue.append((nxt, depth + 1))
        return visited

    def query_subject(
        self,
        rel: int,
        term1: int,
        direct_only: bool = False,
        transitive: bool = False,
        max_hops: int = 16,
    ) -> list[int]:
        """Answer `(?, rel, term1)`, with cycle-safe reverse rollout if transitive."""
        direct = [t0 for t0, _, _ in self._matching_triples(rel=rel, term1=term1)]
        if direct_only or not transitive:
            return list(dict.fromkeys(direct))

        visited: list[int] = []
        seen: set[int] = {int(term1)}
        queue: deque[tuple[int, int]] = deque((t0, 1) for t0 in direct)
        while queue:
            node, depth = queue.popleft()
            if node in seen:
                continue
            seen.add(node)
            visited.append(node)
            if depth >= max_hops:
                continue
            for prev, _, _ in self._matching_triples(rel=rel, term1=node):
                if prev not in seen:
                    queue.append((prev, depth + 1))
        return visited

    def query_relation(self, term0: int, term1: int) -> list[int]:
        """Answer `(term0, ?, term1)` — all relations directly linking term0 to term1."""
        rels = [r for _, r, _ in self._matching_triples(term0=term0, term1=term1)]
        return list(dict.fromkeys(rels))

    def verify(
        self,
        term0: int,
        rel: int,
        term1: int,
        direct_only: bool = False,
        transitive: bool = False,
    ) -> bool:
        """Answer yes/no `(term0, rel, term1)`."""
        if direct_only or not transitive:
            out, _ = self.forward(self._build_query(term0=term0, rel=rel, term1=term1))
            return bool(float(out[TRIPLE_DIM].item()) > 0.5)
        return int(term1) in self.query_object(
            term0, rel, direct_only=False, transitive=True
        )

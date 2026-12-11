"""Compile a LinGO-style TDL HPSG grammar into PyTorch transformer weights.

Reads reporting.tdl and the frozen Moby-Dick BPE vocabulary (tokenizer.json),
compiles the type hierarchy and lexicon deterministically into an nn.Module
(HPSGTransformer), folds parsed declarative facts into a dense FFN weight
matrix, and interrogates a fresh engine in an isolated subprocess.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from torch import Tensor, nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
DEFAULT_GRAMMAR = HERE / "reporting.tdl"
TOKENIZER_PATH = HERE.parent / "tokenizer.json"


# ---------------------------------------------------------------------------
# 1. TDL Parser & Type-Lattice Compiler
# ---------------------------------------------------------------------------


@dataclass
class TDLType:
    name: str
    parents: list[str] = field(default_factory=list)
    features: dict[str, object] = field(default_factory=dict)


@dataclass
class Grammar:
    types: dict[str, TDLType]
    cat_leaves: list[str]
    pred_leaves: list[str]
    entities: list[str]
    lexicon: dict[str, dict[str, object]]
    cat_bitvectors: dict[str, list[float]]

    def is_subtype(self, child: str, parent: str) -> bool:
        seen = set()
        stack = [child]
        while stack:
            current = stack.pop()
            if current == parent:
                return True
            if current in seen or current not in self.types:
                continue
            seen.add(current)
            stack.extend(self.types[current].parents)
        return False


def _tokenize_tdl(text: str) -> list[str]:
    cleaned = "\n".join(line.split(";", 1)[0] for line in text.splitlines())
    return re.findall(r':=|"[^"]*"|\[|\]|&|,|\.|[^\s\[\]&,."]+', cleaned)


def _merge_features(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _merge_features(merged[key], value)
        else:
            merged[key] = value
    return merged


def parse_tdl(path: Path = DEFAULT_GRAMMAR) -> Grammar:
    """Parse a TDL file, resolve inheritance, and compile type bitvectors."""
    tokens = _tokenize_tdl(path.read_text(encoding="utf-8"))
    pos = 0

    def parse_avm() -> dict[str, object]:
        nonlocal pos
        assert tokens[pos] == "["
        pos += 1
        avm: dict[str, object] = {}
        while tokens[pos] != "]":
            attr = tokens[pos]
            pos += 1
            if tokens[pos] == "[":
                val: object = parse_avm()
            elif tokens[pos].startswith('"') and tokens[pos].endswith('"'):
                val = tokens[pos][1:-1]
                pos += 1
            else:
                val = tokens[pos]
                pos += 1
            avm[attr] = val
            if tokens[pos] == ",":
                pos += 1
        pos += 1  # consume ']'
        return avm

    raw: dict[str, TDLType] = {}
    while pos < len(tokens):
        name = tokens[pos]
        pos += 1
        if tokens[pos] != ":=":
            raise ValueError(f"Expected ':=' after {name}, got {tokens[pos]!r}")
        pos += 1
        parents: list[str] = []
        features: dict[str, object] = {}
        while tokens[pos] != ".":
            if tokens[pos] == "[":
                features = _merge_features(features, parse_avm())
            elif tokens[pos] == "&":
                pos += 1
            else:
                parents.append(tokens[pos])
                pos += 1
        pos += 1  # consume '.'
        raw[name] = TDLType(name=name, parents=parents, features=features)

    # Resolve inherited feature structures.
    resolved_cache: dict[str, dict[str, object]] = {}

    def resolve(name: str) -> dict[str, object]:
        if name in resolved_cache:
            return resolved_cache[name]
        if name not in raw:
            return {}
        merged: dict[str, object] = {}
        for parent in raw[name].parents:
            merged = _merge_features(merged, resolve(parent))
        merged = _merge_features(merged, raw[name].features)
        resolved_cache[name] = merged
        return merged

    for name in raw:
        raw[name].features = resolve(name)

    def children_of(parent: str) -> list[str]:
        return [t.name for t in raw.values() if parent in t.parents]

    def leaves_under(root: str) -> list[str]:
        leaves: list[str] = []

        def walk(node: str) -> None:
            kids = children_of(node)
            if not kids:
                if node not in leaves:
                    leaves.append(node)
            else:
                for kid in kids:
                    walk(kid)

        walk(root)
        return leaves

    cat_leaves = leaves_under("cat")
    pred_leaves = [p for p in leaves_under("pred") if p != "none_rel"]

    # Downward-closed bitvector encoding: unifying two types is elementwise AND.
    cat_bitvectors: dict[str, list[float]] = {}
    for name in raw:
        vec = [
            1.0 if _is_subtype(raw, leaf, name) else 0.0
            for leaf in cat_leaves
        ]
        if any(vec):
            cat_bitvectors[name] = vec

    lexicon: dict[str, dict[str, object]] = {}
    entities: list[str] = []
    for entry in raw.values():
        stem = entry.features.get("STEM")
        if isinstance(stem, str):
            lexicon[stem] = entry.features
            if entry.features.get("HEAD") == "entity_noun":
                entities.append(stem)

    return Grammar(
        types=raw,
        cat_leaves=cat_leaves,
        pred_leaves=pred_leaves,
        entities=entities,
        lexicon=lexicon,
        cat_bitvectors=cat_bitvectors,
    )


def _is_subtype(types: dict[str, TDLType], child: str, parent: str) -> bool:
    seen = set()
    stack = [child]
    while stack:
        cur = stack.pop()
        if cur == parent:
            return True
        if cur in seen or cur not in types:
            continue
        seen.add(cur)
        stack.extend(types[cur].parents)
    return False


# ---------------------------------------------------------------------------
# 2. TDL -> PyTorch HPSG Transformer Compiler
# ---------------------------------------------------------------------------


class HPSGTransformer(nn.Module):
    """Analytically compiled HPSG parser + FFN weight-folding fact engine.

    All embedding, attention, and MLP weights are constructed deterministically
    from a TDL grammar file and the frozen BPE tokenizer. At inference time,
    forward() operates purely on BPE token IDs and compiled PyTorch tensors.
    """

    def __init__(
        self,
        grammar_path: Path = DEFAULT_GRAMMAR,
        tokenizer_path: Path = TOKENIZER_PATH,
    ):
        super().__init__()
        self.grammar = parse_tdl(grammar_path)
        self.bpe = Tokenizer.from_file(str(tokenizer_path))

        g = self.grammar
        self.num_cats = len(g.cat_leaves)
        self.num_entities = len(g.entities)
        self.num_preds = len(g.pred_leaves)
        self.mem_dim = self.num_preds * self.num_entities

        # Embedding layout: [CAT | ENTITY | PRED | ROLE_INV | TRANS | POL_NEG | SF_QUES | CLAUSE_END]
        self.cat_slice = slice(0, self.num_cats)
        self.ent_slice = slice(self.num_cats, self.num_cats + self.num_entities)
        pred_start = self.ent_slice.stop
        self.pred_slice = slice(pred_start, pred_start + self.num_preds)
        self.role_inv_idx = self.pred_slice.stop
        self.trans_idx = self.role_inv_idx + 1
        self.pol_neg_idx = self.trans_idx + 1
        self.sf_ques_idx = self.pol_neg_idx + 1
        self.clause_end_idx = self.sf_ques_idx + 1
        self.embed_dim = self.clause_end_idx + 1

        vocab_size = self.bpe.get_vocab_size()
        self.embedding = nn.Embedding(vocab_size, self.embed_dim)
        self.register_buffer("known_token", torch.zeros(vocab_size, dtype=torch.bool))

        # Compiled HPSG stick-breaking attention projections (Tan et al., ICLR 2025).
        # Q and K operate in type-lattice space with a compiled CLAUSE_END barrier.
        self.stick_scale = 30.0
        self.q_subj = nn.Linear(self.embed_dim, self.num_cats, bias=False)
        self.q_comp = nn.Linear(self.embed_dim, self.num_cats, bias=False)
        self.q_wh = nn.Linear(self.embed_dim, self.num_cats, bias=False)
        self.q_neg = nn.Linear(self.embed_dim, self.num_cats, bias=False)
        self.q_direct = nn.Linear(self.embed_dim, self.num_cats, bias=False)
        self.q_be = nn.Linear(self.embed_dim, self.num_cats, bias=False)
        self.q_by = nn.Linear(self.embed_dim, self.num_cats, bias=False)
        self.q_ques = nn.Linear(self.embed_dim, 2, bias=False)

        self.k_cat = nn.Linear(self.embed_dim, self.num_cats, bias=False)
        self.k_ques = nn.Linear(self.embed_dim, 2, bias=False)

        self.v_entity = nn.Linear(self.embed_dim, self.num_entities, bias=False)
        self.v_cat_one = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_neg = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_ques_left = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_ques_right = nn.Linear(self.embed_dim, 1, bias=False)

        # Fact memory FFN layer: filled by folding compiled reader activations.
        self.memory = nn.Linear(self.mem_dim, self.mem_dim, bias=False)

        self._compile_from_tdl()
        self.requires_grad_(False)

    @torch.no_grad()
    def _compile_from_tdl(self) -> None:
        g = self.grammar
        for p in self.parameters():
            p.zero_()

        entity_index = {name: i for i, name in enumerate(g.entities)}
        pred_index = {name: i for i, name in enumerate(g.pred_leaves)}

        # 1. Compile lexicon -> embedding matrix indexed by frozen BPE token IDs.
        for stem, feats in g.lexicon.items():
            surface = stem if stem in ".?," else " " + stem
            ids = self.bpe.encode(surface).ids
            if len(ids) != 1:
                raise ValueError(f"TDL lexicon stem {stem!r} is not a single BPE token: {ids}")
            tok_id = ids[0]
            self.known_token[tok_id] = True

            row = self.embedding.weight[tok_id]
            head = str(feats["HEAD"])
            row[self.cat_slice] = torch.tensor(g.cat_bitvectors[head])

            if stem in entity_index:
                row[self.ent_slice.start + entity_index[stem]] = 1.0

            cont = feats.get("CONT", {})
            assert isinstance(cont, dict)
            pred = str(cont.get("PRED", "none_rel"))
            if pred in pred_index:
                row[self.pred_slice.start + pred_index[pred]] = 1.0
            if cont.get("ROLE") == "inverse":
                row[self.role_inv_idx] = 1.0
            if cont.get("TRANS") == "trans":
                row[self.trans_idx] = 1.0
            if cont.get("POL") == "neg":
                row[self.pol_neg_idx] = 1.0
            if cont.get("SF") == "ques":
                row[self.sf_ques_idx] = 1.0
            if g.is_subtype(head, "punct"):
                row[self.clause_end_idx] = 1.0

        # 2. Compile HPSG schemata -> stick-breaking attention Q/K/V weights.
        def type_vec(name: str) -> Tensor:
            return torch.tensor(g.cat_bitvectors[name])

        ones_cat = torch.ones(self.num_cats)
        punct_cat = type_vec("punct")
        pred_head = type_vec("pred_head")
        v_part = type_vec("v_part")
        m = self.stick_scale

        def stick_q(target_name: str, source_vec: Tensor) -> Tensor:
            # Query produces +M on target_cat or punct (breaking the stick at matches
            # and clause boundaries) and -M on all other tokens (and on non-source rows).
            target_or_barrier = torch.minimum(ones_cat, type_vec(target_name) + punct_cat)
            signed_target = 2.0 * target_or_barrier - ones_cat
            return m * (
                torch.outer(signed_target, source_vec)
                - torch.outer(ones_cat, ones_cat - source_vec)
            )

        self.q_subj.weight[:, self.cat_slice] = stick_q("entity_noun", pred_head)
        self.q_comp.weight[:, self.cat_slice] = stick_q("entity_noun", pred_head)
        self.q_wh.weight[:, self.cat_slice] = stick_q("wh_noun", pred_head)
        self.q_neg.weight[:, self.cat_slice] = stick_q("adv_neg", pred_head)
        self.q_direct.weight[:, self.cat_slice] = stick_q("adv_direct", pred_head)
        self.q_be.weight[:, self.cat_slice] = stick_q("aux_be", v_part)
        self.q_by.weight[:, self.cat_slice] = stick_q("prep_by", v_part)

        # QUES matches SF_QUES or CLAUSE_END: k_ques = [SF_QUES + CLAUSE_END, 1],
        # so q_ques = (+2M, -M) on pred_head yields {-M, +M, +3M} and (0, -M) elsewhere.
        self.q_ques.weight[0, self.cat_slice] = 2.0 * m * pred_head
        self.q_ques.weight[1, self.cat_slice] = -m * ones_cat

        self.k_cat.weight[:, self.cat_slice] = torch.eye(self.num_cats)
        self.k_ques.weight[0, self.sf_ques_idx] = 1.0
        self.k_ques.weight[0, self.clause_end_idx] = 1.0
        self.k_ques.weight[1, self.cat_slice] = 1.0

        self.v_entity.weight[:, self.ent_slice] = torch.eye(self.num_entities)
        # Non-punct indicator so CLAUSE_END tokens break the stick with zero value.
        self.v_cat_one.weight[0, self.cat_slice] = ones_cat - punct_cat
        self.v_neg.weight[0, self.pol_neg_idx] = 1.0
        # Leftward QUES ignores previous clauses' '?' (punct_ques) while breaking on it;
        # rightward QUES reads the current clause's closing '?'.
        self.v_ques_left.weight[0, self.sf_ques_idx] = 1.0
        self.v_ques_left.weight[0, self.cat_slice] = -type_vec("punct_ques")
        self.v_ques_right.weight[0, self.sf_ques_idx] = 1.0

    @staticmethod
    def _stick_breaking_attention(q: Tensor, k: Tensor, v: Tensor, direction: str) -> Tensor:
        """Tan et al. (ICLR 2025) stick-breaking attention in log-space.

        Leftward (causal, i < j):
            A[j, i] = beta[j, i] * prod_{i < m < j} (1 - beta[j, m]),  beta = sigmoid(q @ k.T)
        Rightward (anti-causal, i > j):
            A[j, i] = beta[j, i] * prod_{j < m < i} (1 - beta[j, m])
        """
        seq_len = q.size(0)
        logits = q @ k.T
        log_beta = F.logsigmoid(logits)
        log_1m_beta = F.logsigmoid(-logits)

        if direction == "left":
            mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device), diagonal=-1)
            masked_1m = log_1m_beta.masked_fill(~mask, 0.0)
            rev = masked_1m.flip(-1)
            cum_1m = (rev.cumsum(-1) - rev).flip(-1)
        elif direction == "right":
            mask = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device), diagonal=1)
            masked_1m = log_1m_beta.masked_fill(~mask, 0.0)
            cum_1m = masked_1m.cumsum(-1) - masked_1m
        else:
            raise ValueError(f"Unsupported stick-breaking direction: {direction!r}")

        log_attn = log_beta + cum_1m
        attn = torch.where(mask, log_attn.exp(), torch.zeros_like(log_attn))
        return attn @ v

    def tokenize(self, text: str) -> Tensor:
        ids = self.bpe.encode(" " + text.strip()).ids
        tensor = torch.tensor(ids, dtype=torch.long)
        if not self.known_token[tensor].all():
            bad = [self.bpe.decode([i]) for i in ids if not self.known_token[i]]
            raise ValueError(f"Tokens outside TDL lexicon: {bad}")
        return tensor

    def encode(self, ids: Tensor) -> dict[str, Tensor]:
        """Run the compiled HPSG stick-breaking attention + unification MLP over raw BPE IDs."""
        x = self.embedding(ids)
        sb = self._stick_breaking_attention

        # HPSG type-unification stick-breaking heads (no positional embeddings or
        # explicit clause masks: CLAUSE_END tokens break the remaining stick to 0).
        k_cat = self.k_cat(x)
        k_ques = self.k_ques(x)
        v_ent = self.v_entity(x)
        v_one = self.v_cat_one(x)
        v_neg = self.v_neg(x)

        subj_ent = sb(self.q_subj(x), k_cat, v_ent, "left")
        comp_ent = sb(self.q_comp(x), k_cat, v_ent, "right")
        has_wh = sb(self.q_wh(x), k_cat, v_one, "left").clamp_max(1)
        has_neg = (
            sb(self.q_neg(x), k_cat, v_neg, "left")
            + sb(self.q_neg(x), k_cat, v_neg, "right")
        ).clamp_max(1)
        has_direct = (
            sb(self.q_direct(x), k_cat, v_one, "left")
            + sb(self.q_direct(x), k_cat, v_one, "right")
        ).clamp_max(1)
        has_be = sb(self.q_be(x), k_cat, v_one, "left").clamp_max(1)
        has_by = sb(self.q_by(x), k_cat, v_one, "right").clamp_max(1)
        has_ques = (
            sb(self.q_ques(x), k_ques, self.v_ques_left(x), "left")
            + sb(self.q_ques(x), k_ques, self.v_ques_right(x), "right")
        ).clamp_max(1)

        # HPSG unification & role-linking ReLU gates.
        pred = x[:, self.pred_slice]
        is_pred = pred.sum(-1, keepdim=True).clamp_max(1)
        role_inv = x[:, self.role_inv_idx : self.role_inv_idx + 1]
        is_trans = F.relu(x[:, self.trans_idx : self.trans_idx + 1] - has_direct)

        # Passive voice (aux_be left + prep_by right on v_part) flips ROLE_INV via XOR.
        is_passive = F.relu(has_be + has_by - 1)
        eff_inv = F.relu(role_inv - is_passive) + F.relu(is_passive - role_inv)

        # Filler-gap (SLASH) resolution for wh-extraction.
        has_subj = subj_ent.sum(-1, keepdim=True).clamp_max(1)
        has_comp = comp_ent.sum(-1, keepdim=True).clamp_max(1)
        wh_left = F.relu(has_wh - has_subj)
        wh_right = F.relu(has_wh + has_subj - has_comp - 1)

        arg_l = torch.cat((subj_ent.clamp_max(1), wh_left), dim=-1)
        arg_r = torch.cat((comp_ent.clamp_max(1), wh_right), dim=-1)

        # Exact conditional argument swap when eff_inv == 1.
        arg1 = F.relu(arg_l - eff_inv) + F.relu(arg_r + eff_inv - 1)
        arg2 = F.relu(arg_r - eff_inv) + F.relu(arg_l + eff_inv - 1)

        is_fact = F.relu(is_pred - has_ques - has_neg)
        is_query = F.relu(is_pred + has_ques - 1)

        return {
            "pred": pred,
            "arg1": arg1,
            "arg2": arg2,
            "is_fact": is_fact,
            "is_query": is_query,
            "is_passive": is_passive,
            "is_trans": is_trans,
            "has_neg": has_neg,
        }

    def compile_facts(self, text: str) -> Tensor:
        """Read English statements and fold positive facts into a dense FFN weight matrix."""
        state = self.encode(self.tokenize(text))
        pred = state["pred"]  # (L, P)
        arg1 = state["arg1"][:, : self.num_entities]  # (L, E)
        arg2 = state["arg2"][:, : self.num_entities]  # (L, E)
        gate = state["is_fact"]  # (L, 1)

        # Exact bilinear tensor product PRED (x) ARG via 1-layer ReLU.
        keys = F.relu(pred[:, :, None] + arg1[:, None, :] + gate[:, :, None] - 2).flatten(1)
        vals = F.relu(pred[:, :, None] + arg2[:, None, :] + gate[:, :, None] - 2).flatten(1)
        return (vals.T @ keys).clamp_max(1).contiguous()

    def _reach(self, query: Tensor, transitive: bool, backward: bool = False) -> Tensor:
        """Apply self.memory once (direct) or iterate for transitive reachability."""
        weight = self.memory.weight.T if backward else self.memory.weight
        step = (weight @ query).clamp_max(1)
        reach = step
        if transitive:
            for _ in range(self.num_entities - 1):
                step = (weight @ step).clamp_max(1)
                reach = torch.maximum(reach, step)
        return reach

    def forward(self, ids: Tensor) -> dict[str, object]:
        """Parse a single English question and answer it from self.memory."""
        state = self.encode(ids)
        gate = state["is_query"]
        if int(gate.sum().item()) != 1:
            raise ValueError(f"Expected exactly one question clause, found {int(gate.sum().item())}")

        pred = (state["pred"] * gate).sum(0)  # (P,)
        arg1 = (state["arg1"] * gate).sum(0)  # (E + 1,)
        arg2 = (state["arg2"] * gate).sum(0)  # (E + 1,)
        transitive = bool((state["is_trans"] * gate).sum().item() > 0.5)

        wh1 = bool(arg1[-1].item() > 0.5)
        wh2 = bool(arg2[-1].item() > 0.5)

        q1 = F.relu(pred[:, None] + arg1[: self.num_entities][None, :] - 1).flatten()
        q2 = F.relu(pred[:, None] + arg2[: self.num_entities][None, :] - 1).flatten()

        if wh2 and not wh1:
            scores = self._reach(q1, transitive=transitive).view(self.num_preds, self.num_entities).sum(0)
            matches = [self.grammar.entities[i] for i in torch.nonzero(scores > 0.5, as_tuple=True)[0]]
            return {"kind": "wh", "answers": matches}

        if wh1 and not wh2:
            scores = self._reach(q2, transitive=transitive, backward=True).view(self.num_preds, self.num_entities).sum(0)
            matches = [self.grammar.entities[i] for i in torch.nonzero(scores > 0.5, as_tuple=True)[0]]
            return {"kind": "wh", "answers": matches}

        if not wh1 and not wh2:
            hit = bool((self._reach(q1, transitive=transitive) @ q2).item() > 0.5)
            return {"kind": "polar", "answer": hit}

        raise ValueError("Unsupported double-wh question")

    def ask(self, question: str) -> dict[str, object]:
        return self(self.tokenize(question))


# ---------------------------------------------------------------------------
# 3. Isolated Read -> Fold -> Interrogate Experiment
# ---------------------------------------------------------------------------


def build_scenarios():
    """Diverse English phrasings (active, passive, converse, modifiers, negation, 2 relations)."""
    original_facts = " ".join([
        "The brave first mate Starbuck always reports directly to Captain Ahab.",
        "Stubb is under the old captain Ahab.",
        "Ahab commanded Flask.",
        "Queequeg was commanded by Starbuck.",
        "Stubb is above the bold sailor Tashtego.",
        "Daggoo followed Flask.",
        "Starbuck does not report to Stubb.",
        "Ahab is never under Starbuck.",
        "The quiet sailor Ishmael still knows Queequeg.",
        "Ishmael does not know Ahab.",
    ])

    # Edit Starbuck's manager from Ahab to Stubb (using passive voice) and add Ishmael->Ahab.
    edited_facts = " ".join([
        "The brave first mate Starbuck was commanded by Stubb.",
        "Stubb is under the old captain Ahab.",
        "Ahab commanded Flask.",
        "Queequeg was commanded by Starbuck.",
        "Stubb is above the bold sailor Tashtego.",
        "Daggoo followed Flask.",
        "Starbuck does not report to Ahab.",
        "The quiet sailor Ishmael still knows Queequeg.",
        "Ishmael knows Ahab.",
    ])

    # (question, expected_original, expected_blank, expected_edited)
    probes = [
        # Wh-object & filler-gap paraphrases for Starbuck's manager (1-hop vs transitive)
        ("Who does Starbuck report directly to?", ["Ahab"], [], ["Stubb"]),
        ("Who does the brave first mate Starbuck report directly to?", ["Ahab"], [], ["Stubb"]),
        ("Who is Starbuck under?", ["Ahab"], [], ["Ahab", "Stubb"]),
        ("Who was Starbuck commanded by?", ["Ahab"], [], ["Ahab", "Stubb"]),
        # Wh-subject converse paraphrases for Starbuck's manager (transitive)
        ("Who is above Starbuck?", ["Ahab"], [], ["Ahab", "Stubb"]),
        ("Who commanded the first mate Starbuck?", ["Ahab"], [], ["Ahab", "Stubb"]),
        # Polar yes/no paraphrases (direct vs transitive)
        ("Does Starbuck report directly to Ahab?", True, False, False),
        ("Is Ahab above Starbuck?", True, False, True),
        ("Is Starbuck commanded by Stubb?", False, False, True),
        ("Does Stubb command Starbuck?", False, False, True),
        # Multi-hop transitive chains vs direct-only queries
        ("Who does Queequeg report directly to?", ["Starbuck"], [], ["Starbuck"]),
        ("Who is above Queequeg?", ["Ahab", "Starbuck"], [], ["Ahab", "Starbuck", "Stubb"]),
        ("Is Ahab over Queequeg?", True, False, True),
        ("Does Queequeg report directly to Ahab?", False, False, False),
        ("Who is above Tashtego?", ["Ahab", "Stubb"], [], ["Ahab", "Stubb"]),
        ("Does Daggoo report directly to Flask?", True, False, True),
        ("Who was commanded by Starbuck?", ["Queequeg"], [], ["Queequeg"]),
        # Negated distractor must NOT be compiled into weights
        ("Does Ahab report to Starbuck?", False, False, False),
        # Second semantic relation (know_rel) is non-transitive and separate from report_rel
        ("Who does Ishmael know?", ["Queequeg"], [], ["Ahab", "Queequeg"]),
        ("Does Ishmael know Queequeg?", True, False, True),
        ("Does Ishmael report to Queequeg?", False, False, False),
        ("Does Ishmael know Ahab?", False, False, True),
    ]
    return original_facts, edited_facts, probes


@torch.inference_mode()
def _worker(phase: str, folder: Path) -> None:
    torch.set_num_threads(1)
    payload = json.load(sys.stdin)
    if phase == "read":
        for name, text in payload.items():
            reader = HPSGTransformer().eval()
            torch.save(reader.compile_facts(text), folder / f"{name}.pt")
    elif phase == "ask":
        results = {}
        for cond in ("original", "blank", "edited"):
            engine = HPSGTransformer().eval()
            if cond != "blank":
                engine.memory.weight.copy_(torch.load(folder / f"{cond}.pt", weights_only=True))
            cond_out = []
            for q in payload:
                res = engine.ask(q)
                cond_out.append(sorted(res["answers"]) if res["kind"] == "wh" else res["answer"])
            results[cond] = cond_out
        print(json.dumps(results))
    else:
        raise ValueError(phase)


def experiment() -> None:
    original, edited, probes = build_scenarios()
    questions = [q for q, _, _, _ in probes]
    with TemporaryDirectory() as tmp:
        cmd = [sys.executable, __file__]
        for phase, payload in (
            ("read", {"original": original, "edited": edited}),
            ("ask", questions),
        ):
            proc = subprocess.run(
                cmd + [phase, tmp],
                input=json.dumps(payload),
                text=True,
                capture_output=True,
            )
            if proc.returncode:
                raise RuntimeError(proc.stderr)
        answers = json.loads(proc.stdout)

    counts = Counter()
    for i, (q, exp_orig, exp_blank, exp_edit) in enumerate(probes):
        got = (answers["original"][i], answers["blank"][i], answers["edited"][i])
        expected = (exp_orig, exp_blank, exp_edit)
        if got != expected:
            raise AssertionError(f"Mismatch on {q!r}: got {got}, expected {expected}")
        counts["probes verified"] += 1
        counts["changed by edit"] += got[0] != got[2]

    g = parse_tdl()
    print(
        f"Compiled {DEFAULT_GRAMMAR.name} "
        f"({len(g.types)} TDL types, {len(g.lexicon)} lexicon entries, "
        f"{len(g.pred_leaves)} relations) into HPSGTransformer weights"
    )
    for label, value in counts.items():
        print(f"{label}: {value}")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        experiment()
    else:
        _worker(sys.argv[1], Path(sys.argv[2]))

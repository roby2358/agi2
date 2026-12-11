"""Unified compiled two-way HPSG/TDL stochastic parrot transformer (ex06).

Compiles parrot.tdl into a single PyTorch nn.Module with zero gradient steps:
  1. Forward HPSG parser using Tan et al. (ICLR 2025) stick-breaking attention
     (no LayerNorm, no positional embeddings, implicit CLAUSE_END barriers).
     Supports open-vocabulary nouns & verbs, active/passive voice, yes/no and
     wh-questions, and multi-sentence inputs.
  2. In-transformer question detection & gated associative triple memory
     (zero Python `if is_question` branching: write gating and QA vs. Parrot
     routing are computed purely in tensor arithmetic inside forward()).
  3. In-transformer random-integer selector: takes seed_int (0..maxInt) as a
     tensor input to choose pivot (subject vs. object), matching fact (with
     automatic fallback + passive inversion if the chosen pivot has no
     outgoing facts yet), and response mode (active statement, passive
     statement, or yes/no / wh-question).
  4. Reverse HPSG/TDL realizer: compiled directly from the realization-rule
     entries in parrot.tdl to emit grammatical English token sequences.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from morphology import inflect_verb, lemmatize_verb

EX06_DIR = Path(__file__).resolve().parent
DEFAULT_GRAMMAR = EX06_DIR / "parrot.tdl"
DEFAULT_WEIGHTS = EX06_DIR / "parrot_weights.pt"

MAX_VOCAB = 512
MAX_MEM_FACTS = 256
MAX_OUT_SLOTS = 6


# ---------------------------------------------------------------------------
# 1. LinGO-style TDL Parser (two-way: lexicon + type hierarchy + realization)
# ---------------------------------------------------------------------------


@dataclass
class TDLType:
    name: str
    parents: list[str]
    features: dict[str, object]


@dataclass
class TwoWayGrammar:
    types: dict[str, TDLType]
    cat_leaves: list[str]
    cat_bitvectors: dict[str, list[float]]
    lexicon: dict[str, dict[str, object]]
    gen_modes: list[str]
    slot_fillers: list[str]
    realization_rules: dict[str, list[str]]


def _tokenize_tdl(text: str) -> list[str]:
    lines = [line.split(";", 1)[0] for line in text.splitlines()]
    cleaned = "\n".join(lines)
    pattern = re.compile(r':=|"[^"]*"|\[|\]|&|,|\.|[^\s\[\]&,.:"]+')
    return pattern.findall(cleaned)


def _merge_features(base: dict[str, object], override: dict[str, object]) -> dict[str, object]:
    out = dict(base)
    for k, v in override.items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge_features(out[k], v)
        else:
            out[k] = v
    return out


def _is_subtype(types: dict[str, TDLType], child: str, parent: str) -> bool:
    seen: set[str] = set()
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


def parse_tdl(path: Path = DEFAULT_GRAMMAR) -> TwoWayGrammar:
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
        pos += 1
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
        pos += 1
        raw[name] = TDLType(name=name, parents=parents, features=features)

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
    cat_bitvectors: dict[str, list[float]] = {}
    for name in raw:
        vec = [1.0 if _is_subtype(raw, leaf, name) else 0.0 for leaf in cat_leaves]
        if any(vec):
            cat_bitvectors[name] = vec

    lexicon: dict[str, dict[str, object]] = {}
    for entry in raw.values():
        stem = entry.features.get("STEM")
        if isinstance(stem, str):
            lexicon[stem] = entry.features

    gen_modes = leaves_under("gen_mode")
    slot_fillers = leaves_under("slot_filler")

    realization_rules: dict[str, list[str]] = {}
    for entry in raw.values():
        if _is_subtype(raw, entry.name, "realization-rule") and "MODE" in entry.features:
            mode = str(entry.features["MODE"])
            slots = [str(entry.features[f"S{k}"]) for k in range(MAX_OUT_SLOTS)]
            realization_rules[mode] = slots

    return TwoWayGrammar(
        types=raw,
        cat_leaves=cat_leaves,
        cat_bitvectors=cat_bitvectors,
        lexicon=lexicon,
        gen_modes=gen_modes,
        slot_fillers=slot_fillers,
        realization_rules=realization_rules,
    )


# ---------------------------------------------------------------------------
# 2. Unified Two-Way HPSG/TDL Stochastic Parrot Transformer
# ---------------------------------------------------------------------------


class TwoWayHPSGParrotTransformer(nn.Module):
    """Single compiled PyTorch module for two-way HPSG parsing, associative
    triple memory, random-int selection, and reverse HPSG surface realization.

    No LayerNorms, no positional embeddings (uses Tan et al. ICLR 2025
    stick-breaking attention with CLAUSE_END barriers), and zero Python
    control-flow branching on question vs. statement inside forward().
    """

    def __init__(
        self,
        grammar_path: Path = DEFAULT_GRAMMAR,
        max_vocab: int = MAX_VOCAB,
        max_mem: int = MAX_MEM_FACTS,
    ):
        super().__init__()
        self.grammar = parse_tdl(grammar_path)
        self.max_vocab = max_vocab
        self.max_mem = max_mem

        g = self.grammar
        self.num_cats = len(g.cat_leaves)
        self.num_modes = len(g.gen_modes)
        self.num_fillers = len(g.slot_fillers)

        self.mode_to_idx = {m: i for i, m in enumerate(g.gen_modes)}
        self.filler_to_idx = {f: i for i, f in enumerate(g.slot_fillers)}

        # Embedding layout: [CAT (num_cats) | SF_QUES (1) | CLAUSE_END (1) | IS_WH (1) | IS_CONTENT (1)]
        self.cat_slice = slice(0, self.num_cats)
        self.sf_ques_idx = self.num_cats
        self.clause_end_idx = self.num_cats + 1
        self.is_wh_idx = self.num_cats + 2
        self.is_content_idx = self.num_cats + 3
        self.embed_dim = self.num_cats + 4

        # Open-vocabulary table (index 0 = <pad>, closed-class TDL stems next, open words dynamically)
        self.pad_id = 0
        self.word_to_id: dict[str, int] = {"<pad>": 0}
        self.id_to_word: list[str] = ["<pad>"]
        self.display_form: dict[int, str] = {0: ""}

        # Compiled embedding table & lemma/inflection lookup buffers
        self.embedding = nn.Embedding(max_vocab, self.embed_dim)
        self.register_buffer("lemma_id_table", torch.arange(max_vocab, dtype=torch.long))
        # verb_forms_table[lemma_id] = [fin_id, base_id, part_id]
        self.register_buffer("verb_forms_table", torch.zeros(max_vocab, 3, dtype=torch.long))

        # --- Forward HPSG Stick-Breaking Attention Projections (Tan et al. 2025) ---
        # No positional embeddings, no LayerNorm; CLAUSE_END breaks the stick.
        self.stick_scale = 30.0
        self.k_cat = nn.Linear(self.embed_dim, self.num_cats + 1, bias=False)  # +1 for CLAUSE_END
        self.q_content = nn.Linear(self.embed_dim, self.num_cats + 1, bias=False)
        self.q_wh = nn.Linear(self.embed_dim, self.num_cats + 1, bias=False)
        self.q_aux_do = nn.Linear(self.embed_dim, self.num_cats + 1, bias=False)
        self.q_aux_be = nn.Linear(self.embed_dim, self.num_cats + 1, bias=False)
        self.q_prep_by = nn.Linear(self.embed_dim, self.num_cats + 1, bias=False)
        self.q_prep_part = nn.Linear(self.embed_dim, self.num_cats + 1, bias=False)
        self.q_adj = nn.Linear(self.embed_dim, self.num_cats + 1, bias=False)
        self.q_qmark = nn.Linear(self.embed_dim, self.num_cats + 1, bias=False)

        # Value projections for scalar feature detection
        self.v_is_content = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_is_wh = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_is_aux_do = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_is_aux_be = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_is_prep_by = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_is_prep_part = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_is_adj = nn.Linear(self.embed_dim, 1, bias=False)
        self.v_is_qmark = nn.Linear(self.embed_dim, 1, bias=False)

        # --- Associative Triple Memory Buffers (in-transformer DB) ---
        self.register_buffer("mem_s", torch.zeros(max_mem, max_vocab))
        self.register_buffer("mem_r", torch.zeros(max_mem, max_vocab))
        self.register_buffer("mem_o", torch.zeros(max_mem, max_vocab))
        self.register_buffer("mem_part", torch.zeros(max_mem, max_vocab))
        self.register_buffer("mem_used", torch.zeros(max_mem))

        # --- Reverse HPSG/TDL Realization Layer (compiled from parrot.tdl) ---
        # Maps one-hot gen_mode (num_modes) -> (MAX_OUT_SLOTS * num_fillers) slot plan
        self.realize_proj = nn.Linear(self.num_modes, MAX_OUT_SLOTS * self.num_fillers, bias=False)

        self._compile_from_tdl()
        self.requires_grad_(False)

    def _register_word(self, word: str, display: Optional[str] = None, head: Optional[str] = None, sf: str = "sf_underspec") -> int:
        key = word.lower()
        if key in self.word_to_id:
            wid = self.word_to_id[key]
            # Preserve capitalized proper-noun display form if seen capitalized
            if display and display[0].isupper() and not self.display_form[wid][:1].isupper():
                self.display_form[wid] = display
            return wid
        wid = len(self.id_to_word)
        if wid >= self.max_vocab:
            raise RuntimeError(f"Open vocabulary exceeded max_vocab={self.max_vocab}")
        self.word_to_id[key] = wid
        self.id_to_word.append(key)
        self.display_form[wid] = display if display is not None else word

        # Populate embedding row analytically from TDL type hierarchy
        g = self.grammar
        row = self.embedding.weight[wid]
        row.zero_()
        use_head = head if head is not None else "content"
        row[self.cat_slice] = torch.tensor(g.cat_bitvectors[use_head], dtype=row.dtype)
        if sf == "ques":
            row[self.sf_ques_idx] = 1.0
        if use_head in ("punct_prop", "punct_ques"):
            row[self.clause_end_idx] = 1.0
        if _is_subtype(g.types, use_head, "wh_noun"):
            row[self.is_wh_idx] = 1.0
        if _is_subtype(g.types, use_head, "content"):
            row[self.is_content_idx] = 1.0

        # Default lemma is self
        self.lemma_id_table[wid] = wid
        self.verb_forms_table[wid, 0] = wid
        self.verb_forms_table[wid, 1] = wid
        self.verb_forms_table[wid, 2] = wid
        return wid

    def _register_open_word(self, surface: str) -> int:
        """Register an open-vocabulary content word and wire its verb morphology forms."""
        key = surface.lower()
        if key in self.word_to_id:
            wid = self.word_to_id[key]
            if surface[:1].isupper() and not self.display_form[wid][:1].isupper():
                self.display_form[wid] = surface
            return wid

        wid = self._register_word(key, display=surface, head="content")

        # Also wire morphological forms so any inflected verb maps to its base lemma
        # and reverse realization can emit fin/base/part from the lemma ID.
        lemma = lemmatize_verb(key)
        forms = inflect_verb(lemma)
        lemma_id = self._register_word(forms.base, display=forms.base, head="content")
        fin_id = self._register_word(forms.fin, display=forms.fin, head="content")
        part_id = self._register_word(forms.part, display=forms.part, head="content")

        for fid in (wid, lemma_id, fin_id, part_id):
            self.lemma_id_table[fid] = lemma_id
            self.verb_forms_table[fid, 0] = fin_id
            self.verb_forms_table[fid, 1] = lemma_id
            self.verb_forms_table[fid, 2] = part_id

        # If surface was capitalized (likely a proper noun), keep its display form intact
        if surface[:1].isupper():
            self.display_form[wid] = surface
        return wid

    @torch.no_grad()
    def _compile_from_tdl(self) -> None:
        g = self.grammar
        for p in self.parameters():
            p.zero_()

        # 1. Register closed-class TDL lexicon into embeddings
        for stem, feats in g.lexicon.items():
            head = str(feats["HEAD"])
            sf = str(feats.get("SF", "sf_underspec"))
            self._register_word(stem, display=stem, head=head, sf=sf)

        # Wire copula "be" forms (is/am/are/was/were -> lemma "be", forms [is, be, been])
        be_id = self._register_word("be", display="be", head="v_base")
        been_id = self._register_word("been", display="been", head="v_part")
        is_id = self.word_to_id["is"]
        self.be_lemma_id = be_id
        for cop_stem in ("is", "am", "are", "was", "were", "be", "been"):
            cid = self.word_to_id[cop_stem]
            self.lemma_id_table[cid] = be_id
            self.verb_forms_table[cid, 0] = is_id
            self.verb_forms_table[cid, 1] = be_id
            self.verb_forms_table[cid, 2] = been_id

        # Store fixed closed-class token IDs for the reverse sign bank
        self.fixed_ids: dict[str, int] = {
            "slot_pad": self.pad_id,
            "slot_aux_be": self.word_to_id["is"],
            "slot_aux_do": self.word_to_id["does"],
            "slot_prep_by": self.word_to_id["by"],
            "slot_wh_who": self.word_to_id["who"],
            "slot_wh_what": self.word_to_id["what"],
            "slot_word_yes": self.word_to_id["yes"],
            "slot_word_no": self.word_to_id["no"],
            "slot_word_unknown": self.word_to_id["unknown"],
            "slot_punct_prop": self.word_to_id["."],
            "slot_punct_ques": self.word_to_id["?"],
        }

        # 2. Compile stick-breaking attention key/query/value matrices
        # Keys live in (num_cats + 1)-dim space: [CAT_BITS | CLAUSE_END].
        # Setting k_cat[c, c] = +1 and k_cat[last, clause_end_idx] = +1 lets any
        # query match target categories with +stick_scale, stop at CLAUSE_END
        # with +stick_scale, and ignore all other tokens with -stick_scale.
        self.k_cat.weight[: self.num_cats, self.cat_slice] = torch.eye(self.num_cats)
        self.k_cat.weight[self.num_cats, self.clause_end_idx] = 1.0

        def compile_sb_query(linear: nn.Linear, target_cat: str, stop_on_content: bool = False) -> None:
            target_vec = torch.tensor(g.cat_bitvectors[target_cat])
            if stop_on_content:
                content_vec = torch.tensor(g.cat_bitvectors["content"])
                stop_vec = torch.clamp(target_vec + content_vec, 0.0, 1.0)
            else:
                stop_vec = target_vec
            # Match target (or content barrier) with +scale, non-target with -scale;
            # CLAUSE_END always gets +2*scale to break the stick cleanly across sentences.
            q_vec = torch.where(stop_vec > 0.5, self.stick_scale, -self.stick_scale)
            # Every token fires this query via any active category bit (or bias-free via cat_slice)
            # We fire from all tokens by placing q_vec on every active input feature? Better:
            # Every non-pad token has at least one bit in cat_slice; to ensure uniform
            # activation regardless of how many leaf bits are set in x[j, cat_slice],
            # we normalize each row or trigger from a single dedicated feature.
            # Notice: every token in our vocabulary has norm(x[cat_slice]) >= 1.
            # Using +1 on target and -1 on non-target in q_vec, and triggering from
            # the 1-hot / leaf indicator: we can simply put q_vec on all cat dims
            # divided by nothing because sigmoid(k * scale) saturates for any k >= 1!
            for c in range(self.num_cats):
                linear.weight[: self.num_cats, c] = q_vec
                linear.weight[self.num_cats, c] = 2.0 * self.stick_scale

        compile_sb_query(self.q_content, "content")
        compile_sb_query(self.q_wh, "wh_noun")
        compile_sb_query(self.q_aux_do, "aux_do")
        compile_sb_query(self.q_aux_be, "aux_be")
        compile_sb_query(self.q_prep_by, "prep_by")
        compile_sb_query(self.q_prep_part, "prep_part", stop_on_content=True)
        compile_sb_query(self.q_adj, "adj", stop_on_content=True)
        compile_sb_query(self.q_qmark, "punct_ques")

        # Value projections (extract exact 0/1 indicator for each target category)
        def compile_v_cat(linear: nn.Linear, target_cat: str) -> None:
            vec = torch.tensor(g.cat_bitvectors[target_cat])
            denom = float(vec.sum().item())
            linear.weight[0, self.cat_slice] = vec / max(denom, 1.0)

        self.v_is_content.weight[0, self.is_content_idx] = 1.0
        self.v_is_wh.weight[0, self.is_wh_idx] = 1.0
        compile_v_cat(self.v_is_aux_do, "aux_do")
        compile_v_cat(self.v_is_aux_be, "aux_be")
        compile_v_cat(self.v_is_prep_by, "prep_by")
        compile_v_cat(self.v_is_prep_part, "prep_part")
        compile_v_cat(self.v_is_adj, "adj")
        compile_v_cat(self.v_is_qmark, "punct_ques")

        # 3. Compile reverse HPSG realization matrix directly from parrot.tdl rules!
        for mode_name, slots in g.realization_rules.items():
            m_idx = self.mode_to_idx[mode_name]
            for s_pos, filler_name in enumerate(slots):
                f_idx = self.filler_to_idx[filler_name]
                row_idx = s_pos * self.num_fillers + f_idx
                self.realize_proj.weight[row_idx, m_idx] = 1.0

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
            raise ValueError(f"Unsupported direction: {direction!r}")

        log_attn = log_beta + cum_1m
        attn = torch.where(mask, log_attn.exp(), torch.zeros_like(log_attn))
        return attn @ v

    def reset_memory(self) -> None:
        self.mem_s.zero_()
        self.mem_r.zero_()
        self.mem_o.zero_()
        self.mem_part.zero_()
        self.mem_used.zero_()

    def _is_closed_non_title(self, word: str) -> bool:
        low = word.lower()
        if low in (".", "!", "?"):
            return True
        feats = self.grammar.lexicon.get(low)
        return feats is not None and feats.get("HEAD") != "title"

    def _is_title(self, word: str) -> bool:
        feats = self.grammar.lexicon.get(word.lower())
        return feats is not None and feats.get("HEAD") == "title"

    def tokenize(self, text: str) -> Tensor:
        """Tokenize English text into open-vocab IDs, merging multi-word proper nouns
        (e.g. 'Moby Dick', 'New York'), title+name spans (e.g. 'Captain Ahab'), and
        hyphenated compounds, while ensuring terminal punctuation.
        """
        raw_tokens = re.findall(r"[A-Za-z0-9']+(?:-[A-Za-z0-9']+)*|[.?!]", text.strip())
        if not raw_tokens:
            return torch.tensor([], dtype=torch.long)
        if raw_tokens[-1] not in (".", "!", "?"):
            raw_tokens.append(".")

        merged: list[str] = []
        i = 0
        n = len(raw_tokens)
        while i < n:
            tok = raw_tokens[i]
            # Merge title + capitalized Name (e.g. "Captain Ahab", "Dr Watson")
            # or consecutive capitalized non-closed-class words (e.g. "Moby Dick", "New York")
            if self._is_title(tok) and i + 1 < n and raw_tokens[i + 1][:1].isupper() and not self._is_closed_non_title(raw_tokens[i + 1]):
                parts = [tok, raw_tokens[i + 1]]
                i += 2
                while i < n and raw_tokens[i][:1].isupper() and not self._is_closed_non_title(raw_tokens[i]):
                    parts.append(raw_tokens[i])
                    i += 1
                merged.append(" ".join(parts))
            elif tok[:1].isupper() and not self._is_closed_non_title(tok) and not self._is_title(tok):
                parts = [tok]
                i += 1
                while i < n and raw_tokens[i][:1].isupper() and not self._is_closed_non_title(raw_tokens[i]):
                    parts.append(raw_tokens[i])
                    i += 1
                merged.append(" ".join(parts))
            else:
                merged.append(tok)
                i += 1

        ids: list[int] = []
        for tok in merged:
            low = tok.lower()
            if low in self.grammar.lexicon:
                ids.append(self.word_to_id[low])
            else:
                ids.append(self._register_open_word(tok))
        return torch.tensor(ids, dtype=torch.long)

    def _parse_clauses(self, ids: Tensor) -> dict[str, Tensor]:
        """Forward HPSG stick-breaking parse of all clauses in a single pass."""
        seq_len = ids.size(0)
        device = ids.device
        x = self.embedding(ids)
        sb = self._stick_breaking_attention

        k_cat = self.k_cat(x)
        tok_oh = F.one_hot(ids, num_classes=self.max_vocab).to(x.dtype)
        lemma_ids = self.lemma_id_table[ids]
        lemma_oh = F.one_hot(lemma_ids, num_classes=self.max_vocab).to(x.dtype)

        # --- Layer 0: Stick-breaking neighborhood & clause feature gathering ---
        v_cnt = self.v_is_content(x)
        v_wh = self.v_is_wh(x)
        v_do = self.v_is_aux_do(x)
        v_be = self.v_is_aux_be(x)
        v_by = self.v_is_prep_by(x)
        v_part = self.v_is_prep_part(x)
        v_adj = self.v_is_adj(x)
        v_qm = self.v_is_qmark(x)

        q_cnt = self.q_content(x)
        has_left_cnt = sb(q_cnt, k_cat, v_cnt, "left").squeeze(-1).clamp(0.0, 1.0)
        has_right_cnt = sb(q_cnt, k_cat, v_cnt, "right").squeeze(-1).clamp(0.0, 1.0)

        left_arg = sb(q_cnt, k_cat, tok_oh, "left")
        right_arg = sb(q_cnt, k_cat, tok_oh, "right")
        left_arg_is_wh = sb(q_cnt, k_cat, v_wh, "left").squeeze(-1).clamp(0.0, 1.0)

        left_wh = sb(self.q_wh(x), k_cat, v_wh, "left").squeeze(-1).clamp(0.0, 1.0)
        left_aux_do = sb(self.q_aux_do(x), k_cat, v_do, "left").squeeze(-1).clamp(0.0, 1.0)
        left_aux_be = sb(self.q_aux_be(x), k_cat, v_be, "left").squeeze(-1).clamp(0.0, 1.0)
        right_prep_by = sb(self.q_prep_by(x), k_cat, v_by, "right").squeeze(-1).clamp(0.0, 1.0)
        # Gather exact prepositional particle token one-hot (all zeros if no particle before next content)
        right_part_tok = sb(self.q_prep_part(x), k_cat, tok_oh * v_part, "right")
        right_adj_tok = sb(self.q_adj(x), k_cat, tok_oh * v_adj, "right")
        has_right_adj = sb(self.q_adj(x), k_cat, v_adj, "right").squeeze(-1).clamp(0.0, 1.0)
        right_qmark = sb(self.q_qmark(x), k_cat, v_qm, "right").squeeze(-1).clamp(0.0, 1.0)

        # --- Layer 1: Exact ReLU HPSG verb disambiguation & argument linking ---
        is_content = x[:, self.is_content_idx]
        is_wh = x[:, self.is_wh_idx]
        is_aux_be_tok = v_be.squeeze(-1)
        non_wh_content = F.relu(is_content - is_wh)

        # WH-object clause iff BOTH wh_noun and aux_do appear to the left in the clause
        is_wh_obj_clause = F.relu(left_wh + left_aux_do - 1.0)

        # Verb position:
        #   normal clauses (active/passive decl, YN-Q, wh-subj): 1 content left AND 1 content right
        #   wh-obj clauses ("What does Ahab chase?"): 1 content left AND 0 content right
        #   copula clauses ("Ahab is captain.", "The sky is blue."): aux_be with no "by", content left, content or adj right
        verb_normal = F.relu(has_left_cnt + has_right_cnt - is_wh_obj_clause - 1.0)
        verb_wh_obj = F.relu(has_left_cnt + is_wh_obj_clause - has_right_cnt - 1.0)
        has_right_comp = (has_right_cnt + has_right_adj).clamp(0.0, 1.0)
        is_copula = is_aux_be_tok * (1.0 - right_prep_by) * F.relu(has_left_cnt + has_right_comp - 1.0)
        is_verb = (non_wh_content * (verb_normal + verb_wh_obj) + is_copula).clamp(0.0, 1.0)

        # Passive voice iff aux_be is to the left and prep_by is to the right of the verb
        is_passive = F.relu(left_aux_be + right_prep_by - 1.0) * is_verb

        # Argument linking with voice inversion & copula predicate-adjective fallback
        use_adj_comp = (is_copula * (1.0 - has_right_cnt)).unsqueeze(-1)
        eff_right_arg = (1.0 - use_adj_comp) * right_arg + use_adj_comp * right_adj_tok
        inv = is_passive.unsqueeze(-1)
        subj_tok = (1.0 - inv) * left_arg + inv * eff_right_arg
        obj_tok = (1.0 - inv) * eff_right_arg + inv * left_arg
        rel_tok = lemma_oh

        # In-transformer question detection (pure tensor math, zero Python `if`)
        is_ques = (right_qmark + left_wh + left_aux_do).clamp(0.0, 1.0) * is_verb
        q_wh_obj = is_ques * (is_wh_obj_clause + is_passive * left_arg_is_wh).clamp(0.0, 1.0)
        q_wh_subj = is_ques * (1.0 - is_passive) * left_arg_is_wh * (1.0 - is_wh_obj_clause)
        q_yn = is_ques * (1.0 - q_wh_subj) * (1.0 - q_wh_obj)

        # --- Layer 2: Clause-end stick-breaking readout ---
        # Each CLAUSE_END attends leftward stopping at is_verb or a prior CLAUSE_END
        clause_end = x[:, self.clause_end_idx]
        k_verb_bar = torch.stack([is_verb, clause_end], dim=-1)  # (T, 2)
        q_readout = torch.zeros(seq_len, 2, device=device, dtype=x.dtype)
        q_readout[:, 0] = self.stick_scale * (2.0 * clause_end - 1.0)
        q_readout[:, 1] = 2.0 * self.stick_scale * clause_end
        # Wait: for non-verb, non-clause_end tokens, k_verb_bar=[0,0] so dot=0 -> sigmoid(0)=0.5!
        # Give a 3rd constant bias dimension so non-verb tokens get -stick_scale!
        ones = torch.ones(seq_len, 1, device=device, dtype=x.dtype)
        k_verb_bar = torch.cat([is_verb.unsqueeze(-1), clause_end.unsqueeze(-1), ones], dim=-1)
        q_readout = torch.stack(
            [
                2.0 * self.stick_scale * clause_end,
                2.0 * self.stick_scale * clause_end,
                -self.stick_scale * torch.ones(seq_len, device=device, dtype=x.dtype),
            ],
            dim=-1,
        )

        # Pack per-verb semantic features and gather at CLAUSE_END positions
        verb_scalars = torch.stack(
            [is_verb, is_ques, q_yn, q_wh_subj, q_wh_obj, is_passive], dim=-1
        )
        gathered_scalars = sb(q_readout, k_verb_bar, verb_scalars, "left")
        gathered_s = sb(q_readout, k_verb_bar, subj_tok, "left")
        gathered_r = sb(q_readout, k_verb_bar, rel_tok, "left")
        gathered_o = sb(q_readout, k_verb_bar, obj_tok, "left")
        gathered_part = sb(q_readout, k_verb_bar, right_part_tok, "left")

        ce_positions = torch.nonzero(clause_end > 0.5, as_tuple=False).squeeze(-1)
        return {
            "ce_positions": ce_positions,
            "valid": gathered_scalars[ce_positions, 0].round(),
            "is_ques": gathered_scalars[ce_positions, 1].round(),
            "q_yn": gathered_scalars[ce_positions, 2].round(),
            "q_wh_subj": gathered_scalars[ce_positions, 3].round(),
            "q_wh_obj": gathered_scalars[ce_positions, 4].round(),
            "is_passive": gathered_scalars[ce_positions, 5].round(),
            "subj": gathered_s[ce_positions],
            "rel": gathered_r[ce_positions],
            "obj": gathered_o[ce_positions],
            "part": gathered_part[ce_positions],
        }

    def _select_matching_fact(self, mask: Tensor, pick_int: Tensor) -> Tuple[Tensor, Tensor]:
        """Pure tensor selection of the (pick_int % count)-th active row in `mask`.

        Returns (one_hot_row: (M,), has_match: scalar 0/1).
        """
        mask_bin = (mask > 0.5).to(mask.dtype)
        count = mask_bin.sum()
        has_match = (count >= 0.5).to(mask.dtype)
        safe_count = torch.clamp(count, min=1.0)
        target_rank = torch.remainder(pick_int.to(mask.dtype), safe_count) + 1.0  # 1-indexed
        ranks = torch.cumsum(mask_bin, dim=0) * mask_bin
        chosen = (torch.abs(ranks - target_rank) < 0.25).to(mask.dtype) * has_match
        return chosen, has_match

    @torch.no_grad()
    def forward(
        self,
        ids: Tensor,
        seed_int: Tensor | int = 0,
        update_memory: bool = True,
    ) -> dict[str, Tensor]:
        """Full unified forward pass:
          1. Forward stick-breaking HPSG parse of all clauses.
          2. Gated associative DB write (gated by `1 - is_ques`, zero Python `if`).
          3. Parallel QA branch + Parrot branch (driven by `seed_int` tensor).
          4. Pure tensor gate on `is_ques` blending QA vs. Parrot output sign.
          5. Reverse HPSG/TDL realization via compiled `self.realize_proj`.
        """
        device = ids.device
        dtype = self.embedding.weight.dtype
        seed_t = seed_int if isinstance(seed_int, Tensor) else torch.tensor(int(seed_int), dtype=torch.long, device=device)
        seed_t = torch.abs(seed_t)

        parsed = self._parse_clauses(ids)
        num_clauses = parsed["ce_positions"].numel()
        if num_clauses == 0:
            return {
                "out_ids": torch.zeros(MAX_OUT_SLOTS, dtype=torch.long, device=device),
                "verb_slot_mask": torch.zeros(MAX_OUT_SLOTS, device=device, dtype=dtype),
                "out_part": torch.zeros(self.max_vocab, device=device, dtype=dtype),
                "is_ques": torch.tensor(0.0, device=device),
                "mode_idx": torch.tensor(self.mode_to_idx["qa_unknown"], dtype=torch.long, device=device),
            }

        def _part_match(part_vec: Tensor) -> Tensor:
            has_p = (part_vec.sum() > 0.5).to(dtype)
            mem_has_p = (self.mem_part.sum(dim=-1) > 0.5).to(dtype)
            return (1.0 - has_p) * (1.0 - mem_has_p) + has_p * (self.mem_part @ part_vec)

        # --- Step 2: Gated Associative Triple DB Write (no Python `if is_ques`) ---
        if update_memory:
            for c in range(num_clauses):
                s = parsed["subj"][c]
                r = parsed["rel"][c]
                o = parsed["obj"][c]
                part = parsed["part"][c]
                valid = parsed["valid"][c]
                is_q = parsed["is_ques"][c]

                # Check if exact (s, r, o, part) already exists in memory
                s_hit = self.mem_s @ s
                r_hit = self.mem_r @ r
                o_hit = self.mem_o @ o
                p_hit = _part_match(part)
                dup = ((self.mem_used * s_hit * r_hit * o_hit * p_hit).max() > 0.5).to(dtype)

                # Write gate is 1 iff valid statement (is_q == 0) and not already stored
                write_gate = valid * (1.0 - is_q) * (1.0 - dup)

                # First free slot (one-hot)
                free_mask = 1.0 - self.mem_used
                free_ranks = torch.cumsum(free_mask, dim=0) * free_mask
                slot_oh = (torch.abs(free_ranks - 1.0) < 0.25).to(dtype) * write_gate

                self.mem_s.add_(slot_oh.unsqueeze(-1) * s.unsqueeze(0))
                self.mem_r.add_(slot_oh.unsqueeze(-1) * r.unsqueeze(0))
                self.mem_o.add_(slot_oh.unsqueeze(-1) * o.unsqueeze(0))
                self.mem_part.add_(slot_oh.unsqueeze(-1) * part.unsqueeze(0))
                self.mem_used.add_(slot_oh)

        # Last clause drives the response
        s = parsed["subj"][-1]
        r = parsed["rel"][-1]
        o = parsed["obj"][-1]
        part = parsed["part"][-1]
        is_ques = parsed["is_ques"][-1]
        q_yn = parsed["q_yn"][-1]
        q_wh_subj = parsed["q_wh_subj"][-1]
        q_wh_obj = parsed["q_wh_obj"][-1]

        # --- Step 3A: QA Branch (runs unconditionally in tensor arithmetic) ---
        s_match = self.mem_s @ s
        r_match = self.mem_r @ r
        o_match = self.mem_o @ o
        p_match = _part_match(part)
        active_r = self.mem_used * r_match * p_match

        # YN question: exact triple membership
        yn_hit = ((active_r * s_match * o_match).max() > 0.5).to(dtype)

        # WH-subject question ("Who chases Moby?" / "Who is captain?" / "What is Ahab?"):
        # match R and O -> retrieve S; for copula "be", also fall back to matching S -> retrieve O
        wh_s_row, wh_s_found = self._select_matching_fact(active_r * o_match, seed_t)
        wh_s_ent = wh_s_row @ self.mem_s
        is_be_rel = r[self.be_lemma_id]
        cop_o_row, cop_o_found = self._select_matching_fact(active_r * (self.mem_s @ o), seed_t)
        use_cop_sym = is_be_rel * (1.0 - wh_s_found) * cop_o_found
        wh_s_ent = (1.0 - use_cop_sym) * wh_s_ent + use_cop_sym * (cop_o_row @ self.mem_o)
        wh_s_found = (wh_s_found + use_cop_sym).clamp(0.0, 1.0)

        # WH-object question ("What does Ahab chase?"): match S and R -> retrieve O
        wh_o_row, wh_o_found = self._select_matching_fact(active_r * s_match, seed_t)
        wh_o_ent = wh_o_row @ self.mem_o

        qa_ans_ent = q_wh_subj * wh_s_ent + q_wh_obj * wh_o_ent
        qa_wh_found = q_wh_subj * wh_s_found + q_wh_obj * wh_o_found

        qa_mode = torch.zeros(self.num_modes, device=device, dtype=dtype)
        qa_mode[self.mode_to_idx["qa_yes"]] = q_yn * yn_hit
        qa_mode[self.mode_to_idx["qa_no"]] = q_yn * (1.0 - yn_hit)
        qa_mode[self.mode_to_idx["qa_ans"]] = (q_wh_subj + q_wh_obj) * qa_wh_found
        qa_mode[self.mode_to_idx["qa_unknown"]] = (q_wh_subj + q_wh_obj) * (1.0 - qa_wh_found)

        # --- Step 3B: Parrot Branch (driven by seed_int tensor) ---
        # Extract independent discrete choices from seed_int in pure tensor ops:
        #   pivot_bit in {0, 1}: 0 = prefer subject, 1 = prefer object
        #   mode_3    in {0, 1, 2}: 0 = active decl, 1 = passive decl, 2 = question
        #   q_kind    in {0, 1}: 0 = yn_ques, 1 = wh_ques
        #   wh_side   in {0, 1}: 0 = wh_subj ("Who V O?"), 1 = wh_obj ("What does S V?")
        #   fact_pick: integer index into matching facts
        pivot_bit = torch.remainder(seed_t, 2).to(dtype)
        mode_3 = torch.remainder(torch.div(seed_t, 2, rounding_mode="floor"), 3)
        q_kind = torch.remainder(torch.div(seed_t, 6, rounding_mode="floor"), 2).to(dtype)
        wh_side = torch.remainder(torch.div(seed_t, 12, rounding_mode="floor"), 2).to(dtype)
        fact_pick = torch.div(seed_t, 24, rounding_mode="floor")

        pivot_pref = (1.0 - pivot_bit) * s + pivot_bit * o
        pivot_alt = pivot_bit * s + (1.0 - pivot_bit) * o

        pref_mask = self.mem_used * (self.mem_s @ pivot_pref)
        alt_mask = self.mem_used * (self.mem_s @ pivot_alt)

        pref_row, has_pref = self._select_matching_fact(pref_mask, fact_pick)
        alt_row, has_alt = self._select_matching_fact(alt_mask, fact_pick)

        # If preferred pivot has outgoing facts, use pref_row; else fall back to alt_row
        chosen_row = has_pref * pref_row + (1.0 - has_pref) * alt_row
        has_any = (has_pref + has_alt).clamp(0.0, 1.0)

        parrot_s = has_any * (chosen_row @ self.mem_s) + (1.0 - has_any) * s
        parrot_r = has_any * (chosen_row @ self.mem_r) + (1.0 - has_any) * r
        parrot_o = has_any * (chosen_row @ self.mem_o) + (1.0 - has_any) * o
        parrot_part = has_any * (chosen_row @ self.mem_part) + (1.0 - has_any) * part

        # When falling back from object pivot (pivot_bit==1, has_pref==0), invert to
        # passive so the chosen object still appears as the surface subject!
        force_passive = pivot_bit * (1.0 - has_pref)

        m_act = (mode_3 == 0).to(dtype) * (1.0 - force_passive)
        m_pas = ((mode_3 == 1).to(dtype) + force_passive).clamp(0.0, 1.0)
        m_q = (mode_3 == 2).to(dtype) * (1.0 - force_passive)

        parrot_mode = torch.zeros(self.num_modes, device=device, dtype=dtype)
        parrot_mode[self.mode_to_idx["active_decl"]] = m_act
        parrot_mode[self.mode_to_idx["passive_decl"]] = m_pas
        parrot_mode[self.mode_to_idx["yn_ques"]] = m_q * (1.0 - q_kind)
        parrot_mode[self.mode_to_idx["wh_subj_ques"]] = m_q * q_kind * (1.0 - wh_side)
        parrot_mode[self.mode_to_idx["wh_obj_ques"]] = m_q * q_kind * wh_side

        # --- Step 4: Pure Tensor Gate Blending QA vs. Parrot via `is_ques` ---
        out_mode = is_ques * qa_mode + (1.0 - is_ques) * parrot_mode
        out_s = is_ques * qa_ans_ent + (1.0 - is_ques) * parrot_s
        out_r = (1.0 - is_ques) * parrot_r
        out_o = (1.0 - is_ques) * parrot_o
        out_part = (1.0 - is_ques) * parrot_part

        # --- Step 5: Reverse HPSG/TDL Realization (compiled from parrot.tdl) ---
        # Build the sign bank: (num_fillers, max_vocab)
        # Verb inflection lookup from lemma one-hot via verb_forms_table
        r_idx = out_r.argmax()
        r_active = (out_r.max() > 0.5).to(dtype)
        v_fin_oh = F.one_hot(self.verb_forms_table[r_idx, 0], num_classes=self.max_vocab).to(dtype) * r_active
        v_base_oh = F.one_hot(self.verb_forms_table[r_idx, 1], num_classes=self.max_vocab).to(dtype) * r_active
        v_part_oh = F.one_hot(self.verb_forms_table[r_idx, 2], num_classes=self.max_vocab).to(dtype) * r_active

        sign_bank = torch.zeros(self.num_fillers, self.max_vocab, device=device, dtype=dtype)
        sign_bank[self.filler_to_idx["slot_subj"]] = out_s
        sign_bank[self.filler_to_idx["slot_obj"]] = out_o
        sign_bank[self.filler_to_idx["slot_v_fin"]] = v_fin_oh
        sign_bank[self.filler_to_idx["slot_v_base"]] = v_base_oh
        sign_bank[self.filler_to_idx["slot_v_part"]] = v_part_oh
        for filler_name, tok_id in self.fixed_ids.items():
            sign_bank[self.filler_to_idx[filler_name], tok_id] = 1.0

        # Compiled realization projection: (num_modes) -> (MAX_OUT_SLOTS, num_fillers)
        slot_plan = self.realize_proj(out_mode).view(MAX_OUT_SLOTS, self.num_fillers)
        slot_logits = slot_plan @ sign_bank  # (MAX_OUT_SLOTS, max_vocab)
        out_ids = slot_logits.argmax(dim=-1)  # (MAX_OUT_SLOTS,)

        # Track which output slot carries the verb (for optional "to" particle insertion)
        verb_filler_mask = torch.zeros(self.num_fillers, device=device, dtype=dtype)
        for vf in ("slot_v_fin", "slot_v_base", "slot_v_part"):
            verb_filler_mask[self.filler_to_idx[vf]] = 1.0
        verb_slot_mask = (slot_plan @ verb_filler_mask).round()  # (MAX_OUT_SLOTS,)

        return {
            "out_ids": out_ids,
            "verb_slot_mask": verb_slot_mask,
            "out_part": out_part,
            "is_ques": is_ques,
            "mode_idx": out_mode.argmax(),
            "pivot_used": (has_pref * pivot_pref + (1.0 - has_pref) * pivot_alt).argmax(),
            "num_facts": self.mem_used.sum(),
        }

    def decode(self, result: dict[str, Tensor]) -> str:
        """Surface-format the realized token IDs into a clean English sentence."""
        out_ids = result["out_ids"].tolist()
        verb_mask = result["verb_slot_mask"].tolist()
        out_part = result["out_part"]
        part_word = ""
        if float(out_part.max().item()) > 0.5:
            p_id = int(out_part.argmax().item())
            part_word = self.display_form.get(p_id, self.id_to_word[p_id])

        words: list[str] = []
        for tid, is_v in zip(out_ids, verb_mask):
            if tid == self.pad_id:
                continue
            w = self.display_form.get(tid, self.id_to_word[tid])
            words.append(w)
            if part_word and is_v > 0.5:
                words.append(part_word)

        if not words:
            return ""
        # Join words cleanly with no space before punctuation and capitalize first letter
        parts: list[str] = []
        for w in words:
            if w in (".", "?", "!") and parts:
                parts[-1] = parts[-1] + w
            else:
                parts.append(w)
        sent = " ".join(parts)
        return sent[0].upper() + sent[1:] if sent else sent

    def respond(self, text: str, seed_int: int = 0) -> tuple[str, dict[str, Tensor]]:
        """Tokenize input, run unified forward pass, and return (response_str, trace)."""
        ids = self.tokenize(text)
        if ids.numel() == 0:
            return "", {}
        res = self.forward(ids, seed_int=seed_int)
        return self.decode(res), res

    def dump_facts(self) -> list[tuple[str, str, str]]:
        """Inspect all stored (S, R, O) triples in the associative DB."""
        facts: list[tuple[str, str, str]] = []
        used = torch.nonzero(self.mem_used > 0.5, as_tuple=False).squeeze(-1).tolist()
        for row in used:
            s_id = int(self.mem_s[row].argmax().item())
            r_id = int(self.mem_r[row].argmax().item())
            o_id = int(self.mem_o[row].argmax().item())
            part_vec = self.mem_part[row]
            part_suffix = ""
            if float(part_vec.max().item()) > 0.5:
                part_suffix = " " + self.id_to_word[int(part_vec.argmax().item())]
            s_str = self.display_form.get(s_id, self.id_to_word[s_id])
            r_str = self.id_to_word[r_id] + part_suffix
            o_str = self.display_form.get(o_id, self.id_to_word[o_id])
            facts.append((s_str, r_str, o_str))
        return facts

    def spec_summary(self) -> dict[str, object]:
        total_params = sum(p.numel() for p in self.parameters())
        nonzero_params = sum(int((p != 0).sum().item()) for p in self.parameters())
        return {
            "grammar_file": DEFAULT_GRAMMAR.name,
            "tdl_types": len(self.grammar.types),
            "cat_leaves": self.num_cats,
            "gen_modes": self.num_modes,
            "realization_rules": len(self.grammar.realization_rules),
            "embed_dim": self.embed_dim,
            "max_vocab": self.max_vocab,
            "max_mem_facts": self.max_mem,
            "attention": "Tan et al. (2025) stick-breaking (no pos_emb, no LayerNorm)",
            "total_params": total_params,
            "nonzero_params": nonzero_params,
        }


def main() -> None:
    model = TwoWayHPSGParrotTransformer()
    print("Compiled Two-Way HPSG/TDL Stochastic Parrot Transformer")
    for k, v in model.spec_summary().items():
        print(f"  {k}: {v}")
    print()

    demo_turns = [
        ("Ahab chases Moby.", 0),
        ("Moby fears Ishmael.", 1),
        ("Starbuck reports to Ahab.", 2),
        ("Ishmael respects Starbuck.", 5),
        ("Who chases Moby?", 0),
        ("What does Ahab chase?", 0),
        ("Does Starbuck report to Ahab?", 0),
        ("Does Moby chase Ahab?", 0),
    ]
    for text, seed in demo_turns:
        reply, res = model.respond(text, seed_int=seed)
        mode_name = model.grammar.gen_modes[int(res["mode_idx"].item())]
        print(f"User (seed={seed}): {text}")
        print(f"  -> [{mode_name}] {reply}")
    print("\nStored facts:", model.dump_facts())


if __name__ == "__main__":
    main()

"""Declarative CCG lexicon parser and fixed-depth category encoder for ex04.

Parses `lexicon.ccg`, validates single-token BPE mapping against the frozen
`poyaysis/tokenizer.json`, encodes CCG categories into fixed-size vectors
(up to MAX_DEPTH), and supports open-vocabulary BPE token binding for unseen
nouns/entities and relations.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
DEFAULT_LEXICON = HERE / "lexicon.ccg"
TOKENIZER_PATH = HERE.parent / "tokenizer.json"

ATOMS = ("NONE", "S", "NP", "N", "PP", "CONJ", "NEG", "AUX", "WH", "MOD", "PUNCT")
ATOM_TO_ID = {name: i for i, name in enumerate(ATOMS)}
DIRS = ("NONE", "/", "\\")
DIR_TO_ID = {d: i for i, d in enumerate(DIRS)}

# Fixed tree representation for depth <= 2 (7 binary-tree nodes: root, L, R, LL, LR, RL, RR).
# This cleanly holds categories like (S\NP)/PP, (N\N)/(S\NP), (N\N)/(S/NP), NP/N, etc.
MAX_DEPTH = 2
TREE_NODES = (1 << (MAX_DEPTH + 1)) - 1  # 7 nodes
NODE_DIM = len(ATOMS) + len(DIRS)        # 14 dims per node
CATEGORY_DIM = TREE_NODES * NODE_DIM     # 98 dims total

PUNCT_SURFACES = {".", "?", ",", ";"}


@dataclass(frozen=True)
class Category:
    """Base class for CCG syntactic categories."""

    def depth(self) -> int:
        raise NotImplementedError

    def __str__(self) -> str:
        raise NotImplementedError


@dataclass(frozen=True)
class Atom(Category):
    name: str

    def depth(self) -> int:
        return 0

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True)
class Slash(Category):
    result: Category
    direction: Literal["/", "\\"]
    arg: Category

    def depth(self) -> int:
        return 1 + max(self.result.depth(), self.arg.depth())

    def __str__(self) -> str:
        left = f"({self.result})" if isinstance(self.result, Slash) else str(self.result)
        right = f"({self.arg})" if isinstance(self.arg, Slash) else str(self.arg)
        return f"{left}{self.direction}{right}"


def parse_category(text: str) -> Category:
    """Parse a CCG category expression such as `(S\\NP)/PP` or `(N\\N)/(S\\NP)`."""
    s = text.strip()
    if not s:
        raise ValueError("Empty CCG category")

    # Strip balanced outer parentheses.
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        wraps_all = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
            if depth == 0 and i < len(s) - 1:
                wraps_all = False
                break
        if wraps_all:
            s = s[1:-1].strip()
        else:
            break

    # Find top-level slash (rightmost for left-associative parsing).
    depth = 0
    split_idx = -1
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                raise ValueError(f"Unbalanced parentheses in category: {text!r}")
        elif depth == 0 and ch in ("/", "\\"):
            split_idx = i
    if depth != 0:
        raise ValueError(f"Unbalanced parentheses in category: {text!r}")

    if split_idx == -1:
        if s not in ATOM_TO_ID or s == "NONE":
            raise ValueError(f"Unknown atomic CCG category: {s!r}")
        return Atom(s)

    direction = s[split_idx]
    assert direction in ("/", "\\")
    left = parse_category(s[:split_idx])
    right = parse_category(s[split_idx + 1 :])
    cat = Slash(left, direction, right)  # type: ignore[arg-type]
    if cat.depth() > MAX_DEPTH:
        raise ValueError(f"Category {text!r} exceeds MAX_DEPTH={MAX_DEPTH}")
    return cat


def encode_category(cat: Category) -> torch.Tensor:
    """Encode a CCG category tree (depth <= MAX_DEPTH) into a binary vector."""
    vec = torch.zeros(CATEGORY_DIM, dtype=torch.float32)

    def _fill(node: Category, idx: int) -> None:
        if idx >= TREE_NODES:
            raise ValueError(f"Category {cat} exceeds MAX_DEPTH={MAX_DEPTH}")
        base = idx * NODE_DIM
        if isinstance(node, Atom):
            vec[base + ATOM_TO_ID[node.name]] = 1.0
            vec[base + len(ATOMS) + DIR_TO_ID["NONE"]] = 1.0
        elif isinstance(node, Slash):
            vec[base + ATOM_TO_ID["NONE"]] = 1.0
            vec[base + len(ATOMS) + DIR_TO_ID[node.direction]] = 1.0
            _fill(node.result, 2 * idx + 1)
            _fill(node.arg, 2 * idx + 2)
        else:
            raise TypeError(f"Unsupported category node: {node!r}")

    _fill(cat, 0)
    return vec


def decode_category(vec: torch.Tensor) -> Category:
    """Decode a fixed-size category vector back into a Category AST."""
    if vec.shape[-1] != CATEGORY_DIM:
        raise ValueError(f"Expected vector of dim {CATEGORY_DIM}, got {vec.shape[-1]}")

    def _read(idx: int) -> Category:
        base = idx * NODE_DIM
        atom_id = int(vec[base : base + len(ATOMS)].argmax().item())
        dir_id = int(vec[base + len(ATOMS) : base + NODE_DIM].argmax().item())
        direction = DIRS[dir_id]
        if direction == "NONE":
            atom_name = ATOMS[atom_id]
            if atom_name == "NONE":
                raise ValueError(f"Empty category node at index {idx}")
            return Atom(atom_name)
        return Slash(_read(2 * idx + 1), direction, _read(2 * idx + 2))  # type: ignore[arg-type]

    return _read(0)


@dataclass(frozen=True)
class RelationAxiom:
    name: str
    token_id: int
    transitive: bool = False
    converse_of: str | None = None
    alias_of: str | None = None


@dataclass(frozen=True)
class LexiconEntry:
    surface: str
    token_id: int
    category: Category
    lemma: str
    lemma_id: int
    features: dict[str, str] = field(default_factory=dict)
    is_open: bool = False


class CCGLexicon:
    """Parsed CCG lexicon bound to the frozen Moby-Dick BPE vocabulary."""

    def __init__(
        self,
        lexicon_path: Path | str = DEFAULT_LEXICON,
        tokenizer_path: Path | str = TOKENIZER_PATH,
    ) -> None:
        self.lexicon_path = Path(lexicon_path)
        self.tokenizer_path = Path(tokenizer_path)
        self.bpe = Tokenizer.from_file(str(self.tokenizer_path))
        self.vocab_size = self.bpe.get_vocab_size()
        self.relations: dict[str, RelationAxiom] = {}
        self.entries_by_surface: dict[str, LexiconEntry] = {}
        self.entries_by_id: dict[int, LexiconEntry] = {}
        self._parse_file(self.lexicon_path)

    def encode_single_token(self, surface: str) -> int:
        """Encode a surface word/punctuation to its unique single BPE token ID."""
        raw = surface if surface in PUNCT_SURFACES else " " + surface
        ids = self.bpe.encode(raw).ids
        if len(ids) != 1:
            raise ValueError(
                f"Surface form {surface!r} splits into {len(ids)} BPE tokens ({ids}); "
                "ex04 requires single-token entries in tokenizer.json"
            )
        return int(ids[0])

    def decode_token_id(self, token_id: int) -> str:
        return self.bpe.decode([int(token_id)]).strip()

    def _parse_file(self, path: Path) -> None:
        section: str | None = None
        for lineno, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("[") and line.endswith("]"):
                section = line[1:-1].strip().upper()
                if section not in ("RELATIONS", "LEXICON"):
                    raise ValueError(f"{path}:{lineno}: Unknown section [{section}]")
                continue

            parts = line.split()
            if section == "RELATIONS":
                name = parts[0]
                attrs = self._parse_attrs(parts[1:], path, lineno)
                tok_id = self.encode_single_token(name)
                transitive = attrs.get("transitive", "false").lower() == "true"
                self.relations[name] = RelationAxiom(
                    name=name,
                    token_id=tok_id,
                    transitive=transitive,
                    converse_of=attrs.get("converse_of"),
                    alias_of=attrs.get("alias_of"),
                )
            elif section == "LEXICON":
                if len(parts) < 2:
                    raise ValueError(f"{path}:{lineno}: Expected 'surface category [k=v ...]'")
                surface, cat_text = parts[0], parts[1]
                attrs = self._parse_attrs(parts[2:], path, lineno)
                cat = parse_category(cat_text)
                tok_id = self.encode_single_token(surface)
                lemma = attrs.pop("lemma", surface)
                lemma_id = self.encode_single_token(lemma)
                entry = LexiconEntry(
                    surface=surface,
                    token_id=tok_id,
                    category=cat,
                    lemma=lemma,
                    lemma_id=lemma_id,
                    features=attrs,
                    is_open=False,
                )
                self.entries_by_surface[surface] = entry
                self.entries_by_id[tok_id] = entry
            else:
                raise ValueError(f"{path}:{lineno}: Line outside [RELATIONS]/[LEXICON] section")

        # Validate alias_of and converse_of targets exist.
        for rel in self.relations.values():
            if rel.converse_of and rel.converse_of not in self.relations:
                raise ValueError(
                    f"Relation {rel.name!r} references unknown converse_of={rel.converse_of!r}"
                )
            if rel.alias_of and rel.alias_of not in self.relations:
                raise ValueError(
                    f"Relation {rel.name!r} references unknown alias_of={rel.alias_of!r}"
                )

    @staticmethod
    def _parse_attrs(items: list[str], path: Path, lineno: int) -> dict[str, str]:
        attrs: dict[str, str] = {}
        for item in items:
            if "=" not in item:
                raise ValueError(f"{path}:{lineno}: Expected key=value, got {item!r}")
            k, v = item.split("=", 1)
            attrs[k.strip()] = v.strip()
        return attrs

    def lookup_token_id(self, token_id: int) -> LexiconEntry:
        """Return declared entry or synthesize an open-vocabulary NP entry."""
        tid = int(token_id)
        if tid in self.entries_by_id:
            return self.entries_by_id[tid]
        surface = self.decode_token_id(tid)
        return LexiconEntry(
            surface=surface,
            token_id=tid,
            category=Atom("NP"),
            lemma=surface,
            lemma_id=tid,
            features={"open": "true"},
            is_open=True,
        )

    def lookup_surface(self, surface: str) -> LexiconEntry:
        if surface in self.entries_by_surface:
            return self.entries_by_surface[surface]
        tid = self.encode_single_token(surface)
        return self.lookup_token_id(tid)

    def resolve_relation(self, rel_name_or_id: str | int) -> tuple[int, RelationAxiom, bool]:
        """Resolve a relation name or token ID to `(canonical_id, axiom, is_converse)`.

        Unlisted single-token BPE words are accepted as open non-transitive relations.
        """
        if isinstance(rel_name_or_id, int):
            name = self.decode_token_id(rel_name_or_id)
            tok_id = int(rel_name_or_id)
        else:
            name = rel_name_or_id
            tok_id = self.encode_single_token(name)

        axiom = self.relations.get(name)
        if axiom is None:
            return tok_id, RelationAxiom(name=name, token_id=tok_id, transitive=False), False

        if axiom.alias_of:
            target = self.relations[axiom.alias_of]
            return target.token_id, target, False
        if axiom.converse_of:
            target = self.relations[axiom.converse_of]
            return target.token_id, target, True
        return axiom.token_id, axiom, False

    def tokenize_text(self, text: str) -> list[int]:
        """Tokenize English text using the frozen BPE tokenizer."""
        cleaned = text.strip()
        if not cleaned:
            return []
        return [int(i) for i in self.bpe.encode(" " + cleaned).ids]

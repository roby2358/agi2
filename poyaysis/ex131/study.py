"""ex131 (text-to-rel-jcsx): Autonomous Text -> Typed Relational Matrices {M^(r)}
on Real Whitman Verse and Theodore Roosevelt Prose.

Zero gradient descent, zero hand-supplied verb lists, zero hand-supplied edges:
1. Discovers entities, relation-bridge predicates, and R=4 latent relation clusters
   purely from distributional statistics on real Leaves of Grass (whitman.txt) and
   Theodore Roosevelt's Autobiography (teddy.txt).
2. Parses unseen real poems and paragraphs directly into typed 64x64 Projected-Delta
   matrices {M^(r)} using compiled D27 identity codes.
3. Evaluates on real text:
   - Matrix non-degeneracy and discovered relation clusters
   - Zero-anchor and single-anchor cross-passage D4 role mapping on disjoint-entity
     real-passage twins (untyped vs. auto-typed)
   - Missing-clause analogical forward projection (sum_r S^T M_S^(r) S vs. direct M_T).
"""

import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

WHITMAN_PATH = Path("/work/agi2/samples/whitman.txt")
TEDDY_PATH = Path("/work/agi2/samples/teddy.txt")
OUT_DIR = Path(__file__).resolve().parent


def tokenize_words(text):
    return re.findall(r"[a-z]+", re.sub(r"(?<=[a-z])['’](?=[a-z])", "", text.lower()))


def split_clauses(text):
    """Split real prose/verse into sentence/clause units on punctuation or line breaks."""
    return [c.strip() for c in re.split(r"[.!?;:\n]+", text) if c.strip()]


def load_whitman_poems(path):
    lines = []
    poems = []
    note = False
    for line in path.read_text(encoding="utf8").splitlines():
        label = line.strip()
        if note or label.startswith("["):
            note = "]" not in line
        elif label and not label.isdigit() and label != "Walt Whitman":
            if line[0].isspace():
                lines.append(label)
            elif lines:
                poems.append("\n".join(lines))
                lines = []
    if lines:
        poems.append("\n".join(lines))
    return poems


def load_teddy_paragraphs(path):
    text = path.read_text(encoding="utf8").replace("\r\n", "\n").replace("\r", "\n")
    out = []
    for block in re.split(r"\n\s*\n+", text):
        cleaned = " ".join(line.strip() for line in block.splitlines() if line.strip())
        if len(cleaned) >= 120:
            out.append(cleaned)
    return out


def write_pdelta(mat, key, val, beta=1.0):
    proj = float(val @ (mat @ key))
    mat += beta * np.outer(val - proj * val, key)


def norm_frob(x):
    n = float(np.linalg.norm(x, "fro"))
    return x / max(n, 1e-12)


def solve_d4_multi(ms_list, mt_list, s0, gamma=0.25, steps=45):
    d = s0.shape[0]
    a_l = np.zeros((d, d), dtype=np.float64)
    a_r = np.zeros((d, d), dtype=np.float64)
    lip = gamma
    for ms, mt in zip(ms_list, mt_list):
        a_l += ms.T @ ms + ms @ ms.T
        a_r += mt @ mt.T + mt.T @ mt
        lip += 4.0 * float(np.linalg.norm(ms, 2) * np.linalg.norm(mt, 2))
    lip += float(np.linalg.norm(a_l, 2) + np.linalg.norm(a_r, 2))
    eta = 0.9 / max(lip, 1e-6)
    s = s0.copy()
    for _ in range(steps):
        cross = np.zeros((d, d), dtype=np.float64)
        for ms, mt in zip(ms_list, mt_list):
            cross += ms.T @ s @ mt + ms @ s @ mt.T
        grad = a_l @ s + s @ a_r - 2.0 * cross + gamma * (s - s0)
        s = s - eta * grad
    return norm_frob(s)


def multi_structural_sig(mats, code):
    feats = []
    for m in mats:
        m1 = m @ code
        mt1 = m.T @ code
        feats.extend([float(np.linalg.norm(m1)), float(np.linalg.norm(mt1))])
    return np.array(feats, dtype=np.float64)


def zero_anchor_s0(codes, src_ids, tgt_ids, ms_list, mt_list, tau=0.25):
    d = codes.shape[1]
    s0 = np.zeros((d, d), dtype=np.float64)
    s_sigs = np.array([multi_structural_sig(ms_list, codes[i]) for i in src_ids])
    t_sigs = np.array([multi_structural_sig(mt_list, codes[j]) for j in tgt_ids])
    for a_i, u in enumerate(src_ids):
        dists = np.sum((t_sigs - s_sigs[a_i]) ** 2, axis=1)
        w = np.exp(-dists / tau)
        w /= max(float(w.sum()), 1e-12)
        for b_j, v in enumerate(tgt_ids):
            s0 += w[b_j] * np.outer(codes[u], codes[v])
    return norm_frob(s0)


class RealTextRelationalCompiler:
    """Autonomous distributional entity/bridge discovery + D27 codebook + typed {M^(r)} parser."""

    def __init__(self, vocab_size=2048, n_rel_types=4, dim=64):
        self.vocab_size = vocab_size
        self.n_rel_types = n_rel_types
        self.dim = dim
        self.terms = []
        self.w2i = {}
        self.entities = set()
        self.bridge_to_rel = {}
        self.codes = None

    def fit(self, passages):
        freq = Counter()
        start_c = Counter()
        end_c = Counter()
        left_div = {}
        right_div = {}
        total_toks = 0

        for text in passages:
            for cl in split_clauses(text):
                toks = tokenize_words(cl)
                if not toks:
                    continue
                total_toks += len(toks)
                freq.update(toks)
                start_c[toks[0]] += 1
                end_c[toks[-1]] += 1
                for i, w in enumerate(toks):
                    if i > 0:
                        left_div.setdefault(w, set()).add(toks[i - 1])
                    if i + 1 < len(toks):
                        right_div.setdefault(w, set()).add(toks[i + 1])

        self.terms = ["<unk>"] + [w for w, _ in freq.most_common(self.vocab_size - 1)]
        self.w2i = {w: i for i, w in enumerate(self.terms)}
        vocab_set = set(self.terms[1:])

        # 1. Pure distributional split:
        #    - Function words: top 45 most frequent tokens.
        func_words = set(self.terms[1:46])
        #    - Relation-bridge candidates: non-function tokens with freq >= 15,
        #      mostly clause-internal (start+end fraction < 0.25), high left & right diversity (>= 8).
        bridges = []
        for w in self.terms[46:]:
            c = freq[w]
            if c < 15:
                continue
            boundary_frac = (start_c[w] + end_c[w]) / c
            if boundary_frac < 0.25 and len(left_div.get(w, ())) >= 8 and len(right_div.get(w, ())) >= 8:
                bridges.append(w)
        bridge_set = set(bridges)
        self.entities = {w for w in vocab_set if w not in func_words and w not in bridge_set}

        # 2. Cluster discovered bridge tokens into R latent relation types using their
        #    left/right entity co-occurrence profiles (zero supervision!).
        top_ents = [w for w in self.terms[46:] if w in self.entities][:400]
        e2i = {e: i for i, e in enumerate(top_ents)}
        n_e = len(top_ents)
        b2i = {b: i for i, b in enumerate(bridges)}
        b_prof = np.zeros((len(bridges), 2 * n_e), dtype=np.float64)

        for text in passages:
            for cl in split_clauses(text):
                toks = tokenize_words(cl)
                ents_pos = [(idx, t) for idx, t in enumerate(toks) if t in e2i]
                for idx, t in enumerate(toks):
                    if t in b2i:
                        prev_e = [e for p, e in ents_pos if p < idx]
                        next_e = [e for p, e in ents_pos if p > idx]
                        if prev_e:
                            b_prof[b2i[t], e2i[prev_e[-1]]] += 1.0
                        if next_e:
                            b_prof[b2i[t], n_e + e2i[next_e[0]]] += 1.0

        b_unit = b_prof / np.linalg.norm(b_prof, axis=1, keepdims=True).clip(1e-12)
        k = min(self.n_rel_types, len(bridges))
        chosen = [0]
        min_d = np.full(len(bridges), np.inf)
        for _ in range(1, k):
            d = 1.0 - (b_unit @ b_unit[chosen[-1]])
            min_d = np.minimum(min_d, d)
            chosen.append(int(np.argmax(min_d)))
        centroids = b_unit[chosen].copy()
        for _ in range(12):
            assign = np.argmax(b_unit @ centroids.T, axis=1)
            for c_idx in range(k):
                members = b_unit[assign == c_idx]
                if len(members):
                    m = members.mean(axis=0)
                    centroids[c_idx] = m / max(float(np.linalg.norm(m)), 1e-12)
        assign = np.argmax(b_unit @ centroids.T, axis=1)
        self.bridge_to_rel = {b: int(assign[i]) for i, b in enumerate(bridges)}

        # 3. Compile D27 competition-minimized 64-D identity codes for the vocabulary.
        n_v = len(self.terms)
        comp = np.zeros((n_v, n_v), dtype=np.float64)
        for text in passages:
            uniq = sorted({self.w2i[t] for t in tokenize_words(text) if t in self.entities})
            if len(uniq) > 1:
                comp[np.ix_(uniq, uniq)] += 1.0 / len(uniq)
        np.fill_diagonal(comp, 0.0)
        comp[0, :] = 0.0
        comp[:, 0] = 0.0

        rng = np.random.default_rng(131)
        codes = rng.normal(size=(n_v, self.dim))
        codes /= np.linalg.norm(codes, axis=1, keepdims=True).clip(1e-12)
        codes[0] = 0.0
        active = np.where(comp.sum(axis=1) > 0)[0]
        for _ in range(3):
            for i in active:
                w = comp[i]
                nz = np.nonzero(w)[0]
                sub = codes[nz]
                gram = (sub * w[nz, None]).T @ sub
                _, vecs = np.linalg.eigh(gram)
                codes[i] = vecs[:, 0]
        codes[0] = 0.0
        self.codes = codes

        clusters_preview = {
            r: [b for b, cid in self.bridge_to_rel.items() if cid == r][:8] for r in range(k)
        }
        return {
            "n_entities": len(self.entities),
            "n_bridges": len(bridges),
            "clusters_preview": clusters_preview,
        }

    def parse_clauses(self, clauses):
        """Parse a list of raw text clauses into typed {M^(r)}, untyped M, active entities, and edge list."""
        d = self.dim
        typed = [np.zeros((d, d), dtype=np.float64) for _ in range(self.n_rel_types)]
        untyped = np.zeros((d, d), dtype=np.float64)
        active_ents = []
        edges = []

        for cl in clauses:
            toks = tokenize_words(cl)
            ents_pos = [(idx, t) for idx, t in enumerate(toks) if t in self.entities]
            for idx, t in enumerate(toks):
                if t in self.bridge_to_rel:
                    r_id = self.bridge_to_rel[t]
                    prev_e = [e for p, e in ents_pos if p < idx]
                    next_e = [e for p, e in ents_pos if p > idx]
                    if prev_e and next_e:
                        u, v = prev_e[-1], next_e[0]
                        if u != v:
                            u_id, v_id = self.w2i[u], self.w2i[v]
                            write_pdelta(typed[r_id], self.codes[u_id], self.codes[v_id], beta=1.0)
                            write_pdelta(untyped, self.codes[u_id], self.codes[v_id], beta=1.0)
                            edges.append((r_id, u, v))
                            for e in (u, v):
                                if e not in active_ents:
                                    active_ents.append(e)
        return typed, untyped, active_ents, edges


def evaluate_corpus(name, passages, seed=131):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(passages))
    rng.shuffle(idx)
    cut = max(20, len(passages) // 10)
    train_p = [passages[i] for i in idx[cut:]]
    test_p = [passages[i] for i in idx[:cut]]

    compiler = RealTextRelationalCompiler(vocab_size=2048, n_rel_types=4, dim=64)
    disc = compiler.fit(train_p)
    print(f"\n================ [{name}] ================")
    print(f"  Discovered {disc['n_entities']} entities, {disc['n_bridges']} bridges")
    for r, prev in disc["clusters_preview"].items():
        print(f"    Cluster {r}: {prev}")

    ent_pool = sorted(compiler.entities)
    non_degen = 0
    total_edges = 0

    # Test A (disjoint-entity real-passage twins: zero-anchor & single-anchor)
    # Test B (missing final-clause analogical forward projection)
    n_eval = 0
    un_zero_acc, ty_zero_acc = 0, 0
    un_one_acc, ty_one_acc = 0, 0
    total_roles = 0
    proj_direct, proj_d4, proj_n = 0, 0, 0

    for text in test_p:
        clauses = split_clauses(text)
        ms_ty, ms_un, ents, edges = compiler.parse_clauses(clauses)
        if len(edges) > 0:
            non_degen += 1
            total_edges += len(edges)
        if len(ents) < 5 or len(edges) < 5:
            continue
        # Cap at 10 active entities per passage for clean role-mapping evaluation.
        ents = ents[:10]
        ent_set = set(ents)
        disjoint_pool = [e for e in ent_pool if e not in ent_set]
        tgt_ents = [str(x) for x in rng.choice(disjoint_pool, size=len(ents), replace=False)]
        remap = dict(zip(ents, tgt_ents))

        # Construct the disjoint-entity real-text twin by replacing only entity words in raw clauses!
        def remap_clause(cl):
            return " ".join(remap.get(w, w) for w in tokenize_words(cl))

        tgt_clauses = [remap_clause(cl) for cl in clauses]
        mt_ty, mt_un, _, _ = compiler.parse_clauses(tgt_clauses)

        src_ids = [compiler.w2i[w] for w in ents]
        tgt_ids = [compiler.w2i[w] for w in tgt_ents]
        tgt_mat = compiler.codes[tgt_ids]

        # Zero-anchor D4
        s0_un = zero_anchor_s0(compiler.codes, src_ids, tgt_ids, [ms_un], [mt_un])
        s_un_z = solve_d4_multi([ms_un], [mt_un], s0_un)
        s0_ty = zero_anchor_s0(compiler.codes, src_ids, tgt_ids, ms_ty, mt_ty)
        s_ty_z = solve_d4_multi(ms_ty, mt_ty, s0_ty)

        # Single-anchor D4 (anchor entity 0)
        s0_1 = np.outer(compiler.codes[src_ids[0]], compiler.codes[tgt_ids[0]])
        s_un_1 = solve_d4_multi([ms_un], [mt_un], s0_1)
        s_ty_1 = solve_d4_multi(ms_ty, mt_ty, s0_1)

        for i in range(len(ents)):
            if int(np.argmax(tgt_mat @ (s_un_z.T @ compiler.codes[src_ids[i]]))) == i:
                un_zero_acc += 1
            if int(np.argmax(tgt_mat @ (s_ty_z.T @ compiler.codes[src_ids[i]]))) == i:
                ty_zero_acc += 1
            if int(np.argmax(tgt_mat @ (s_un_1.T @ compiler.codes[src_ids[i]]))) == i:
                un_one_acc += 1
            if int(np.argmax(tgt_mat @ (s_ty_1.T @ compiler.codes[src_ids[i]]))) == i:
                ty_one_acc += 1
        total_roles += len(ents)
        n_eval += 1

        # Test B: Omit the last clause that produced an edge in the Target twin, project via S^T M_S^(r) S.
        last_r, last_u, last_v = edges[-1]
        if last_u in remap and last_v in remap:
            # Drop the last clause containing both last_u and last_v
            drop_idx = None
            for ci in range(len(clauses) - 1, -1, -1):
                tw = set(tokenize_words(clauses[ci]))
                if last_u in tw and last_v in tw:
                    drop_idx = ci
                    break
            if drop_idx is not None:
                inc_clauses = tgt_clauses[:drop_idx] + tgt_clauses[drop_idx + 1 :]
                mt_inc_ty, _, _, _ = compiler.parse_clauses(inc_clauses)
                s0_inc = zero_anchor_s0(compiler.codes, src_ids, tgt_ids, ms_ty, mt_inc_ty)
                s_inc = solve_d4_multi(ms_ty, mt_inc_ty, s0_inc)
                u_t_id = compiler.w2i[remap[last_u]]
                v_t_idx = tgt_ents.index(remap[last_v])
                r_dir = mt_inc_ty[last_r] @ compiler.codes[u_t_id]
                r_proj = (s_inc.T @ ms_ty[last_r] @ s_inc) @ compiler.codes[u_t_id]
                if int(np.argmax(tgt_mat @ r_dir)) == v_t_idx:
                    proj_direct += 1
                if int(np.argmax(tgt_mat @ r_proj)) == v_t_idx:
                    proj_d4 += 1
                proj_n += 1

    res = {
        "discovery": disc,
        "test_passages": len(test_p),
        "non_degenerate_frac": non_degen / max(len(test_p), 1),
        "mean_edges_per_passage": total_edges / max(non_degen, 1),
        "evaluated_rich_passages": n_eval,
        "zero_anchor_role_acc": {
            "untyped_D4": un_zero_acc / max(total_roles, 1),
            "auto_typed_D4": ty_zero_acc / max(total_roles, 1),
        },
        "single_anchor_role_acc": {
            "untyped_D4": un_one_acc / max(total_roles, 1),
            "auto_typed_D4": ty_one_acc / max(total_roles, 1),
        },
        "missing_clause_projection": {
            "n": proj_n,
            "direct_incomplete_MT": proj_direct / max(proj_n, 1),
            "projected_ST_MS_S": proj_d4 / max(proj_n, 1),
        },
    }
    print(
        f"  Non-degenerate test passages: {res['non_degenerate_frac']:.1%} "
        f"(mean {res['mean_edges_per_passage']:.1f} typed edges/passage, n_eval={n_eval})"
    )
    print(
        f"  Zero-anchor role acc  : untyped={res['zero_anchor_role_acc']['untyped_D4']:.1%} | "
        f"auto_typed={res['zero_anchor_role_acc']['auto_typed_D4']:.1%}"
    )
    print(
        f"  Single-anchor role acc: untyped={res['single_anchor_role_acc']['untyped_D4']:.1%} | "
        f"auto_typed={res['single_anchor_role_acc']['auto_typed_D4']:.1%}"
    )
    print(
        f"  Missing-clause proj (n={proj_n}): direct={res['missing_clause_projection']['direct_incomplete_MT']:.1%} | "
        f"projected S^T M_S S={res['missing_clause_projection']['projected_ST_MS_S']:.1%}"
    )
    return res


def main():
    t0 = time.time()
    whitman_poems = load_whitman_poems(WHITMAN_PATH)
    teddy_paras = load_teddy_paragraphs(TEDDY_PATH)
    print(f"Loaded {len(whitman_poems)} Whitman poems and {len(teddy_paras)} Roosevelt paragraphs.")

    out = {
        "whitman": evaluate_corpus("Whitman (Leaves of Grass)", whitman_poems, seed=131),
        "teddy": evaluate_corpus("Roosevelt (Autobiography)", teddy_paras, seed=132),
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()

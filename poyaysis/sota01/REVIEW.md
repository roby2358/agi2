# SOTA Code Review

Reviewed `poyaysis/sota` (`engine.py`, `repl.py`, `routes.py`, `geometry.py`, `constructions.py`, `clarify.py`, `play.py`, `build_index.py`, `build_votes.py`, `test_sota.py`, `README.md`, `HIGHLIGHTS.md`).

**Test status:** All 19 unit tests in `test_sota.py` pass (`1.43s`).

---

## Strengths

- **Strict epistemic separation of facts, inference, and hypotheses.** `clarify.py`, `geometry.py`, and `/gaps` in `repl.py` never write speculative claims or session preferences into `Memory.db`. Witnessed graph traversal (`/walk`) is kept separate from uncalibrated neighbor voting (`/suggest`), which prints the popularity baseline alongside cosine votes.
- **Faithful compiled execution.** `compile_pair` in `engine.py` compiles Jaccard overlap matrices into `ex14` attention weights on demand and verifies `np.allclose(mat, head.ov().sum(0))`. `play.py` replays exported `.npz` weights (`allow_pickle=False`) with no parser, fact store, or search code.
- **Atomic turns and clean reversibility.** `Memory.add_facts` validates the entire turn before updating state, replaces fact lists rather than mutating them in place so `/undo` restores prior state cleanly, and invalidates the compiled-pair cache on every write or undo.
- **Compact, readable implementation.** The full runtime is ~1,100 lines of plain Python + NumPy with no external runtime dependencies, zero network access, and fast startup/test execution.
- **Clear, candid documentation.** `README.md` and `HIGHLIGHTS.md` accurately document controls, failure modes (e.g., `ex36` plane reflection, `ex38` dense-vector hallucination, `ex41` popularity baseline), and how each experimental finding shaped SOTA's interface.

---

## Bugs to Fix

### 1. Broken verb stemming and matching in `Does ...` questions
- **Location:** `repl.py` (`L439–L461`)
- **Problem:**
  ```python
  for verb in VERBS + sorted(VERB_FORMS.difference(VERBS)):
      stem = verb.removesuffix("s") if verb != "belongs to" else "belong to"
      if stem == "choose":
          continue
      if m := re.fullmatch(rf"does (.+?) {stem} (.+)", t):
  ```
  - Multi-word `"barks at"` becomes `"barks at"` instead of `"bark at"`, so `Does a dog bark at a cat?` fails.
  - Past-tense verbs `"designed"` and `"built"` do not end in `"s"`, so the matcher expects ungrammatical forms (`Does X designed Y?`, `Does X built Y?`) instead of `design`/`build` (or `Did ...`).
  - Intransitive `"barks"` cannot match `Does a dog bark?` because the regex requires a trailing object `(.+)`.
  - `stem` is interpolated into the regex without `re.escape(stem)` (unlike `engine.py:L62`).
- **Fix:** Normalize stems explicitly for multi-word verbs (`"barks at" -> "bark at"`, `"belongs to" -> "belong to"`), handle intransitive `"barks"` (and past-tense verbs or `Did ...` if supported), escape `stem` with `re.escape`, and add regression tests in `test_sota.py`.

### 2. Inconsistent command dispatch when arguments are omitted
- **Location:** `repl.py` (`L322–L357`)
- **Problem:** `/walk` and `/suggest` dispatch via `t.split()[0]`, returning helpful usage errors when invoked bare. By contrast, `/facts`, `/story`, `/search`, and `/export` check `t.startswith("/<cmd> ")` (with a trailing space), so typing bare `/facts`, `/story`, `/search`, or `/export` falls through to `"Unknown command. Try /help."` instead of a usage hint.
- **Fix:** Dispatch all slash commands uniformly on `command` (already split at `L226`) and return a usage hint when `args` is empty.

### 3. Stale `/why` trace after an unambiguous `/read`
- **Location:** `repl.py` (`L265–L273`)
- **Problem:** On `/read`, `self.clear()` resets `self.trace` to `"Try a comparison first."`. If the sentence is unambiguous (`self.choice` is `None`), `self.trace` is never updated, so following `/read the king helps the pilot` with `/why` prints `"Try a comparison first."`.
- **Fix:** Set `self.trace` to the parsed reading summary (or a short explanation of the extracted edges) in the unambiguous `/read` branch.

---

## Structural & Hygiene Follow-ups

Not user-facing bugs today, but worth cleaning up alongside the fixes above:

1. **Standardize on package-qualified imports (`engine.py:L13–L19`, `play.py:L11–L12`).** `engine.py` adds `ex14`, `ex15`, `ex23`, `ex28`, `ex29` to `sys.path` and imports bare names (`cases`, `compiler`, `events`, `replay`, `updates`), risking silent shadowing. Prefer `from ex14.compiler import compile_maps` etc., matching `repl.py`, `constructions.py`, and `clarify.py`.
2. **Replace `defaultdict(list)` with `dict` for `Memory.db` (`engine.py:L137`).** Prevents any accidental read of a missing world key from silently creating an empty world entry.
3. **Avoid direct `self.mem.cache[w, z]` indexing in `Session.compare` (`repl.py:L184–L187`).** Expose a small helper on `Memory` instead of relying on `live()` having populated the cache as a side effect.
4. **Ignore local caches before committing.** `poyaysis/sota/.ruff_cache/` and `poyaysis/sota/__pycache__/` are present on disk.

---

## High-Level Directions

SOTA currently functions as a well-curated federation of five separate subsystems (live relational worlds, the frozen `pack → fleet` adapter route, the 10k TinyStories graph, the `/read`–`/say` compiled grammar, and `/ccg` + `/probe`). The highest-leverage next steps dissolve the walls between those islands rather than adding more standalone commands:

1. **Connect `/gaps` to `/ask` (source-guided disambiguation).** Right now, when tied target roles share identical recorded features (e.g., `captain` and `scientist` in `expedition`), `/ask` gives up because it only inspects already-recorded target features, while `/gaps` refuses to run until the tie is resolved. Proposing *unobserved* duties from the source world (`kingdom`) as discriminating questions directly addresses the `ex36` off-plane ambiguity problem in live dialogue.
2. **Extend rank-1 adapters (`ex23`/`ex31`) to live worlds.** `/install` and `/rollback` currently apply only to the frozen `pack → fleet` route, while live worlds recompile from scratch on every edit. Supporting reversible rank-1 overrides on live compiled world pairs would unify the two halves of `Memory`.
3. **Unify the three parsers.** Consolidating `world | sentence`, `/read`, and `/ccg` behind a single grammar-to-graph interface (even with selectable backends) would remove the biggest source of user friction and let grammatical readings flow naturally into session facts and comparisons.

# ex06 — Two-Way HPSG/TDL Stochastic Parrot Transformer

Compiles a single LinGO-style two-way HPSG grammar (`parrot.tdl`) into one unified PyTorch `nn.Module` (`TwoWayHPSGParrotTransformer`) with zero gradient steps:

- **Forward HPSG Parser:** Tan et al. (ICLR 2025) stick-breaking attention (no `LayerNorm`, no positional embeddings, implicit `CLAUSE_END` barriers) supporting open-vocabulary nouns & verbs, active/passive voice, modifiers, yes/no & wh-questions, and multi-sentence inputs.
- **In-Transformer Question Detection & Associative DB:** Detects questions (`is_ques`) purely in tensor arithmetic inside `forward()` (no Python `if is_question`), gating associative triple writes and routing between QA mode and stochastic parrot mode.
- **Random-Int Selector:** Takes `seed_int` (`0..maxInt`) directly into `forward()` to select pivot (`subject` vs. `object`, falling back & inverting to passive if the chosen pivot has no outgoing facts yet), matching fact, and response mode (active statement, passive statement, or yes/no / wh-question).
- **Reverse HPSG Realizer:** Compiled directly from the `realization-rule` entries in `parrot.tdl` plus rule-based English verb inflection (`morphology.py`).

## Usage

From `poyaysis/`:

```bash
# Run demo
just cc-parrot

# Interactive REPL (/seed, /memory, /trace, /spec, /sample, /reset, /exit)
just chat-parrot

# Run unit tests
uv run python -m unittest discover -s ex06/tests -v
```

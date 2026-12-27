---
name: whitman
description: Build and inspect ex97 in this directory.
---
Use `just cc-build` to regenerate local weights, `just cc-run` for evaluation,
`just test` for checks and `just repl` for interactive generation.
Use `just cc-lexical` for just the lexical comparison and exhaustive check.
Use `just cc-memory` to rebuild the D witness head and registry. See ex97y/NOTES.md for the controls.
Use `just cc-pairs` to reproduce the three-rule comparison on inner validation poems.
Use `just cc-persistence` to compare late lines under matched prompts, and check contextual token votes against controls.
Use `just cc-addresses` to compare contextual addressing with fixed-address and pre-write controls.
Use `just cc-transfer` for transition, endpoint and no-vote controls.
Use `just cc-bridge` for destination, left-only and known-right comparisons.
Use `just cc-coherence` for role swaps and matched sensory generation. This is also included in `just cc-run`.

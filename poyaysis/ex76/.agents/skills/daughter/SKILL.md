---
name: daughter
description: Build and check the ex76 Daughter C sampler.
---

From poyaysis/ex76 use `just cc-build` to embed the checkpoint and build the Linux AVX2 executable. Use `just cc-test` to compare its log probabilities against daughter.py and `just chat` to sample. Keep generated files in build/.

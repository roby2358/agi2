---
name: echo
description: Reproduce ex80m paired phonetic interventions.
---
Run `just cc-run` with the ex76 checkpoint and ex80 dependencies.
`just cc-draw` generates local arrays. `just cc-report` scores them.
`just cc-check /path/to/build/daughter` compares the first 64 steps to C.
Run `just test` and `just repl` to validate and inspect.

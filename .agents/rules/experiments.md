# Experiment Conventions

Every **experiment** (in `poyaysis/ex*`, as distinct from an exploratory *examination*) must include:
1. A clear **hypothesis** (in `NOTES.md`).
2. A **poem** (`POEM.md`).
3. A **`repl.py`** to exercise the experiment interactively — must be executable (`chmod +x`), use `#!/usr/bin/env -S uv run --locked python` as its shebang, and resolve data paths relative to `__file__` (never hardcoded `/work/agi2/...`) so `cat example.txt | ./repl.py` works from the host.
4. An **`example.txt`** with sample inputs that can be piped into `repl.py`.

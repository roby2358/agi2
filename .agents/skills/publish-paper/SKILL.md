---
name: publish-paper
description: >-
  Render a mini-arXiv markdown paper (e.g. in poyaysis/ or poyaysis/ex*/) to PDF
  using md2pdf.py, copy the resulting PDF into ../yuwakisaweb/papers/, and
  insert or update its entry at the top of ../yuwakisaweb/papers/index.html. Use
  whenever the user asks to render, publish, or update a paper PDF and copy it
  to yuwakisaweb/papers.
---

# Publish Paper (`md` → `pdf` → `yuwakisaweb/papers`)

This skill automates the end-to-end paper publishing pipeline using
[publish_paper.py](./scripts/publish_paper.py).

## Prerequisites

- The source paper lives in `/work/agi2/<dir>/<slug>.md` (e.g. `poyaysis/ex08/<slug>.md` or `poyaysis/<slug>.md`) with a top-level `# Title` and `## Abstract`.
- `weasyprint` and `markdown-it-py` are supplied on-the-fly via `uv run --with ...` (do not use `.venv-container/bin/python` directly, which lacks `weasyprint`).

## Procedure

1. **Run the publish script** from `/work/agi2`, passing a crisp 1–2 sentence `--summary` for `index.html`:

   ```bash
   uv run --with weasyprint --with markdown-it-py \
     python .agents/skills/publish-paper/scripts/publish_paper.py \
     poyaysis/<dir>/<slug>.md \
     --summary "Concise one-sentence summary of the paper."
   ```

   Useful flags:
   - `--dry-run`: preview the render, copy, and HTML snippet without modifying files.
   - `--title "..."`: override the H1 title used in `index.html`.
   - `--no-index`: render and copy the PDF without touching `index.html`.
   - `--dest-dir <path>`: override the default `../yuwakisaweb/papers` target.

2. **Verify the outputs**:
   - Confirm `<dir>/<slug>.pdf` and `../yuwakisaweb/papers/<slug>.pdf` both exist and are non-empty.
   - Confirm the entry in `../yuwakisaweb/papers/index.html` appears at the **top** of `<ul class="paper-list">` (newest to oldest) and has no duplicate `<li>` entries (the script updates in place if `<slug>.pdf` is already listed).

3. **Git commit & push**:
   - Do **not** commit or push automatically unless the user asked you to.
   - When asked, commit and push both `/work/agi2` (`<dir>/<slug>.md` + `.pdf`) and `/work/yuwakisaweb` (`papers/<slug>.pdf` + `papers/index.html`).

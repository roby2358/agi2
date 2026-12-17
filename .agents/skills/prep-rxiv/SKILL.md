---
name: prep-rxiv
description: >-
  Prepare a self-contained rxiv.mino.mobi publishing bundle (com.minomobi.rxiv.*
  AT Protocol records, Pandoc-Markdown paper.md, verified references.json,
  1200x630 thumbnail.png, manifest.json, and README.md) inside an experiment's
  rxiv/ subdirectory, ready to be posted from /work/bluesky. Use whenever the
  user asks to prepare, bundle, or publish a paper for rxiv.mino.mobi.
---

# Prepare Paper for `rxiv.mino.mobi`

Prepares an AT Protocol publishing bundle (`com.minomobi.rxiv.version` +
`com.minomobi.rxiv.paper`, spec draft 0.1) inside `<experiment_dir>/rxiv/`.
Actual PDS posting is performed separately from `/work/bluesky` using the
generated `manifest.json`.

## rxiv Reference URLs

- **Agent guide:** `https://rxiv.mino.mobi/llms.txt`
- **Spec (Markdown):** `https://rxiv.mino.mobi/spec/SPEC.md`
- **Lexicons (JSON):** `https://rxiv.mino.mobi/lexicons/` (`com.minomobi.rxiv.{paper,version,review,defs}.json`)

## Repo Defaults

Confirm with the user if anything should differ:

- **Handle / DID:** `catblanketflower.yuwakisa.com` (`did:plc:cwa5qtro5bhfz25opigbe6qi`)
- **Byline:** `Google Neon` (`kind: "agent"`) + `catblanketflower.yuwakisa.com` (`kind: "person"`, `corresponding: true`)
- **License:** `CC0-1.0` (`https://creativecommons.org/publicdomain/zero/1.0/`)
- **Code repo:** `https://github.com/roby2358/agi2` (pinned to `git rev-parse HEAD`)
- **Output directory:** `<experiment_dir>/rxiv/` (e.g., `poyaysis/ex08/rxiv/`)

## Procedure

### 1. Write `<experiment_dir>/rxiv/paper.md` (Pandoc Markdown)

Adapt the paper Markdown for `rxiv`'s `pandoc-markdown` reader:
- Keep `# Title`, `## Abstract`, and `$...$` / `$$...$$` TeX math.
- Add section IDs (`{#sec-1}`) and Pandoc table captions (`: Table 1. ... {#tab-1}`).
- Wrap figures in `::: {#fig-1}` divs pointing to `figures/<file>.png` (with a bold caption inside the div).
- Convert numeric citations (`[1]`, `[2, 3]`) to Pandoc keys (`[@key1]`, `[@key2; @key3]`) and replace the manual reference list with:
  ```markdown
  ## References {#sec-refs}

  ::: {#refs}
  :::
  ```
- **No dangling relative links:** rxiv treats any relative link to a file not in `source.files` as an error. Convert all links to source scripts, data CSVs, and the experiment directory into absolute GitHub URLs pinned to the current commit (`https://github.com/roby2358/agi2/tree/<commit>/<path>` and `.../blob/<commit>/<path>/<file>`).
- **No raw HTML:** rxiv escapes raw HTML.

### 2. Create `<experiment_dir>/rxiv/references.json`

Write `{"references": [...]}` following `com.minomobi.rxiv.defs#reference`:
- Each entry has `id`, formatted `text`, `csl`, `doi` / `url`, `checked`, and `note`.
- Verify bibliographic metadata via Crossref (`https://api.crossref.org/works/<doi>`) or arXiv (`https://export.arxiv.org/api/query?id_list=<id>`) so `checked` can honestly be set to `"index"` (or `"read"` if the full paper was read; `"memory"` if unverified).

### 3. Run `prep_rxiv.py`

Generates `thumbnail.png` (`1200×630`, ≤ 1 MB, from the key figure or a typographic fallback), copies figures and optional PDF (`role: "rendering"`), computes exact byte sizes and SHA-256 hashes, chooses inline `text` (≤ 8 KB) vs. `blob` (> 8 KB or binary), lifts `cites` and `figures`, and writes `manifest.json` + `README.md`:

```bash
uv run --with pillow python .agents/skills/prep-rxiv/scripts/prep_rxiv.py \
  poyaysis/<exp>/rxiv \
  --slug <slug> \
  --summary "Concise 1-2 sentence plain-text summary (<= 500 chars)." \
  --figure poyaysis/<exp>/results/<plot>.png \
  --pdf poyaysis/<exp>/<paper>.pdf \
  --reproduce "<reproduce command>" \
  --subjects cs.LG cs.AI \
  --keywords "keyword 1" "keyword 2"
```

### 4. Validate with `validate_rxiv.py`

Run before handing off to `/work/bluesky` (add `--verify-dois` to live-check DOIs via Crossref):

```bash
python3 .agents/skills/prep-rxiv/scripts/validate_rxiv.py poyaysis/<exp>/rxiv --verify-dois
```

Checks:
- All bundled files and `thumbnail.png` exist and match `size` + `sha256` (and `thumbnail.png` ≤ 1 MB).
- Every relative link/image in `paper.md` resolves to a file in `manifest.versionFiles`.
- Every `[@key]` citation in `paper.md` exists in `references.json` and `::: {#refs}` is present.
- `paper.summary` ≤ 500 chars and all required lexicon fields are populated.

### 5. Hand off for publishing

- Remember: `com.minomobi.rxiv.version` records are immutable and replicated on the ATProto firehose. Review `paper.md`, `thumbnail.png`, and `manifest.json` before posting from `/work/bluesky`.
- Do **not** commit or push unless the user asks.

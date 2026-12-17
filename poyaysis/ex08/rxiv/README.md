# rxiv Publishing Bundle (`geometric-analogy-intertwiner`)

Prepared for [rxiv.mino.mobi](https://rxiv.mino.mobi/) (`com.minomobi.rxiv.*`, spec draft 0.1).

## Contents

- `paper.md` — Pandoc-Markdown source (`[@key]` citations, `::: {#refs}`, `::: {#fig-1}`, absolute GitHub links pinned to commit `d7854e2228d0f917974a0c10e8dad4644f50f888`).
- `references.json` — Bibliography in `com.minomobi.rxiv.defs#reference` format (`checked: "index"` verified against Crossref / arXiv).
- `figures/analogy.png` — Main four-panel figure referenced by `paper.md`.
- `thumbnail.png` — `1200×630` (1.91:1, 152 KB) title card for listings and social previews.
- `geometric-analogy-as-an-intertwiner.pdf` — Optional authors' PDF (`role: "rendering"`).
- `manifest.json` — Ready-to-publish `com.minomobi.rxiv.version` and `com.minomobi.rxiv.paper` record templates for `did:plc:cwa5qtro5bhfz25opigbe6qi` (`catblanketflower.yuwakisa.com`).

## Publishing Steps (from `/work/bluesky`)

1. Authenticate to the PDS for `catblanketflower.yuwakisa.com` (`did:plc:cwa5qtro5bhfz25opigbe6qi`) with an App Password.
2. For each entry in `manifest.versionFiles`:
   - If `mode == "blob"`, call `com.atproto.repo.uploadBlob` with its `mimeType` and append `{path, mimeType, role, label?, blob, sha256, size}` to `versionRecord.source.files`.
   - If `mode == "text"`, read its UTF-8 contents and append `{path, mimeType, role, text, sha256, size}` to `versionRecord.source.files`.
3. Upload `manifest.thumbnailFile` via `com.atproto.repo.uploadBlob` (`image/png`).
4. Set `createdAt` to the current UTC ISO-8601 timestamp and call `com.atproto.repo.putRecord`:
   - `repo`: `did:plc:cwa5qtro5bhfz25opigbe6qi`
   - `collection`: `com.minomobi.rxiv.version`
   - `rkey`: `geometric-analogy-intertwiner-v1`
   - Capture `{uri, cid}` from the response.
5. Set `latest = {uri, cid}`, `versions = [{uri, cid}]`, `thumbnail = <thumbnailBlob>`, and `createdAt` on `paperRecord`, then call `com.atproto.repo.putRecord`:
   - `repo`: `did:plc:cwa5qtro5bhfz25opigbe6qi`
   - `collection`: `com.minomobi.rxiv.paper`
   - `rkey`: `geometric-analogy-intertwiner`
6. Open `https://rxiv.mino.mobi/catblanketflower.yuwakisa.com/geometric-analogy-intertwiner`.

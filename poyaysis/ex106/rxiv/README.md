# rxiv Publishing Bundle (`relationships-before-representations`)

Prepared for [rxiv.mino.mobi](https://rxiv.mino.mobi/) (`com.minomobi.rxiv.*`, spec draft 0.1).
Pinned commit: `ab90934e763b905b8b8ec0746c8b49a5745caa92`.

## Contents

- `paper.md` (document, `blob`, 24,736 bytes)
- `references.json` (bibliography, `text`, 6,460 bytes)
- `relationships-before-representations.pdf` (rendering, `blob`, 87,277 bytes)
- `thumbnail.png` — `1200×630` title card for listings and social previews.
- `manifest.json` — Ready-to-publish `com.minomobi.rxiv.version` and `com.minomobi.rxiv.paper` templates for `did:plc:cwa5qtro5bhfz25opigbe6qi` (`catblanketflower.yuwakisa.com`).

## Publishing Steps (from `/work/bluesky`)

1. Authenticate to the PDS for `catblanketflower.yuwakisa.com` (`did:plc:cwa5qtro5bhfz25opigbe6qi`) with an App Password.
2. For each entry in `manifest.versionFiles`:
   - If `mode == "blob"`, call `com.atproto.repo.uploadBlob` with its `mimeType` and append `{path, mimeType, role, label?, blob, sha256, size}` to `versionRecord.source.files`.
   - If `mode == "text"`, read its UTF-8 contents and append `{path, mimeType, role, text, sha256, size}` to `versionRecord.source.files`.
3. Upload `manifest.thumbnailFile` via `com.atproto.repo.uploadBlob` (`image/png`).
4. Set `createdAt` (UTC ISO-8601) and call `com.atproto.repo.putRecord`:
   - `repo`: `did:plc:cwa5qtro5bhfz25opigbe6qi`
   - `collection`: `com.minomobi.rxiv.version`
   - `rkey`: `relationships-before-representations-v1`
   - Capture `{uri, cid}` from the response.
5. Set `latest = {uri, cid}`, `versions = [{uri, cid}]`, `thumbnail = <thumbnailBlob>`, and `createdAt` on `paperRecord`, then call `com.atproto.repo.putRecord`:
   - `repo`: `did:plc:cwa5qtro5bhfz25opigbe6qi`
   - `collection`: `com.minomobi.rxiv.paper`
   - `rkey`: `relationships-before-representations`
6. Open `https://rxiv.mino.mobi/catblanketflower.yuwakisa.com/relationships-before-representations`.

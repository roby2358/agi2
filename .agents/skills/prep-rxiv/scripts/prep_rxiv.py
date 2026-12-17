#!/usr/bin/env python3
"""Prepare an rxiv.mino.mobi publishing bundle (com.minomobi.rxiv.*).

Automates thumbnail generation (1200x630 PNG <= 1 MB), file hashing/sizing,
handle->DID resolution, git commit pinning, cite lifting, and manifest.json +
README.md generation inside <out_dir> (default: <paper_dir>/rxiv).

Actual AT Protocol posting is handled separately (e.g. from /work/bluesky).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_HANDLE = "catblanketflower.yuwakisa.com"
DEFAULT_DID = "did:plc:cwa5qtro5bhfz25opigbe6qi"
DEFAULT_AGENT_NAME = "Google Neon"
DEFAULT_REPO_URL = "https://github.com/roby2358/agi2"
DEFAULT_LICENSE_ID = "CC0-1.0"
LICENSE_URLS = {
    "CC0-1.0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/",
    "CC-BY-SA-4.0": "https://creativecommons.org/licenses/by-sa/4.0/",
    "CC-BY-NC-4.0": "https://creativecommons.org/licenses/by-nc/4.0/",
    "MIT": "https://opensource.org/licenses/MIT",
}
INLINE_TEXT_LIMIT = 8192  # rxiv spec recommends inlining text files <= 8 KB


def sha256_and_size(path: Path) -> tuple[str, int]:
    data = path.read_bytes()
    return hashlib.sha256(data).hexdigest(), len(data)


def resolve_did(handle: str) -> str:
    if handle == DEFAULT_HANDLE:
        try:
            url = f"https://public.api.bsky.app/xrpc/com.atproto.identity.resolveHandle?handle={handle}"
            req = urllib.request.Request(url, headers={"User-Agent": "prep-rxiv/1.0"})
            with urllib.request.urlopen(req, timeout=8) as r:
                return json.loads(r.read())["did"]
        except Exception:
            return DEFAULT_DID
    url = f"https://public.api.bsky.app/xrpc/com.atproto.identity.resolveHandle?handle={handle}"
    req = urllib.request.Request(url, headers={"User-Agent": "prep-rxiv/1.0"})
    with urllib.request.urlopen(req, timeout=8) as r:
        return json.loads(r.read())["did"]


def get_git_commit(repo_root: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_root, text=True
        ).strip()
        return out
    except Exception:
        return ""


def extract_title_and_abstract(md_text: str) -> tuple[str, str]:
    title_match = re.search(r"^#\s+(.+?)(?:\s*\{[^}]*\})?\s*$", md_text, re.MULTILINE)
    title = title_match.group(1).strip() if title_match else ""

    abs_match = re.search(
        r"^##\s+Abstract(?:\s*\{[^}]*\})?\s*\n+(.*?)(?=\n---|\n##\s+|\Z)",
        md_text,
        re.MULTILINE | re.DOTALL,
    )
    abstract = abs_match.group(1).strip() if abs_match else ""
    return title, abstract


def make_thumbnail(src_image: Path | None, dst: Path, title: str, byline: str) -> None:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    W, H = 1200, 630
    canvas = Image.new("RGB", (W, H), (255, 255, 255))

    if src_image and src_image.exists():
        src = Image.open(src_image).convert("RGB")
        pad_x, pad_y = 28, 20
        fitted = ImageOps.contain(
            src, (W - 2 * pad_x, H - 2 * pad_y), Image.Resampling.LANCZOS
        )
        canvas.paste(fitted, ((W - fitted.width) // 2, (H - fitted.height) // 2))
    else:
        # Clean typographic fallback card
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, W, 18], fill=(122, 44, 26))
        draw.rectangle([0, H - 18, W, H], fill=(122, 44, 26))
        font_title = ImageFont.load_default(size=44)
        font_sub = ImageFont.load_default(size=24)
        # Simple word-wrap
        words = title.split()
        lines: list[str] = []
        cur = ""
        for w in words:
            cand = f"{cur} {w}".strip()
            if len(cand) > 36 and cur:
                lines.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            lines.append(cur)
        y = max(110, (H - len(lines) * 60) // 2 - 30)
        for line in lines[:6]:
            draw.text((80, y), line, fill=(25, 25, 25), font=font_title)
            y += 58
        draw.text((80, H - 90), byline, fill=(100, 100, 100), font=font_sub)

    dst.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dst, "PNG", optimize=True)
    if dst.stat().st_size > 1_000_000:
        # Fallback to JPEG if PNG exceeds 1 MB PDS thumbnail limit
        jpg = dst.with_suffix(".jpg")
        canvas.save(jpg, "JPEG", quality=90, optimize=True)
        raise RuntimeError(
            f"PNG thumbnail exceeded 1 MB ({dst.stat().st_size} B); saved JPEG at {jpg}"
        )


def parse_figures(md_text: str) -> list[dict[str, Any]]:
    figures: list[dict[str, Any]] = []
    # Match ::: {#fig-...} ... :::
    for m in re.finditer(r":::\s*\{#(fig-[^}\s]+)[^}]*\}\s*\n(.*?)\n:::", md_text, re.DOTALL):
        fig_id, body = m.group(1), m.group(2)
        panels = []
        for img in re.finditer(r"!\[([^\]]*)\]\(([^)]+)\)", body):
            panels.append({"path": img.group(2).strip(), "alt": img.group(1).strip()})
        # Caption: non-image lines
        cap_lines = [
            ln.strip()
            for ln in body.splitlines()
            if ln.strip() and not ln.strip().startswith("![")
        ]
        caption = " ".join(cap_lines)
        caption = re.sub(r"^\*\*Figure\s+\d+\.\*\*\s*", "", caption)
        label_m = re.search(r"(Figure\s+\d+)", " ".join(cap_lines))
        label = label_m.group(1) if label_m else fig_id
        if panels:
            figures.append(
                {"id": fig_id, "label": label, "caption": caption, "panels": panels}
            )
    return figures


def lift_cites(refs_path: Path) -> list[dict[str, Any]]:
    if not refs_path.exists():
        return []
    data = json.loads(refs_path.read_text(encoding="utf-8"))
    items = data["references"] if isinstance(data, dict) else data
    cites = []
    for ref in items:
        c: dict[str, Any] = {"key": ref["id"]}
        for k in ("doi", "url", "uri"):
            if ref.get(k):
                c[k] = ref[k]
        cites.append(c)
    return cites


def build_readme(
    slug: str,
    version_rkey: str,
    handle: str,
    did: str,
    commit: str,
    files: list[dict[str, Any]],
) -> str:
    file_lines = "\n".join(
        f"- `{f['path']}` ({f['role']}, `{f['mode']}`, {f['size']:,} bytes)"
        for f in files
    )
    return f"""# rxiv Publishing Bundle (`{slug}`)

Prepared for [rxiv.mino.mobi](https://rxiv.mino.mobi/) (`com.minomobi.rxiv.*`, spec draft 0.1).
Pinned commit: `{commit}`.

## Contents

{file_lines}
- `thumbnail.png` — `1200×630` title card for listings and social previews.
- `manifest.json` — Ready-to-publish `com.minomobi.rxiv.version` and `com.minomobi.rxiv.paper` templates for `{did}` (`{handle}`).

## Publishing Steps (from `/work/bluesky`)

1. Authenticate to the PDS for `{handle}` (`{did}`) with an App Password.
2. For each entry in `manifest.versionFiles`:
   - If `mode == "blob"`, call `com.atproto.repo.uploadBlob` with its `mimeType` and append `{{path, mimeType, role, label?, blob, sha256, size}}` to `versionRecord.source.files`.
   - If `mode == "text"`, read its UTF-8 contents and append `{{path, mimeType, role, text, sha256, size}}` to `versionRecord.source.files`.
3. Upload `manifest.thumbnailFile` via `com.atproto.repo.uploadBlob` (`image/png`).
4. Set `createdAt` (UTC ISO-8601) and call `com.atproto.repo.putRecord`:
   - `repo`: `{did}`
   - `collection`: `com.minomobi.rxiv.version`
   - `rkey`: `{version_rkey}`
   - Capture `{{uri, cid}}` from the response.
5. Set `latest = {{uri, cid}}`, `versions = [{{uri, cid}}]`, `thumbnail = <thumbnailBlob>`, and `createdAt` on `paperRecord`, then call `com.atproto.repo.putRecord`:
   - `repo`: `{did}`
   - `collection`: `com.minomobi.rxiv.paper`
   - `rkey`: `{slug}`
6. Open `https://rxiv.mino.mobi/{handle}/{slug}`.
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare an rxiv.mino.mobi paper bundle.")
    ap.add_argument("rxiv_dir", type=Path, help="Target rxiv directory containing paper.md (and optional references.json)")
    ap.add_argument("--slug", required=True, help="Paper slug / rkey (e.g. geometric-analogy-intertwiner)")
    ap.add_argument("--version", type=int, default=1, help="Version number (default: 1)")
    ap.add_argument("--summary", required=True, help="1-2 sentence plain-text summary (<= 500 chars)")
    ap.add_argument("--status", default="preprint", choices=["draft", "preprint", "audited", "submitted", "published", "withdrawn"])
    ap.add_argument("--status-note", default="", help="Optional statusNote text")
    ap.add_argument("--subjects", nargs="*", default=["cs.LG", "cs.AI"], help="Subject tags")
    ap.add_argument("--keywords", nargs="*", default=[], help="Keyword list")
    ap.add_argument("--license", dest="license_id", default=DEFAULT_LICENSE_ID, help=f"SPDX license id (default: {DEFAULT_LICENSE_ID})")
    ap.add_argument("--handle", default=DEFAULT_HANDLE, help=f"ATProto handle (default: {DEFAULT_HANDLE})")
    ap.add_argument("--did", default="", help="ATProto DID (resolved from handle if omitted)")
    ap.add_argument("--agent-name", default=DEFAULT_AGENT_NAME, help=f"AI author name (default: {DEFAULT_AGENT_NAME})")
    ap.add_argument("--agent-contribution", default="Designed and executed the experiments, analyzed results, and wrote the manuscript.")
    ap.add_argument("--person-contribution", default="Project direction, framing, editorial review, and AT Protocol publication.")
    ap.add_argument("--repo-url", default=DEFAULT_REPO_URL, help=f"GitHub repo URL (default: {DEFAULT_REPO_URL})")
    ap.add_argument("--repo-path", default="", help="Path within repo (e.g. poyaysis/ex08); inferred if omitted")
    ap.add_argument("--commit", default="", help="Git commit hash; inferred from HEAD if omitted")
    ap.add_argument("--reproduce", default="", help="Command to reproduce results")
    ap.add_argument("--figure", action="append", default=[], help="Copy figure into rxiv/figures/<name> (repeatable)")
    ap.add_argument("--pdf", type=Path, default=None, help="Copy authors' PDF into rxiv/ as role=rendering")
    ap.add_argument("--thumbnail-from", type=Path, default=None, help="Source image to build 1200x630 thumbnail.png from")
    ap.add_argument("--citation-style", default="numeric", choices=["author-year", "numeric", "label"])
    args = ap.parse_args()

    rxiv_dir: Path = args.rxiv_dir.resolve()
    paper_md = rxiv_dir / "paper.md"
    if not paper_md.exists():
        print(f"ERROR: {paper_md} not found. Write the Pandoc-Markdown paper.md first.", file=sys.stderr)
        return 1

    if len(args.summary) > 500:
        print(f"ERROR: --summary is {len(args.summary)} chars (max 500).", file=sys.stderr)
        return 1

    # Infer git root & repo_path
    repo_root = Path.cwd().resolve()
    commit = args.commit or get_git_commit(repo_root)
    repo_path = args.repo_path
    if not repo_path:
        try:
            rel = rxiv_dir.parent.relative_to(repo_root)
            repo_path = rel.as_posix()
        except ValueError:
            repo_path = ""

    # Copy figures if requested
    fig_dir = rxiv_dir / "figures"
    for fstr in args.figure:
        src = Path(fstr).resolve()
        fig_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, fig_dir / src.name)

    # Copy PDF if requested
    pdf_local: Path | None = None
    if args.pdf:
        src_pdf = args.pdf.resolve()
        pdf_local = rxiv_dir / src_pdf.name
        if src_pdf != pdf_local:
            shutil.copy2(src_pdf, pdf_local)

    md_text = paper_md.read_text(encoding="utf-8")
    title, abstract = extract_title_and_abstract(md_text)
    if not title:
        print("ERROR: Could not find '# Title' in paper.md.", file=sys.stderr)
        return 1

    did = args.did or resolve_did(args.handle)
    version_rkey = f"{args.slug}-v{args.version}"

    # Build thumbnail.png
    thumb_path = rxiv_dir / "thumbnail.png"
    thumb_src = args.thumbnail_from.resolve() if args.thumbnail_from else None
    if thumb_src is None and fig_dir.exists():
        imgs = sorted(p for p in fig_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"})
        if imgs:
            thumb_src = imgs[0]
    make_thumbnail(thumb_src, thumb_path, title, f"{args.agent_name} · {args.handle}")
    thumb_sha, thumb_size = sha256_and_size(thumb_path)

    # Collect versionFiles
    version_files: list[dict[str, Any]] = []

    def add_file(rel_path: str, role: str, mime: str | None = None, label: str | None = None) -> None:
        p = rxiv_dir / rel_path
        sha, size = sha256_and_size(p)
        mt = mime or mimetypes.guess_type(p.name)[0] or "application/octet-stream"
        is_text = mt.startswith("text/") or mt in {"application/json"}
        mode = "text" if (is_text and size <= INLINE_TEXT_LIMIT) else "blob"
        entry: dict[str, Any] = {
            "path": rel_path,
            "localPath": rel_path,
            "mimeType": mt,
            "role": role,
            "mode": mode,
            "size": size,
            "sha256": sha,
        }
        if label:
            entry["label"] = label
        version_files.append(entry)

    add_file("paper.md", "document", "text/markdown")

    refs_path = rxiv_dir / "references.json"
    has_refs = refs_path.exists()
    if has_refs:
        add_file("references.json", "bibliography", "application/json")

    if fig_dir.exists():
        for p in sorted(fig_dir.iterdir()):
            if p.is_file():
                add_file(f"figures/{p.name}", "figure")

    # Include any PDF in rxiv_dir as rendering
    for p in sorted(rxiv_dir.glob("*.pdf")):
        add_file(p.name, "rendering", "application/pdf", label="Authors' PDF")

    authors = [
        {
            "name": args.agent_name,
            "kind": "agent",
            "roles": [
                "conceptualization",
                "methodology",
                "software",
                "formal-analysis",
                "investigation",
                "visualization",
                "writing-original-draft",
            ],
            "contribution": args.agent_contribution,
        },
        {
            "name": args.handle,
            "kind": "person",
            "did": did,
            "roles": ["conceptualization", "supervision", "writing-review-editing"],
            "contribution": args.person_contribution,
            "corresponding": True,
        },
    ]

    license_obj: dict[str, str] = {"id": args.license_id}
    if args.license_id in LICENSE_URLS:
        license_obj["url"] = LICENSE_URLS[args.license_id]

    source_obj: dict[str, Any] = {
        "format": "pandoc-markdown",
        "entry": "paper.md",
        "citationStyle": args.citation_style,
        "files": [],
    }
    if has_refs:
        source_obj["bibliography"] = "references.json"

    version_template: dict[str, Any] = {
        "$type": "com.minomobi.rxiv.version",
        "paper": f"at://{did}/com.minomobi.rxiv.paper/{args.slug}",
        "version": args.version,
        "title": title,
        "abstract": abstract,
        "authors": authors,
        "status": args.status,
        "subjects": args.subjects,
        "license": license_obj,
        "source": source_obj,
        "createdAt": "REPLACE_WITH_ISO_UTC_TIMESTAMP",
    }
    if args.status_note:
        version_template["statusNote"] = args.status_note
    if args.keywords:
        version_template["keywords"] = args.keywords

    figures = parse_figures(md_text)
    if figures:
        version_template["figures"] = figures

    cites = lift_cites(refs_path)
    if cites:
        version_template["cites"] = cites

    if args.repo_url:
        code_obj: dict[str, str] = {"repo": args.repo_url}
        if commit:
            code_obj["commit"] = commit
        if repo_path:
            code_obj["path"] = repo_path
        if args.reproduce:
            code_obj["reproduce"] = args.reproduce
        version_template["code"] = code_obj

        if commit and repo_path:
            version_template["links"] = [
                {
                    "url": f"{args.repo_url.rstrip('/')}/tree/{commit}/{repo_path}",
                    "title": f"Experiment code and data ({repo_path})",
                    "kind": "code",
                }
            ]

    paper_template: dict[str, Any] = {
        "$type": "com.minomobi.rxiv.paper",
        "title": title,
        "summary": args.summary,
        "authors": authors,
        "status": args.status,
        "subjects": args.subjects,
        "latest": "REPLACE_WITH_VERSION_STRONGREF",
        "versions": ["REPLACE_WITH_VERSION_STRONGREF"],
        "thumbnail": "REPLACE_WITH_THUMBNAIL_BLOB",
        "createdAt": "REPLACE_WITH_ISO_UTC_TIMESTAMP",
    }

    manifest = {
        "handle": args.handle,
        "did": did,
        "slug": args.slug,
        "versionRkey": version_rkey,
        "thumbnailFile": {
            "localPath": "thumbnail.png",
            "mimeType": "image/png",
            "size": thumb_size,
            "sha256": thumb_sha,
        },
        "versionFiles": version_files,
        "versionRecordTemplate": version_template,
        "paperRecordTemplate": paper_template,
    }

    (rxiv_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (rxiv_dir / "README.md").write_text(
        build_readme(args.slug, version_rkey, args.handle, did, commit, version_files),
        encoding="utf-8",
    )

    print(f"Prepared rxiv bundle in {rxiv_dir}")
    print(f"  Slug:      {args.slug} (version rkey: {version_rkey})")
    print(f"  Identity:  {args.handle} ({did})")
    print(f"  Thumbnail: {thumb_path.name} ({thumb_size:,} B)")
    print(f"  Files:     {len(version_files)} entries in manifest.versionFiles")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

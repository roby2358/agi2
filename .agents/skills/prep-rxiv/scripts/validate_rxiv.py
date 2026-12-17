#!/usr/bin/env python3
"""Validate an rxiv.mino.mobi bundle directory before AT Protocol publishing."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path


def verify_doi(doi: str) -> tuple[bool, str]:
    url = f"https://api.crossref.org/works/{doi}"
    req = urllib.request.Request(url, headers={"User-Agent": "validate-rxiv/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            m = json.loads(r.read())["message"]
            title = (m.get("title") or ["?"])[0]
            return True, title
    except Exception as e:
        return False, str(e)


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate an rxiv bundle directory.")
    ap.add_argument("rxiv_dir", type=Path, help="Path to rxiv bundle directory")
    ap.add_argument("--verify-dois", action="store_true", help="Verify DOIs in references.json against Crossref")
    args = ap.parse_args()

    rxiv_dir = args.rxiv_dir.resolve()
    errors: list[str] = []
    warnings: list[str] = []

    manifest_path = rxiv_dir / "manifest.json"
    if not manifest_path.exists():
        print(f"ERROR: Missing {manifest_path}", file=sys.stderr)
        return 1

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    paper_md_path = rxiv_dir / "paper.md"
    if not paper_md_path.exists():
        errors.append("Missing paper.md")
        paper_text = ""
    else:
        paper_text = paper_md_path.read_text(encoding="utf-8")

    # 1. Check all files listed in manifest exist and match size + sha256
    bundled_paths: set[str] = set()
    for entry in manifest.get("versionFiles", []):
        rel = entry["localPath"]
        bundled_paths.add(entry["path"])
        p = rxiv_dir / rel
        if not p.exists():
            errors.append(f"Missing bundled file: {rel}")
            continue
        data = p.read_bytes()
        if len(data) != entry.get("size"):
            errors.append(f"Size mismatch for {rel}: actual={len(data)}, manifest={entry.get('size')}")
        actual_sha = hashlib.sha256(data).hexdigest()
        if actual_sha != entry.get("sha256"):
            errors.append(f"SHA-256 mismatch for {rel}")
        if entry.get("mode") == "text" and len(data) > 65536:
            errors.append(f"Inline text file {rel} exceeds 65,536 byte lexicon limit")

    # 2. Check thumbnail
    thumb = manifest.get("thumbnailFile")
    if not thumb:
        warnings.append("No thumbnailFile in manifest (link previews will show no image)")
    else:
        tp = rxiv_dir / thumb["localPath"]
        if not tp.exists():
            errors.append(f"Missing thumbnail: {thumb['localPath']}")
        else:
            tdata = tp.read_bytes()
            if len(tdata) > 1_000_000:
                errors.append(f"Thumbnail exceeds 1,000,000 byte limit ({len(tdata)} B)")
            if len(tdata) != thumb.get("size"):
                errors.append(f"Thumbnail size mismatch: actual={len(tdata)}, manifest={thumb.get('size')}")
            if hashlib.sha256(tdata).hexdigest() != thumb.get("sha256"):
                errors.append("Thumbnail SHA-256 mismatch")

    # 3. Check relative links in paper.md resolve against bundled_paths
    for m in re.finditer(r"!?\[[^\]]*\]\(([^)]+)\)", paper_text):
        target = m.group(1).strip().split()[0]
        if target.startswith(("https://", "http://", "mailto:", "#")):
            continue
        clean_target = target.split("#", 1)[0]
        if clean_target not in bundled_paths:
            errors.append(f"Relative link in paper.md not in source.files: {target}")

    # 4. Check raw HTML (rxiv escapes raw HTML)
    if re.search(r"<(div|span|table|img|br|hr|script|style|iframe)\b", paper_text, re.IGNORECASE):
        warnings.append("Raw HTML tag detected in paper.md (rxiv escapes raw HTML)")

    # 5. Check citations vs references.json
    cited = set(re.findall(r"(?<![A-Za-z0-9_])@([A-Za-z][A-Za-z0-9_:-]*)", paper_text))
    refs_path = rxiv_dir / "references.json"
    if refs_path.exists():
        refs_data = json.loads(refs_path.read_text(encoding="utf-8"))
        refs = refs_data["references"] if isinstance(refs_data, dict) else refs_data
        ref_ids = {r["id"] for r in refs}
        missing_refs = cited - ref_ids
        unused_refs = ref_ids - cited
        if missing_refs:
            errors.append(f"Citations in paper.md missing from references.json: {sorted(missing_refs)}")
        if unused_refs:
            warnings.append(f"Entries in references.json not cited in paper.md: {sorted(unused_refs)}")
        if "::: {#refs}" not in paper_text:
            warnings.append("No '::: {#refs}' placement div found in paper.md")
        if args.verify_dois:
            for r in refs:
                if r.get("doi"):
                    ok, info = verify_doi(r["doi"])
                    if ok:
                        print(f"  DOI OK  {r['id']}: {r['doi']} -> {info}")
                    else:
                        errors.append(f"DOI failed for {r['id']} ({r['doi']}): {info}")
    elif cited:
        errors.append(f"paper.md has citations {sorted(cited)} but references.json is missing")

    # 6. Check summary & required fields
    paper_rec = manifest.get("paperRecordTemplate", {})
    ver_rec = manifest.get("versionRecordTemplate", {})
    summary = paper_rec.get("summary", "")
    if len(summary) > 500:
        errors.append(f"paper.summary is {len(summary)} chars (max 500 graphemes)")
    for req in ("paper", "version", "title", "authors", "source"):
        if not ver_rec.get(req):
            errors.append(f"versionRecordTemplate missing required field: {req}")
    if not paper_rec.get("title"):
        errors.append("paperRecordTemplate missing title")

    for w in warnings:
        print(f"WARN:  {w}")
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)

    if errors:
        print(f"\nFAILED with {len(errors)} error(s).", file=sys.stderr)
        return 1

    print(
        f"OK: {rxiv_dir.name} valid ({len(bundled_paths)} bundled files, "
        f"{len(cited)} citations, {len(warnings)} warning(s))."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

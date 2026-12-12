#!/usr/bin/env python3
"""Render a mini-arXiv markdown paper to PDF, copy it to yuwakisaweb/papers,
and insert/update its entry at the top of yuwakisaweb/papers/index.html.

Usage:
    uv run --with weasyprint --with markdown-it-py \
        python .agents/skills/publish-paper/scripts/publish_paper.py \
        papers/my-paper.md \
        --summary "One-sentence description for the papers index."
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_MD2PDF = REPO_ROOT / "papers" / "md2pdf.py"
DEFAULT_DEST_DIR = REPO_ROOT.parent / "yuwakisaweb" / "papers"
INSERT_MARKER = "<!-- Add new papers at the top (newest to oldest) -->"


def extract_title(md_text: str) -> str:
    for line in md_text.splitlines():
        m = re.match(r"^#\s+(.+?)\s*$", line)
        if m:
            return m.group(1).strip()
    raise ValueError("Could not find an H1 (# Title) in markdown file; pass --title.")


def _strip_markdown(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_default_summary(md_text: str) -> str:
    m = re.search(r"^##\s+Abstract\s*\n+(.+?)(?:\n\n|\n##|\Z)", md_text, re.MULTILINE | re.DOTALL)
    if m:
        return _strip_markdown(m.group(1))
    raise ValueError("Could not extract Abstract paragraph; pass --summary.")


def build_entry_html(pdf_name: str, title: str, summary: str) -> str:
    safe_title = html.escape(title, quote=False)
    safe_summary = html.escape(summary, quote=False)
    return (
        f'    <li class="paper">\n'
        f'      <h2><a href="{pdf_name}">{safe_title}</a></h2>\n'
        f'      <p>{safe_summary}</p>\n'
        f'    </li>'
    )


def update_index_html(index_path: Path, pdf_name: str, title: str, summary: str, dry_run: bool) -> str:
    content = index_path.read_text(encoding="utf-8")
    entry = build_entry_html(pdf_name, title, summary)

    existing_re = re.compile(
        r'    <li class="paper">\s*<h2><a href="' + re.escape(pdf_name) + r'">.*?</li>',
        re.DOTALL,
    )
    if existing_re.search(content):
        new_content = existing_re.sub(entry, content, count=1)
        action = "updated existing entry"
    elif INSERT_MARKER in content:
        new_content = content.replace(INSERT_MARKER, f"{INSERT_MARKER}\n{entry}\n", 1)
        action = "inserted at top (below marker)"
    elif '<ul class="paper-list">' in content:
        new_content = content.replace(
            '<ul class="paper-list">',
            f'<ul class="paper-list">\n    {INSERT_MARKER}\n{entry}\n',
            1,
        )
        action = "inserted at top of paper-list"
    else:
        raise ValueError(f"Could not find paper list marker in {index_path}")

    if not dry_run:
        index_path.write_text(new_content, encoding="utf-8")
    return action


def main() -> int:
    parser = argparse.ArgumentParser(description="Render markdown paper to PDF and publish to yuwakisaweb/papers.")
    parser.add_argument("md_path", type=Path, help="Path to the source markdown paper.")
    parser.add_argument("--title", default=None, help="Override paper title for index.html (defaults to H1).")
    parser.add_argument("--summary", default=None, help="Concise blurb for index.html (defaults to Abstract).")
    parser.add_argument("--md2pdf", type=Path, default=DEFAULT_MD2PDF, help="Path to md2pdf.py.")
    parser.add_argument("--dest-dir", type=Path, default=DEFAULT_DEST_DIR, help="Destination papers directory.")
    parser.add_argument("--no-index", action="store_true", help="Skip updating index.html.")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without writing files.")
    args = parser.parse_args()

    md_path = args.md_path.resolve()
    if not md_path.is_file():
        print(f"Error: markdown file not found: {md_path}", file=sys.stderr)
        return 1

    md_text = md_path.read_text(encoding="utf-8")
    title = args.title or extract_title(md_text)
    summary = args.summary or extract_default_summary(md_text)
    pdf_path = md_path.with_suffix(".pdf")
    dest_pdf = args.dest_dir.resolve() / pdf_path.name
    index_path = args.dest_dir.resolve() / "index.html"

    # 1. Render MD -> PDF
    if args.dry_run:
        print(f"[dry-run] render: {md_path} -> {pdf_path}")
    else:
        subprocess.run([sys.executable, str(args.md2pdf), str(md_path)], check=True)
        if not pdf_path.is_file():
            print(f"Error: expected PDF was not created: {pdf_path}", file=sys.stderr)
            return 1

    # 2. Copy PDF -> dest_dir
    if args.dry_run:
        print(f"[dry-run] copy:   {pdf_path} -> {dest_pdf}")
    else:
        args.dest_dir.resolve().mkdir(parents=True, exist_ok=True)
        shutil.copy2(pdf_path, dest_pdf)
        print(f"copied {dest_pdf}")

    # 3. Update index.html
    if not args.no_index:
        if not index_path.is_file():
            print(f"Error: index.html not found: {index_path}", file=sys.stderr)
            return 1
        action = update_index_html(index_path, pdf_path.name, title, summary, dry_run=args.dry_run)
        prefix = "[dry-run] " if args.dry_run else ""
        print(f"{prefix}index:  {action} in {index_path}")
        if args.dry_run:
            print(build_entry_html(pdf_path.name, title, summary))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

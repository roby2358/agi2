#!/usr/bin/env python3
"""Convert a markdown paper to a mini-arXiv style PDF using WeasyPrint.

Adapted from ../jobs/md2pdf.py for short research notes: academic serif
typography, narrow abstract block, booktabs tables, running page numbers,
and lightweight LaTeX math ($...$ and $$...$$) rendered as HTML/CSS.
"""
from __future__ import annotations

import argparse
import html
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt
from weasyprint import CSS, HTML

DEFAULT_CSS = """
@page {
    size: Letter;
    margin: 0.85in 0.95in 0.9in 0.95in;
    @bottom-center {
        content: counter(page);
        font-family: "DejaVu Serif", Georgia, "Times New Roman", serif;
        font-size: 8.5pt;
        color: #555;
    }
}
@page :first {
    @bottom-center { content: none; }
}

body {
    font-family: "Computer Modern Serif", "Latin Modern Roman", "STIX Two Text", "DejaVu Serif", Georgia, "Times New Roman", serif;
    font-size: 9.8pt;
    line-height: 1.42;
    color: #111;
}

h1 {
    font-size: 15.5pt;
    line-height: 1.25;
    font-weight: 700;
    text-align: center;
    margin: 0 0 14pt 0;
    padding-bottom: 8pt;
    border-bottom: 0.75pt solid #ccc;
}

h2 {
    font-size: 11.2pt;
    font-weight: 700;
    margin: 14pt 0 5pt 0;
    break-after: avoid;
    page-break-after: avoid;
}

h3 {
    font-size: 10pt;
    font-weight: 700;
    font-style: italic;
    margin: 10pt 0 3pt 0;
    break-after: avoid;
    page-break-after: avoid;
}

p {
    margin: 0 0 6pt 0;
    text-align: justify;
    hyphens: auto;
    orphans: 3;
    widows: 3;
}

section.abstract {
    margin: 2pt 0.35in 14pt 0.35in;
    font-size: 9.1pt;
    line-height: 1.38;
}
section.abstract h2 {
    font-size: 9.8pt;
    text-align: center;
    letter-spacing: 0.04em;
    margin: 0 0 5pt 0;
}

blockquote {
    margin: 7pt 0.3in;
    padding: 2pt 0 2pt 10pt;
    border-left: 1.5pt solid #888;
    color: #222;
    font-style: italic;
}
blockquote p {
    margin: 0;
    text-align: left;
}

ul, ol {
    margin: 4pt 0 7pt 18pt;
    padding: 0;
}
li {
    margin: 2.5pt 0;
    text-align: justify;
}

code {
    font-family: "DejaVu Sans Mono", "Ubuntu Mono", ui-monospace, monospace;
    font-size: 8.4pt;
    background: #f4f4f4;
    padding: 0.5pt 2.5pt;
    border-radius: 2pt;
}

pre {
    font-family: "DejaVu Sans Mono", "Ubuntu Mono", ui-monospace, monospace;
    font-size: 8.2pt;
    line-height: 1.35;
    background: #f7f7f7;
    border: 0.6pt solid #ddd;
    border-radius: 3pt;
    padding: 6pt 8pt;
    margin: 7pt 0;
    overflow-x: hidden;
    white-space: pre-wrap;
    break-inside: avoid;
    page-break-inside: avoid;
}
pre code {
    background: none;
    padding: 0;
    font-size: inherit;
}

a {
    color: #1a4e8a;
    text-decoration: none;
}

figure {
    margin: 10pt 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
}
figure img {
    max-width: 100%;
    height: auto;
    display: block;
    margin: 0 auto;
}
figcaption {
    font-size: 8.6pt;
    line-height: 1.35;
    color: #444;
    margin-top: 4pt;
    text-align: left;
}

/* Booktabs-style academic tables */
table {
    border-collapse: collapse;
    margin: 10pt auto;
    font-size: 9.1pt;
    line-height: 1.3;
    break-inside: avoid;
    page-break-inside: avoid;
}
thead th {
    border-top: 1.1pt solid #111;
    border-bottom: 0.6pt solid #111;
    padding: 4pt 7pt;
    font-weight: 700;
    text-align: left;
}
tbody td {
    padding: 3pt 7pt;
}
tbody tr:last-child td {
    border-bottom: 1.1pt solid #111;
}
th[style*="text-align:right"], td[style*="text-align:right"] {
    text-align: right;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}

/* References section */
section.references ol {
    font-size: 8.8pt;
    line-height: 1.35;
    margin-left: 16pt;
}
section.references li {
    margin: 3pt 0;
}

/* Math typography */
.math-display {
    display: block;
    text-align: center;
    margin: 9pt 0;
    font-size: 10pt;
    break-inside: avoid;
    page-break-inside: avoid;
}
.math-inline {
    white-space: nowrap;
}
.math-var {
    font-style: italic;
}
.math-rm {
    font-style: normal;
}
.math-op {
    padding: 0 1.5pt;
}
.math-frac {
    display: inline-table;
    vertical-align: middle;
    text-align: center;
    border-collapse: collapse;
    margin: 0 1.5pt;
    font-size: 82%;
    line-height: 1.1;
}
.math-frac-num {
    display: table-row;
}
.math-frac-num > span {
    display: table-cell;
    border-bottom: 0.55pt solid #111;
    padding: 0 2pt 1pt 2pt;
}
.math-frac-den {
    display: table-row;
}
.math-frac-den > span {
    display: table-cell;
    padding: 1pt 2pt 0 2pt;
}
.math-bigop {
    display: inline-table;
    vertical-align: middle;
    text-align: center;
    border-collapse: collapse;
    margin: 0 2pt;
    line-height: 1;
}
.math-bigop-sym {
    display: table-row;
    font-size: 145%;
    line-height: 0.95;
}
.math-bigop-lim {
    display: table-row;
    font-size: 66%;
    line-height: 1.1;
}
.math-subsup {
    display: inline-table;
    vertical-align: -0.22em;
    text-align: left;
    border-collapse: collapse;
    font-size: 68%;
    line-height: 1.05;
    margin-left: 0.5pt;
}
.math-subsup > span {
    display: table-row;
}
.math-inline sub, .math-inline sup,
.math-display sub, .math-display sup {
    font-size: 72%;
    line-height: 0;
}
.math-delim-tall {
    font-size: 145%;
    font-weight: 300;
    vertical-align: middle;
}
"""

GREEK_AND_SYMBOLS: dict[str, str] = {
    "alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε",
    "theta": "θ", "lambda": "λ", "mu": "μ", "pi": "π", "sigma": "σ",
    "tau": "τ", "phi": "φ", "omega": "ω",
    "Gamma": "Γ", "Delta": "Δ", "Theta": "Θ", "Lambda": "Λ",
    "Pi": "Π", "Sigma": "Σ", "Phi": "Φ", "Omega": "Ω",
    "top": "⊤", "times": "×", "pm": "±", "mp": "∓", "cdot": "·",
    "le": "≤", "leq": "≤", "ge": "≥", "geq": "≥", "ne": "≠", "neq": "≠",
    "approx": "≈", "equiv": "≡", "to": "→", "rightarrow": "→",
    "leftarrow": "←", "mapsto": "↦", "in": "∈", "notin": "∉",
    "infty": "∞", "partial": "∂", "nabla": "∇", "ell": "ℓ",
    "ldots": "…", "cdots": "⋯", "dots": "…", "lor": "∨", "land": "∧",
}

SPACES: dict[str, str] = {
    ",": "\u2009",
    ";": "\u2005",
    ":": "\u2005",
    "!": "",
    "quad": "\u2001",
    "qquad": "\u2001\u2001",
}


def _read_group(src: str, pos: int) -> tuple[str, int]:
    """Read either a {braced group} or a single token/command starting at pos."""
    n = len(src)
    while pos < n and src[pos].isspace():
        pos += 1
    if pos >= n:
        return "", pos
    if src[pos] == "{":
        depth = 0
        start = pos + 1
        while pos < n:
            if src[pos] == "{":
                depth += 1
            elif src[pos] == "}":
                depth -= 1
                if depth == 0:
                    return src[start:pos], pos + 1
            pos += 1
        return src[start:], pos
    if src[pos] == "\\":
        end = pos + 1
        if end < n and src[end].isalpha():
            while end < n and src[end].isalpha():
                end += 1
        elif end < n:
            end += 1
        return src[pos:end], end
    return src[pos], pos + 1


def render_math(expr: str, display: bool = False) -> str:
    """Convert a lightweight LaTeX math expression into HTML/CSS."""
    out: list[str] = []
    i = 0
    n = len(expr)

    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue

        # Commands
        if ch == "\\":
            j = i + 1
            if j < n and expr[j].isalpha():
                while j < n and expr[j].isalpha():
                    j += 1
                cmd = expr[i + 1 : j]
            elif j < n:
                cmd = expr[j]
                j += 1
            else:
                break
            i = j

            if cmd in SPACES:
                out.append(SPACES[cmd])
            elif cmd in ("left", "right", "bigl", "bigr", "Bigl", "Bigr"):
                delim, i = _read_group(expr, i)
                delim_html = html.escape(delim.lstrip("\\"))
                if display and cmd in ("left", "right"):
                    out.append(f'<span class="math-delim-tall">{delim_html}</span>')
                else:
                    out.append(delim_html)
            elif cmd == "frac":
                num, i = _read_group(expr, i)
                den, i = _read_group(expr, i)
                out.append(
                    '<span class="math-frac">'
                    f'<span class="math-frac-num"><span>{render_math(num, False)}</span></span>'
                    f'<span class="math-frac-den"><span>{render_math(den, False)}</span></span>'
                    "</span>"
                )
            elif cmd in ("text", "mathrm", "operatorname"):
                content, i = _read_group(expr, i)
                out.append(f'<span class="math-rm">{html.escape(content)}</span>')
            elif cmd == "mathbb":
                content, i = _read_group(expr, i)
                bb = {"R": "ℝ", "N": "ℕ", "Z": "ℤ", "Q": "ℚ", "C": "ℂ"}
                out.append("".join(bb.get(c, html.escape(c)) for c in content))
            elif cmd in ("sum", "prod"):
                sym = "∑" if cmd == "sum" else "∏"
                sub = sup = None
                while i < n:
                    while i < n and expr[i].isspace():
                        i += 1
                    if i < n and expr[i] == "_":
                        sub, i = _read_group(expr, i + 1)
                    elif i < n and expr[i] == "^":
                        sup, i = _read_group(expr, i + 1)
                    else:
                        break
                if display and (sub is not None or sup is not None):
                    top = f'<span class="math-bigop-lim">{render_math(sup, False)}</span>' if sup else ""
                    bot = f'<span class="math-bigop-lim">{render_math(sub, False)}</span>' if sub else ""
                    out.append(
                        f'<span class="math-bigop">{top}'
                        f'<span class="math-bigop-sym">{sym}</span>{bot}</span>'
                    )
                else:
                    piece = sym
                    if sub is not None:
                        piece += f"<sub>{render_math(sub, False)}</sub>"
                    if sup is not None:
                        piece += f"<sup>{render_math(sup, False)}</sup>"
                    out.append(piece)
            elif cmd in GREEK_AND_SYMBOLS:
                out.append(GREEK_AND_SYMBOLS[cmd])
            else:
                out.append(html.escape(cmd))
            continue

        # Subscripts and superscripts (combine adjacent _ and ^ cleanly)
        if ch in ("_", "^"):
            sub = sup = None
            while i < n and expr[i] in ("_", "^"):
                kind = expr[i]
                group, i = _read_group(expr, i + 1)
                if kind == "_":
                    sub = group
                else:
                    sup = group
                while i < n and expr[i].isspace():
                    i += 1
            if sub is not None and sup is not None:
                out.append(
                    '<span class="math-subsup">'
                    f"<span>{render_math(sup, False)}</span>"
                    f"<span>{render_math(sub, False)}</span>"
                    "</span>"
                )
            elif sub is not None:
                out.append(f"<sub>{render_math(sub, False)}</sub>")
            elif sup is not None:
                out.append(f"<sup>{render_math(sup, False)}</sup>")
            continue

        # Braced group
        if ch == "{":
            group, i = _read_group(expr, i)
            out.append(render_math(group, False))
            continue

        # Operators
        if ch in ("=", "+", "<", ">"):
            out.append(f'<span class="math-op">{html.escape(ch)}</span>')
            i += 1
            continue
        if ch == "-":
            out.append("−")
            i += 1
            continue

        # Latin variables italicized
        if ch.isalpha():
            out.append(f'<span class="math-var">{ch}</span>')
            i += 1
            continue

        out.append(html.escape(ch))
        i += 1

    return "".join(out)


def extract_math(markdown_text: str) -> tuple[str, dict[str, str]]:
    """Replace $$...$$ and $...$ with placeholders before Markdown parsing."""
    placeholders: dict[str, str] = {}

    def store(rendered: str, display: bool) -> str:
        key = f"MATHPLACEHOLDER{len(placeholders)}END"
        cls = "math-display" if display else "math-inline"
        tag = "div" if display else "span"
        placeholders[key] = f'<{tag} class="{cls}">{rendered}</{tag}>'
        return key

    # Display math first
    text = re.sub(
        r"\$\$\s*(.*?)\s*\$\$",
        lambda m: "\n\n" + store(render_math(m.group(1), display=True), True) + "\n\n",
        markdown_text,
        flags=re.DOTALL,
    )
    # Inline math (single $...$, not crossing blank lines)
    text = re.sub(
        r"(?<!\$)\$(?!\$)([^\n$]+?)(?<!\$)\$(?!\$)",
        lambda m: store(render_math(m.group(1), display=False), False),
        text,
    )
    return text, placeholders


def wrap_sections(body_html: str) -> str:
    """Wrap Abstract and References sections for arXiv-style layout."""
    body_html = re.sub(
        r"(<h2>Abstract</h2>.*?)(?=<h2\b|\Z)",
        r'<section class="abstract">\1</section>',
        body_html,
        count=1,
        flags=re.DOTALL,
    )
    body_html = re.sub(
        r"(<h2>References</h2>.*)\Z",
        r'<section class="references">\1</section>',
        body_html,
        count=1,
        flags=re.DOTALL,
    )
    return body_html


def main() -> int:
    ap = argparse.ArgumentParser(description="Markdown paper -> mini-arXiv PDF (WeasyPrint)")
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path)
    ap.add_argument("-c", "--css", type=Path, help="optional CSS file")
    args = ap.parse_args()

    if not args.input.is_file():
        print(f"input not found: {args.input}", file=sys.stderr)
        return 1

    output = args.output or args.input.with_suffix(".pdf")
    css_text = args.css.read_text(encoding="utf-8") if args.css else DEFAULT_CSS

    raw_md = args.input.read_text(encoding="utf-8")
    md_with_tokens, placeholders = extract_math(raw_md)

    md = MarkdownIt("commonmark", {"html": True, "breaks": False}).enable("table")
    body_html = md.render(md_with_tokens)
    for key, rendered in placeholders.items():
        body_html = body_html.replace(f"<p>{key}</p>", rendered)
        body_html = body_html.replace(key, rendered)
    body_html = wrap_sections(body_html)

    html_doc = f"<!doctype html><html><head><meta charset='utf-8'></head><body>{body_html}</body></html>"
    HTML(string=html_doc, base_url=str(args.input.resolve().parent)).write_pdf(
        str(output), stylesheets=[CSS(string=css_text)]
    )
    print(f"wrote {output}")
    return 0


def cli() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    cli()

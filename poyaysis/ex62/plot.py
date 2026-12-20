"""Write a dependency-free gain plot from the stored selection path."""

import json
from pathlib import Path

here = Path(__file__).resolve().parent
rows = json.loads((here / "results.json").read_text())["choices"]
parts = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 360" font-family="sans-serif" font-size="14" fill="#293447">',
    '<rect width="760" height="360" fill="white"/>',
    '<text x="40" y="30" font-size="18">Selection loss reduction per added head (× 1,000)</text>',
]
for i in range(4):
    y = 290 - 70 * i
    parts.append(
        f'<path d="M70 {y}H720" stroke="#dae0e9"/><text x="32" y="{y + 5}">{i / 2}</text>'
    )
for i in range(12):
    parts.append(f'<text x="{80 + 57 * i}" y="315" text-anchor="middle">{i + 1}</text>')
for k, (key, color) in enumerate(
    zip(("incremental", "standalone", "structural"), ("#00765c", "#bd5000", "#6055bb"))
):
    pts = [(80 + 57 * i, 290 - 140000 * g) for i, g in enumerate(rows[key]["gains"])]
    path = " ".join(f"{x},{y:.2f}" for x, y in pts)
    parts.append(
        f'<polyline fill="none" stroke="{color}" points="{path}" stroke-width="2"/>'
    )
    parts.extend(
        f'<circle cx="{x}" cy="{y:.2f}" r="4" fill="{color}"/>' for x, y in pts
    )
    parts.append(f'<text x="{160 + 190 * k}" y="346" fill="{color}">{key}</text>')
(here / "gain.svg").write_text("\n".join(parts + ["</svg>"]) + "\n")

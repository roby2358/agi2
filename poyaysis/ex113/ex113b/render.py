"""Show all six measured relations without flattening the embedding."""

import numpy as np


def draw(scales):
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="850" height="740" viewBox="0 0 850 740">',
        '<rect width="100%" height="100%" fill="#faf8f2"/>',
        '<g font-family="sans-serif" fill="#213549">',
        '<text x="30" y="40" font-size="24">Whitman · four successive directions</text>',
        '<text x="30" y="68">Mean cosine by closest earlier direction to D · rows and columns A B C D</text>',
    ]
    for i, (width, s) in enumerate(scales.items()):
        y = 130 + i * 145
        svg.append(
            f'<text x="30" y="{y+50}">{width} token{"s" if width>1 else ""}</text>'
        )
        for j, (key, row) in enumerate(s["routes"].items()):
            x = 145 + j * 230
            svg.append(
                f'<text x="{x}" y="{y-10}">D nearest {key} · {row["share"]:.1%}</text>'
            )
            a = np.eye(4)
            a[np.triu_indices(4, 1)] = row["mean"]
            a = np.maximum(a, a.T) if False else a + a.T - np.eye(4)
            for (r, c), v in np.ndenumerate(a):
                color = "#13797b" if v >= 0 else "#c7551a"
                left = x + c * 44
                top = y + r * 26
                svg.append(
                    f'<rect x="{left}" y="{top}" width="43" height="25" fill="{color}" opacity="{abs(v):.3f}"/>'
                )
                ink = "white" if abs(v) > 0.65 else "#142738"
                svg.append(
                    f'<text x="{left+21}" y="{top+17}" text-anchor="middle" font-size="12" fill="{ink}">{v:.2f}</text>'
                )
    svg.append(
        '<text x="30" y="720">Teal positive · orange negative · saturation follows magnitude · ties excluded from means</text></g></svg>'
    )
    return "\n".join(svg) + "\n"

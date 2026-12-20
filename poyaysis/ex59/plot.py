"""Render registry rank curves as a standalone SVG."""

from math import log10


def plot(curves, nstories=500):
    sizes = [nstories // 10, nstories // 5, nstories // 2, nstories]
    dx = 330 / log10(nstories * 8)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 850 315" font-family="sans-serif" font-size="13" fill="#172844">',
        '<rect width="850" height="315" fill="white"/>',
    ]

    def label(x, y, text, color="#172844"):
        parts.append(f'<text x="{x}" y="{y}" fill="{color}">{text}</text>')

    for x, key, title in [
        (55, "support", "Passages per cluster"),
        (480, "strength", "Candidate strength ÷ population"),
    ]:
        label(x, 26, title)
        top = (
            4 * ((max(curves[f"0-{s}"]["support"][0] for s in sizes) + 3) // 4)
            if key == "support"
            else 1
        )
        for n in range(5):
            y = 240 - n * 47
            label(x - 36, y + 4, f"{top * n / 4:g}")
            parts.append(f'<path d="M{x} {y}h335" stroke="#d5dee7"/>')
        for rank in (1, 10, 100, 1000):
            label(x + dx * log10(rank), 261, rank)
        label(x + 308, 261, "rank")
        for j, (size, color) in enumerate(
            zip(sizes, ["#7c69b5", "#cf7720", "#008479", "#153965"])
        ):
            vals = curves[f"0-{size}"][key]
            scale = top if key == "support" else len(vals)
            pts = " ".join(
                f"{x + dx * log10(i + 1):.2f},{240 - 188 * v / scale:.2f}"
                for i, v in enumerate(vals)
            )
            parts.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="1.8" points="{pts}"/>'
            )
            if x == 55:
                label(160 + j * 145, 296, f"{size} stories", color)
    return "\n".join(parts + ["</svg>"]) + "\n"

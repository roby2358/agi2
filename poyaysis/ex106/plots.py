import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    ROOT = Path(__file__).resolve().parent
    return ROOT, json, mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Relationships Before Representations — Companion Plots

        Interactive plots for `relationships-before-representations.md`, loaded directly from the saved `results.json` files:
        1. **Rank sweep (`ex106e`)**: reconstruction error (mean row TV) vs. unseen-pair discrimination and directed order.
        2. **Cross-band specialization (`ex106b`)**: four overlapping heads at width 256 across lag bands and semantic retrieval.
        3. **Matched coordinate budgets (`ex106f`)**: independent slices vs. story-only, immediate-only, joint, and unrestricted embeddings.
        """
    )
    return


@app.cell
def _(ROOT, json, mo, np, plt):
    _data = json.loads((ROOT / "ex106e" / "results.json").read_text())
    _rank_keys = sorted(_data["ranks"].keys(), key=int)
    _rank_labels = [
        f"Uncomp.\n({k})" if int(k) == max(int(r) for r in _rank_keys) else k
        for k in _rank_keys
    ]
    _x = np.arange(len(_rank_keys))

    _tv = [_data["ranks"][k]["tv"]["head"] for k in _rank_keys]
    _head_random = [100.0 * _data["ranks"][k]["random"]["head"]["mean"] for k in _rank_keys]
    _head_unseen = [100.0 * _data["ranks"][k]["unseen"]["head"]["mean"] for k in _rank_keys]
    _direct_unseen = [100.0 * _data["ranks"][k]["unseen"]["direct"]["mean"] for k in _rank_keys]
    _ppmi_cos = [100.0 * _data["ranks"][k]["unseen"]["ppmi_cos"]["mean"] for k in _rank_keys]
    _direction = [100.0 * _data["ranks"][k]["direction"] for k in _rank_keys]

    _fig1, (_ax1, _ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    _ax1.plot(_x, _head_unseen, "o-", label="Shared head (unseen)", linewidth=2)
    _ax1.plot(_x, _direct_unseen, "s--", label="Direct truncated (unseen)", alpha=0.85)
    _ax1.plot(_x, _ppmi_cos, "^-", label="PPMI cosine (unseen)", linewidth=2)
    _ax1.plot(_x, _head_random, "d:", label="Shared head (random)", alpha=0.75)
    _ax1.axhline(50.0, color="gray", linestyle=":", linewidth=1)
    _ax1.set_xticks(_x)
    _ax1.set_xticklabels(_rank_labels)
    _ax1.set_xlabel("Rank")
    _ax1.set_ylabel("Accuracy (%)")
    _ax1.set_title("ex106e: Semantic Generalization vs. Rank")
    _ax1.set_ylim(47, 68)
    _ax1.grid(alpha=0.3)
    _ax1.legend(fontsize=8)

    _color_dir = "#1f77b4"
    _color_tv = "#d62728"
    _ax2.plot(_x, _direction, "o-", color=_color_dir, label="Directed order (ex106a)", linewidth=2)
    _ax2.set_xticks(_x)
    _ax2.set_xticklabels(_rank_labels)
    _ax2.set_xlabel("Rank")
    _ax2.set_ylabel("Directed Order Accuracy (%)", color=_color_dir)
    _ax2.tick_params(axis="y", labelcolor=_color_dir)
    _ax2.set_ylim(60, 76)
    _ax2.grid(alpha=0.3)

    _ax2_r = _ax2.twinx()
    _ax2_r.plot(_x, _tv, "s--", color=_color_tv, label="Mean row TV ↓", linewidth=2)
    _ax2_r.set_ylabel("Mean Row TV (lower is better)", color=_color_tv)
    _ax2_r.tick_params(axis="y", labelcolor=_color_tv)
    _ax2_r.set_ylim(-0.02, 0.72)
    _ax2.set_title("ex106e: Direction & Distribution Error vs. Rank")

    _lines_l, _labels_l = _ax2.get_legend_handles_labels()
    _lines_r, _labels_r = _ax2_r.get_legend_handles_labels()
    _ax2.legend(_lines_l + _lines_r, _labels_l + _labels_r, loc="center right", fontsize=8)

    _fig1.tight_layout()
    mo.vstack([mo.md("## 1. Rank Sweep (`ex106e`)"), _fig1])
    return


@app.cell
def _(ROOT, json, mo, np, plt):
    _data = json.loads((ROOT / "ex106b" / "results.json").read_text())
    _bands = _data["bands"]
    _heads = [f"Lag {lo}" if lo == hi else f"Lag {lo}–{hi}" for lo, hi in _bands]
    _cols = _heads + ["Story", "Unseen"]
    _w256 = _data["widths"]["256"]["heads"]
    _matrix = np.array(
        [
            [100.0 * v for v in h["direction"]] + [100.0 * v for v in h["semantic"]]
            for h in _w256
        ]
    )

    _fig2, _heat_ax = plt.subplots(figsize=(8.5, 4.2))
    _im = _heat_ax.imshow(_matrix, cmap="YlGnBu", vmin=50, vmax=90, aspect="auto")
    _heat_ax.set_xticks(np.arange(len(_cols)))
    _heat_ax.set_yticks(np.arange(len(_heads)))
    _heat_ax.set_xticklabels(_cols)
    _heat_ax.set_yticklabels(_heads)
    _heat_ax.set_xlabel("Evaluation Task")
    _heat_ax.set_ylabel("Attention Head")
    _heat_ax.set_title("ex106b: Four-Head Specialization at Shared Width 256 (%)")

    for _i in range(_matrix.shape[0]):
        for _j in range(_matrix.shape[1]):
            _val = _matrix[_i, _j]
            _text_color = "white" if _val > 72 else "black"
            _heat_ax.text(
                _j, _i, f"{_val:.2f}", ha="center", va="center", color=_text_color, fontsize=9
            )

    _heat_ax.axvline(3.5, color="white", linewidth=2.5)
    _fig2.colorbar(_im, ax=_heat_ax, label="Accuracy (%)")
    _fig2.tight_layout()
    mo.vstack([mo.md("## 2. Cross-Band Specialization (`ex106b`)"), _fig2])
    return


@app.cell
def _(ROOT, json, mo, np, plt):
    _data = json.loads((ROOT / "ex106f" / "results.json").read_text())
    _keys = ["independent", "story", "immediate", "joint"]
    _geoms = ["Independent", "Story", "Immediate", "Joint"]
    _x_g = np.arange(len(_geoms))
    _width = 0.35

    _b64 = _data["budgets"]["64"]
    _b128 = _data["budgets"]["128"]
    _ref = _data["reference"]

    _dir_64 = [100.0 * _b64[k]["own"] for k in _keys]
    _dir_128 = [100.0 * _b128[k]["own"] for k in _keys]
    _dir_unr = 100.0 * _ref["own"]

    _story_64 = [100.0 * _b64[k]["semantic"][0] for k in _keys]
    _story_128 = [100.0 * _b128[k]["semantic"][0] for k in _keys]
    _story_unr = 100.0 * _ref["semantic"][0]

    _tv_64 = [_b64[k]["tv"] for k in _keys]
    _tv_128 = [_b128[k]["tv"] for k in _keys]
    _tv_unr = _ref["tv"]

    _fig3, _axes = plt.subplots(1, 3, figsize=(13, 4.2))

    for _bar_ax, _v64, _v128, _vunr, _title, _ylabel, _ylim in [
        (_axes[0], _dir_64, _dir_128, _dir_unr, "Own-Band Direction", "Accuracy (%)", (48, 70)),
        (_axes[1], _story_64, _story_128, _story_unr, "Story Retrieval (10k)", "Accuracy (%)", (50, 65)),
        (_axes[2], _tv_64, _tv_128, _tv_unr, "Mean Row TV ↓", "Total Variation", (0.72, 0.87)),
    ]:
        _bar_ax.bar(_x_g - _width / 2, _v64, _width, label="64 coords/word")
        _bar_ax.bar(_x_g + _width / 2, _v128, _width, label="128 coords/word")
        _bar_ax.axhline(_vunr, color="black", linestyle="--", linewidth=1.2, label="Unrestricted (512)")
        _bar_ax.set_xticks(_x_g)
        _bar_ax.set_xticklabels(_geoms, rotation=15)
        _bar_ax.set_title(_title)
        _bar_ax.set_ylabel(_ylabel)
        _bar_ax.set_ylim(*_ylim)
        _bar_ax.grid(axis="y", alpha=0.3)

    _axes[0].legend(fontsize=8, loc="lower left")
    _fig3.suptitle("ex106f: Matched Vocabulary-Coordinate Budgets", y=1.02)
    _fig3.tight_layout()
    mo.vstack([mo.md("## 3. Matched Coordinate Budgets (`ex106f`)"), _fig3])
    return


if __name__ == "__main__":
    app.run()

import marimo

__generated_with = "0.10.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np

    return mo, np, plt


@app.cell
def _(mo):
    mo.md(
        """
        # Relationships Before Representations — Companion Plots

        Interactive plots for `relationships-before-representations.md` (`ex106`, `ex106a`–`ex106f`):
        1. **Rank sweep (`ex106e`)**: reconstruction error (mean row TV) vs. unseen-pair discrimination and directed order.
        2. **Cross-band specialization (`ex106b`)**: four overlapping heads at width 256 across lag bands and semantic retrieval.
        3. **Matched coordinate budgets (`ex106f`)**: independent slices vs. story-only, immediate-only, joint, and unrestricted embeddings.
        """
    )
    return


@app.cell
def _(mo, np, plt):
    # ex106e rank sweep data
    ranks = [8, 16, 32, 64, 128, 256, 512, 1843]
    rank_labels = ["8", "16", "32", "64", "128", "256", "512", "Full\n(1843)"]
    x = np.arange(len(ranks))

    tv = [0.6559, 0.6298, 0.5914, 0.5372, 0.4904, 0.4077, 0.2793, 0.0000]
    head_random = [60.27, 61.33, 61.94, 62.27, 62.07, 62.35, 62.03, 61.44]
    head_unseen = [59.26, 60.74, 61.58, 60.74, 60.62, 56.45, 55.26, 50.00]
    direct_unseen = [60.48, 61.20, 61.37, 60.88, 60.19, 56.51, 55.52, 50.00]
    ppmi_cos = [60.74, 62.68, 64.16, 64.94, 64.68, 63.95, 63.20, 63.31]
    direction = [63.96, 69.13, 71.09, 72.52, 73.35, 73.60, 73.35, 73.45]

    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(x, head_unseen, "o-", label="Shared head (unseen)", linewidth=2)
    ax1.plot(x, direct_unseen, "s--", label="Direct truncated (unseen)", alpha=0.85)
    ax1.plot(x, ppmi_cos, "^-", label="PPMI cosine (unseen)", linewidth=2)
    ax1.plot(x, head_random, "d:", label="Shared head (random)", alpha=0.75)
    ax1.axhline(50.0, color="gray", linestyle=":", linewidth=1)
    ax1.set_xticks(x)
    ax1.set_xticklabels(rank_labels)
    ax1.set_xlabel("Rank")
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("ex106e: Semantic Generalization vs. Rank")
    ax1.set_ylim(47, 68)
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=8)

    color_dir = "#1f77b4"
    color_tv = "#d62728"
    ax2.plot(x, direction, "o-", color=color_dir, label="Directed order (ex106a)", linewidth=2)
    ax2.set_xticks(x)
    ax2.set_xticklabels(rank_labels)
    ax2.set_xlabel("Rank")
    ax2.set_ylabel("Directed Order Accuracy (%)", color=color_dir)
    ax2.tick_params(axis="y", labelcolor=color_dir)
    ax2.set_ylim(60, 76)
    ax2.grid(alpha=0.3)

    ax2_r = ax2.twinx()
    ax2_r.plot(x, tv, "s--", color=color_tv, label="Mean row TV ↓", linewidth=2)
    ax2_r.set_ylabel("Mean Row TV (lower is better)", color=color_tv)
    ax2_r.tick_params(axis="y", labelcolor=color_tv)
    ax2_r.set_ylim(-0.02, 0.72)
    ax2.set_title("ex106e: Direction & Distribution Error vs. Rank")

    lines_l, labels_l = ax2.get_legend_handles_labels()
    lines_r, labels_r = ax2_r.get_legend_handles_labels()
    ax2.legend(lines_l + lines_r, labels_l + labels_r, loc="center right", fontsize=8)

    fig1.tight_layout()
    mo.vstack([mo.md("## 1. Rank Sweep (`ex106e`)"), fig1])
    return


@app.cell
def _(mo, np, plt):
    # ex106b cross-band matrix at width 256
    heads = ["Lag 1", "Lag 1–5", "Lag 6–16", "Lag 1–64"]
    cols = ["Lag 1", "Lag 1–5", "Lag 6–16", "Lag 1–64", "Story", "Unseen"]
    matrix = np.array(
        [
            [89.57, 59.17, 50.11, 51.16, 51.88, 52.27],
            [81.93, 64.42, 51.54, 51.37, 58.34, 56.88],
            [54.13, 55.92, 56.13, 54.89, 59.22, 59.32],
            [55.52, 55.15, 55.40, 56.33, 61.36, 58.94],
        ]
    )

    fig2, ax = plt.subplots(figsize=(8.5, 4.2))
    im = ax.imshow(matrix, cmap="YlGnBu", vmin=50, vmax=90, aspect="auto")
    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(heads)))
    ax.set_xticklabels(cols)
    ax.set_yticklabels(heads)
    ax.set_xlabel("Evaluation Task")
    ax.set_ylabel("Attention Head")
    ax.set_title("ex106b: Four-Head Specialization at Shared Width 256 (%)")

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            val = matrix[i, j]
            text_color = "white" if val > 72 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=9)

    ax.axvline(3.5, color="white", linewidth=2.5)
    fig2.colorbar(im, ax=ax, label="Accuracy (%)")
    fig2.tight_layout()
    mo.vstack([mo.md("## 2. Cross-Band Specialization (`ex106b`)"), fig2])
    return


@app.cell
def _(mo, np, plt):
    # ex106f matched budget comparison
    geoms = ["Independent", "Story", "Immediate", "Joint"]
    x_g = np.arange(len(geoms))
    width = 0.35

    dir_64 = [62.30, 51.54, 63.65, 62.59]
    dir_128 = [63.88, 52.15, 64.65, 65.45]
    dir_unr = 66.75

    story_64 = [57.56, 61.97, 52.99, 58.55]
    story_128 = [57.84, 61.42, 53.79, 58.00]
    story_unr = 57.69

    tv_64 = [0.8424, 0.8209, 0.8460, 0.8141]
    tv_128 = [0.8244, 0.8158, 0.8238, 0.7912]
    tv_unr = 0.7573

    fig3, axes = plt.subplots(1, 3, figsize=(13, 4.2))

    for ax, v64, v128, vunr, title, ylabel, ylim in [
        (axes[0], dir_64, dir_128, dir_unr, "Own-Band Direction", "Accuracy (%)", (48, 70)),
        (axes[1], story_64, story_128, story_unr, "Story Retrieval (10k)", "Accuracy (%)", (50, 65)),
        (axes[2], tv_64, tv_128, tv_unr, "Mean Row TV ↓", "Total Variation", (0.72, 0.87)),
    ]:
        ax.bar(x_g - width / 2, v64, width, label="64 coords/word")
        ax.bar(x_g + width / 2, v128, width, label="128 coords/word")
        ax.axhline(vunr, color="black", linestyle="--", linewidth=1.2, label="Unrestricted (512)")
        ax.set_xticks(x_g)
        ax.set_xticklabels(geoms, rotation=15)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", alpha=0.3)

    axes[0].legend(fontsize=8, loc="lower left")
    fig3.suptitle("ex106f: Matched Vocabulary-Coordinate Budgets", y=1.02)
    fig3.tight_layout()
    mo.vstack([mo.md("## 3. Matched Coordinate Budgets (`ex106f`)"), fig3])
    return


if __name__ == "__main__":
    app.run()

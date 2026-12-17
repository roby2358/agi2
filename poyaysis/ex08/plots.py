import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(out):
    data = np.genfromtxt(
        out / "scores.csv", delimiter=",", names=True, dtype=None, encoding="utf8"
    )
    import csv

    with (out / "summary.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            "noise k anchors method trials top1 top3 mrr error D_minus_method_top1 paired_SE".split()
        )
        for noise, k, n in sorted(set(zip(data["noise"], data["k"], data["anchors"]))):
            block = data[
                (data["noise"] == noise) & (data["k"] == k) & (data["anchors"] == n)
            ]
            for method in "ABCDE":
                part = block[block["method"] == method]
                delta = block["top1"][block["method"] == "D"] - part["top1"]
                writer.writerow(
                    [
                        noise,
                        k,
                        n,
                        method,
                        len(part),
                        *[part[key].mean() for key in ["top1", "top3", "mrr"]],
                        part["error"].mean() if method != "A" else "",
                        delta.mean(),
                        delta.std(ddof=1) / np.sqrt(len(delta))
                        if len(delta) > 1
                        else "",
                    ]
                )
    dims = np.loadtxt(out / "dimensions.csv", delimiter=",", skiprows=1)
    fig, axs = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    a, b, c, d = axs.flat
    labels = ["Random", "Anchor LS", "Procrustes", "Aligned relations", "Mismatched"]
    colors = ["#777777", "#3665b5", "#b45416", "#007858", "#a04484"]
    for ax in axs.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.2)
        if ax != c:
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.set_ylim(-0.03, 1.05)
            ax.set_ylabel("Top-1 accuracy")
    for key, label, color in zip("ABCDE", labels, colors):
        z = data[(data["method"] == key) & (data["k"] == 8)]
        for ax, sub, col in [
            (a, z[z["noise"] == 0], "anchors"),
            (b, z[z["anchors"] == 3], "noise"),
        ]:
            xs = np.unique(sub[col])
            ys = [sub["top1"][sub[col] == x].mean() for x in xs]
            ax.plot(xs, ys, "o-", color=color, label=label, ms=4)
        if key == "D":
            for noise in np.unique(z["noise"]):
                part = z[(z["anchors"] == 3) & (z["noise"] == noise)]
                d.scatter(
                    part["error"], part["top1"], alpha=0.55, s=13, label=f"{noise:.0%}"
                )
    a.set(xlabel="Anchors", title="Clean graphs · 8 dimensions")
    a.legend(frameon=False, fontsize=9)
    b.set(xlabel="Rewired destinations", title="Three anchors · 8 dimensions")
    b.xaxis.set_major_formatter(PercentFormatter(1))
    for k in np.unique(dims[:, 1]):
        c.plot(dims[dims[:, 1] == k, 2:].mean(0), "o-", label=f"k = {int(k)}", ms=4)
    c.legend(frameon=False)
    c.set(
        title="Clean graphs · three anchors",
        ylabel="Mean remaining dimensions",
        xlabel="Relationship types added",
    )
    d.set(
        title="Aligned relations · three anchors · 8 dimensions",
        xlabel="Normalized intertwining error",
    )
    d.legend(title="Noise", frameon=False)
    fig.savefig(out / "analogy.png", dpi=160)
    plt.close(fig)

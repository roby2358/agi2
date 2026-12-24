import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    import marimo as mo
    import plotly.graph_objects as go

    data = json.loads(Path(__file__).with_name("group_sweep.json").read_text())
    return data, go, mo


@app.cell
def _(mo):
    mo.md("""
    # How many groups does Daughter need?
    **ex80 · First-layer attention** — We chose 41 to match a manual classification.
    Here we cut two Ward trees at every size from 2 to 384. Frequency weighting
    gives common characters more influence. Uniform weighting gives each character one vote.

    Each point compares the most likely next character with the frozen model on
    the same prefixes. Only the first layer's attention tables change. The cached
    sample covers 32 generated sequences and 12 shuffled vocabulary sequences of 64
    characters each. This measures imitation, not the quality of a poem.
    """)
    return


@app.cell
def _(data, mo):
    budgets = [f"{a:,} pairs + {b} values" for a, b in data["budgets"]]
    cut = mo.ui.slider(
        2, 384, value=16, show_value=True, label="Groups", full_width=True
    )
    sample = mo.ui.radio(["Poems", "Shuffled"], value="Poems", inline=True)
    budget = mo.ui.dropdown(budgets, value=budgets[0], label="Exceptions")
    target = mo.ui.slider(60, 100, value=90, show_value=True, label="Target %")
    mo.vstack([cut, mo.hstack([sample, budget, target], wrap=True)])
    return budget, budgets, cut, sample, target


@app.cell
def _(budget, budgets, cut, data, go, mo, sample, target):
    _col = int(sample.value == "Shuffled")
    _n = data["sizes"][_col]
    _index = budgets.index(budget.value)
    _costs = [4 * a + 256 * b for a, b in data["budgets"]]
    _full = 4 * 384**2 + 256 * 384
    _charts = [go.Figure() for _ in range(3)]
    _summary = []
    for _name, _color in [("frequency", "#147d78"), ("uniform", "#b65c26")]:
        _rows = data["runs"][_name]["rows"]
        _x = [r[0] for r in _rows]
        _rates = [[100 * h[_col] / _n for h in r[2]] for r in _rows]
        _y = [r[_index] for r in _rates]
        _size = [100 * (r[1] + _costs[_index]) / _full for r in _rows]
        _need = [
            next((i for i, v in enumerate(r) if v >= target.value), None)
            for r in _rates
        ]
        _at = cut.value - 2
        _first = next((x for x, y in zip(_x, _y) if y >= target.value), "—")
        _summary.append(
            [
                _name,
                f"{_y[_at]:.2f}%",
                f"{_size[_at]:.2f}%",
                str(_first),
                budgets[_need[_at]] if _need[_at] is not None else "Beyond sweep",
            ]
        )
        for _fig, _xs, _ys in zip(_charts, [_x, _x, _size], [_y, _need, _y]):
            _fig.add_scatter(
                x=_xs,
                y=_ys,
                name=_name,
                mode="lines",
                line_color=_color,
                customdata=_x,
                hovertemplate="%{customdata} groups · %{y:.2f}<extra>%{fullData.name}</extra>",
            )
            _fig.add_scatter(
                x=[_xs[_at]],
                y=[_ys[_at]],
                mode="markers",
                marker=dict(color=_color, size=11),
                showlegend=False,
                hoverinfo="skip",
            )
    for _i, (_fig, _title) in enumerate(
        zip(
            _charts,
            [
                "Next-character agreement (%)",
                "Smallest tested correction budget reaching target",
                "Agreement (%) versus table size",
            ],
        )
    ):
        _fig.update_layout(
            title=_title,
            height=330,
            margin=dict(t=50, b=40, l=40, r=10),
            xaxis_title="Groups"
            if _i < 2
            else "Numerical entries (% of exact first-layer tables)",
            legend=dict(orientation="h", y=-0.22),
        )
        if _i < 2:
            _fig.add_vline(x=cut.value, line_dash="dot", line_color="gray")
        if _i == 1:
            _fig.update_yaxes(
                tickvals=list(range(len(budgets))),
                ticktext=budgets,
                range=[-0.3, len(budgets) - 0.7],
                automargin=True,
            )
        else:
            _fig.add_hline(y=target.value, line_dash="dot", line_color="gray")
    mo.vstack(
        [
            mo.md(f"### {cut.value} groups · {_n:,} predictions"),
            mo.ui.table(
                [
                    dict(
                        zip(
                            [
                                "Weight",
                                "Agreement",
                                "Table size",
                                "First cut ≥ target",
                                "Budget at selected cut",
                            ],
                            r,
                        )
                    )
                    for r in _summary
                ],
                selection=None,
            ),
            mo.md(
                "First cut uses the selected budget. A single crossing can reflect sampling noise. Dots mark the selected cut."
            ),
            _charts[0],
            _charts[1],
            mo.md(
                "Gaps mean no tested budget reached the target. Corrections restore exact entries in order of frequency-weighted error."
            ),
            _charts[2],
            mo.md(
                "Size counts four numbers per occupied score rule or pair correction and 256 per group or value correction. It excludes indices and the rest of the model. Redundant corrections still cost space."
            ),
        ]
    )
    return


@app.cell
def _(mo):
    scheme = mo.ui.radio(
        ["frequency", "uniform"], value="uniform", inline=True, label="Inspect tree"
    )
    mo.vstack([mo.md("## Which characters stay together?"), scheme])
    return (scheme,)


@app.cell
def _(cut, data, go, mo, scheme):
    _tree = data["runs"][scheme.value]["tree"]
    _groups = {
        i: [c.replace("\n", "↵").replace(" ", "␣")] for i, c in enumerate(data["vocab"])
    }
    for _a, _b, _ in _tree[: 384 - cut.value]:
        _groups[_a].extend(_groups.pop(_b))
    _nodes = {i: "".join(g) for i, g in _groups.items()}
    for _a, _b, _cost in _tree[384 - cut.value :]:
        _nodes[_a] = (_nodes[_a], _nodes.pop(_b), _cost)

    def _diagram(root):
        labels, x, y = [], [], []

        def visit(node):
            if isinstance(node, str):
                labels.append(node)
                return 0, len(labels)
            left, right, cost = node
            a, u = visit(left)
            b, v = visit(right)
            height = cost**0.5
            x.extend([a, height, height, b, None])
            y.extend([u, u, v, v, None])
            return height, (u + v) / 2

        visit(root)
        fig = go.Figure(
            go.Scatter(x=x, y=y, mode="lines", line_color="#147d78", hoverinfo="skip")
        )
        fig.add_scatter(
            x=[0] * len(labels),
            y=list(range(1, len(labels) + 1)),
            text=labels,
            mode="markers",
            marker_size=5,
            hovertemplate="%{text}<extra></extra>",
        )
        fig.update_yaxes(
            tickvals=list(range(1, len(labels) + 1)),
            ticktext=[s[:10] + ("…" if len(s) > 10 else "") for s in labels],
            automargin=True,
        )
        fig.update_layout(
            showlegend=False,
            height=max(280, 21 * len(labels)),
            margin=dict(t=12, b=40, r=10),
            xaxis_title="Square root of Ward merge cost",
        )
        return fig

    mo.vstack(
        [
            mo.md(
                "Each leaf represents a group at this cut. Hover over its dot for the full membership. ↵ is a newline and ␣ a space."
            ),
            mo.ui.table(
                [
                    {"Size": len(g), "Members": "".join(g)}
                    for g in sorted(_groups.values(), key=len, reverse=True)
                ],
                selection=None,
            ),
            mo.Html(
                '<div style="max-height:660px;overflow:auto">'
                + mo.as_html(_diagram(next(iter(_nodes.values())))).text
                + "</div>"
            ),
        ]
    )
    return


if __name__ == "__main__":
    app.run()

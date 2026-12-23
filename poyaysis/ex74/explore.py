# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo==0.26.1", "plotly==7.2.0"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    from pathlib import Path
    from statistics import median

    import marimo as mo
    import plotly.graph_objects as go

    return Path, go, json, median, mo


@app.cell
def _(Path, json, median):
    _root = Path(__file__).resolve().parent
    _base = json.loads((_root / "results.json").read_text())
    workload = _base["workload"]
    _results = _base["results"]
    gpu = _results.get("tensor_cuda", {})
    _separate = _root / "cuda-results.json"
    if "trials_ms" not in gpu and _separate.exists():
        _cuda = json.loads(_separate.read_text())
        for _key in ("query", "records", "bytes", "batches", "batch_limit",
                     "totals", "manifest_sha256", "ndjson_sha256"):
            if workload[_key] != _cuda["workload"][_key]:
                raise ValueError(f"CUDA workload differs in {_key}. Rerun just cc-cuda.")
        if _cuda["workload"].get("model_sha256") == workload.get("model_sha256"):
            gpu = _cuda["results"]["tensor_cuda"]

    samples = {}
    if "packed_asm" in _results:
        samples["Packed · AVX-512 asm"] = _results["packed_asm"]["trials_ms"]
    samples.update({
        "Packed · native": _results["packed"]["trials_ms"],
        "Packed · SSE2": _results["packed_sse2"]["trials_ms"],
        "Talos": _results["talos"]["trials_ms"],
        "Tensor · CPU": _results["tensor_cpu"]["trials_ms"],
    })
    if "trials_ms" in gpu:
        samples["GPU · end to end"] = gpu["trials_ms"]
        samples["GPU · resident"] = gpu["resident"]["trials_ms"]
    medians = {k: median(v) for k, v in samples.items()}
    names = sorted(samples, key=medians.get)
    palette = ["#065f46", "#087e77", "#35a69a", "#ce770a", "#8053b1", "#2859bc", "#478bd2"]
    colors = dict(zip(samples, palette))
    return colors, gpu, medians, names, samples, workload


@app.cell(hide_code=True)
def _(mo, workload):
    _red, _blue = workload["totals"]
    mo.md(f"""
    # How much does representation cost?
    **EX74   /   Counting circles by color**

    Each implementation reads the same {workload['records']:,} JSON records in
    {workload['batches']} batches. Only the shape field counts. A red square with
    a note saying “circle” contributes nothing.

    **{_red:,} red circles**  ·  **{_blue:,} blue circles**  ·  **{workload['bytes']:,} input bytes**
    """)


@app.cell(hide_code=True)
def _(mo, names):
    metric = mo.ui.radio(["Milliseconds", "Records/s", "MB/s", "Speedup"], inline=True, value="Milliseconds")
    baseline = mo.ui.dropdown(names, value="Tensor · CPU", label="Compare against")
    mo.vstack([metric, baseline])
    return baseline, metric


@app.cell(hide_code=True)
def _(baseline, colors, go, medians, metric, mo, names, workload):
    _ref = medians[baseline.value]
    _mode = metric.value
    _values = [{
        "Milliseconds": t,
        "Records/s": workload["records"] * 1000 / t,
        "MB/s": workload["bytes"] / 1000 / t,
        "Speedup": _ref / t,
    }[_mode] for t in map(medians.get, names)]
    _labels = [f"{v:,.3g}" if v < 1 else f"{v:,.2f}" for v in _values]
    _fig = go.Figure(go.Scatter(
        x=_values, y=names, mode="markers+text", text=_labels,
        textposition="middle right", cliponaxis=False,
        marker=dict(size=15, color=[colors[k] for k in names]),
        customdata=[[_ref / medians[k], medians[k]] for k in names],
        hovertemplate="%{y}<br>%{customdata[1]:,.3f} ms<br>%{customdata[0]:.4g}× baseline throughput<extra></extra>",
    ))
    _fig.add_vline(x=_values[names.index(baseline.value)], line_dash="dot", line_color="#94a3b8")
    _direction = "lower is faster" if _mode == "Milliseconds" else "higher is faster"
    _fig.update_layout(
        template="plotly_white", height=335, margin=dict(t=15, b=50, r=100),
        xaxis=dict(type="log", title=f"{_mode} · logarithmic scale · {_direction}"),
        yaxis=dict(autorange="reversed", showgrid=True, automargin=True),
    )
    mo.vstack([
        mo.md(f"**{names[0]}** processed **{_ref / medians[names[0]]:,.2f}×** the records per second of **{baseline.value}** (dotted line). Hover for median time and relative throughput."),
        _fig,
    ])


@app.cell(hide_code=True)
def _(gpu, medians, mo):
    if "trials_ms" in gpu:
        _end = medians["GPU · end to end"]
        _resident = medians["GPU · resident"]
        _note = f"""
        ## What changes when the data stays on the GPU?

        On the **{gpu['gpu']}**, median time fell from **{_end:.2f} ms** to
        **{_resident:.2f} ms** ({1 - _resident / _end:.1%} less time).
        Peak PyTorch allocation across both runs was {gpu['peak_allocated_bytes']/2**20:.1f} MiB.

        End to end includes framing bytes, copying inputs and returning each batch total.
        The resident run starts with framed device inputs and synchronizes once per corpus.
        The gap combines all three changes. Neither run measures peak GPU throughput.
        """
    else:
        _note = "CUDA measurements are missing. Run `just cc-cuda` on a CUDA host and restart the notebook."
    mo.md(_note)


@app.cell(hide_code=True)
def _(mo, names):
    selected = mo.ui.multiselect(names, value=["Talos"], label="Show trials for")
    mo.vstack([mo.md("""
    ## How stable were the timings?

    Each point is one complete pass after warmup. The dotted line marks each
    implementation’s own median. Select several to compare variation across runs.
    """), selected])
    return (selected,)


@app.cell(hide_code=True)
def _(colors, go, medians, mo, samples, selected):
    _fig = go.Figure()
    for _name in selected.value:
        _times = samples[_name]
        _fig.add_scatter(
            name=_name, x=list(range(1, len(_times)+1)),
            y=[t / medians[_name] - 1 for t in _times], customdata=_times,
            mode="lines+markers", line_color=colors[_name],
            hovertemplate="Pass %{x} · %{customdata:.4f} ms · %{y:+.2%}<extra>%{fullData.name}</extra>",
        )
    _fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8")
    _fig.update_layout(
        template="plotly_white", height=320, margin=dict(t=15, b=45),
        xaxis=dict(title="Timed pass", dtick=1),
        yaxis=dict(title="Time relative to median", tickformat=".1%"),
        legend=dict(orientation="h", y=-0.25),
    )
    _fig if selected.value else mo.md("Choose an implementation to see its trials.")


@app.cell(hide_code=True)
def _(medians, mo, names, samples, workload):
    _rows = "\n".join(
        f"| {k} | {len(samples[k])} | {min(samples[k]):,.3f} | {medians[k]:,.3f} | {max(samples[k]):,.3f} |"
        for k in names
    )
    mo.md(f"""
    ### Corpus times in milliseconds

    | Implementation | Passes | Min | Median | Max |
    |:---|---:|---:|---:|---:|
    {_rows}

    **Scope.** Packed code assumes valid input under ex72’s bounded grammar.
    Talos handles a broader language. Tensor runs use float32 and batches of up
    to {workload['batch_limit']} records. The comparison covers repeated queries
    over a small in-memory corpus. File I/O and compilation are excluded.

    Input SHA-256  `{workload['ndjson_sha256']}`
    """.replace("\n    ", "\n"))


if __name__ == "__main__":
    app.run()

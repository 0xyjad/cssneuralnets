"""Paired Chrome style-recalculation microbenchmarks on validation inputs."""

import json, re
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from benchmarks.run import MEASURE
from training.train import dataset, forward, layers
from compiler.css import export
from cascading import render


def main():
    _, _, x, _, _, _ = dataset(196)
    x = x[:260]
    student = json.loads(Path("limits/results/selection.json").read_text())["model"]
    d = np.load("limits/models/" + student + ".npz")
    ls = [(d[f"w{i}"], d[f"b{i}"]) for i in range(2)]
    css = Path("limits/models/" + student + ".css").read_text()
    dense = export(layers("196-64-10"))
    baseline = Path("demo/model.min.css").read_text()
    flat = render([(w, b, 1, i == 0) for i, (w, b) in enumerate(dense)])
    staged = flat.replace("--s0:", "}#sink{--s0:", 1)
    untyped = re.sub(r"@property --h0_\d+\{[^}]+\}", "", flat)
    private = css.replace("inherits:true", "inherits:false").replace(
        '--winner{syntax:"<number>";inherits:false',
        '--winner{syntax:"<number>";inherits:true',
    )
    inputs = "".join(f"<input type=checkbox id=p{i}>" for i in range(196))
    checked = "".join(f".network:has(#p{i}:checked){{--x{i}:1}}" for i in range(196))
    cases = [
        ("original", baseline, dense),
        ("flat", flat, dense),
        ("two DOM stages", staged, dense),
        ("untyped hidden", untyped, dense),
        ("sparse grouped", css, ls),
        (
            "sparse flat",
            render([(w, b, 1, i == 0) for i, (w, b) in enumerate(ls)], grouped=False),
            ls,
        ),
        ("196 descendants", css, ls),
        ("private intermediates", private, ls),
        ("binary inline", css, ls),
        ("binary :has()", css + checked, ls),
    ]
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        for label, style, params in cases:
            page = b.new_page()
            children = (
                inputs
                if label
                in [
                    "196 descendants",
                    "private intermediates",
                    "binary inline",
                    "binary :has()",
                ]
                else ""
            )
            page.set_content(
                "<style>"
                + style
                + "</style><div class=network id=node>"
                + children
                + "<div id=sink></div></div>"
            )
            # Force the last stage (or the classifier node for single-stage cases).
            measure = (
                MEASURE.replace("getComputedStyle(node)", "getComputedStyle(sink)")
                if label == "two DOM stages"
                else MEASURE
            )
            data = (x >= 0.5).astype(float) if label.startswith("binary") else x
            if label == "binary :has()":
                measure = measure.replace(
                    "node.style.setProperty('--x'+i,xs[i])",
                    "node.children[i].checked=!!xs[i]",
                )
            page.evaluate(measure, data[:20].tolist())
            obs = np.concatenate(
                [
                    page.evaluate(measure, data[i : i + 30].tolist())
                    for i in range(20, len(x), 30)
                ]
            )
            ref = forward(data[20:], params)[1].argmax(1)
            rows.append(
                dict(
                    layout=label,
                    n=len(ref),
                    matches=int((obs[:, 0] == ref).sum()),
                    p50=float(np.median(obs[:, 2])),
                    p95=float(np.percentile(obs[:, 2], 95)),
                    write=float(np.median(obs[:, 1])),
                    bytes=len(style),
                )
            )
            page.close()
    Path("limits/results/topology.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

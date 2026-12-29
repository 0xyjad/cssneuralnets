"""Validation-only ablations on the selected MNIST model."""

import json
import numpy as np
from pathlib import Path
from playwright.sync_api import sync_playwright
from benchmarks.run import MEASURE
from compiler.css import compile_css, compact, export
from training.train import dataset, layers, forward

r = max(
    (r for r in json.loads(Path("results/training.json").read_text()) if r["n"] > 64),
    key=lambda r: r["validation"],
)
_, _, x, y, _, _ = dataset(r["n"])
ls = export(layers(r["name"]))
(w, b), (v, c) = ls
keep = np.argsort(np.linalg.norm(w, axis=0) * np.linalg.norm(v, axis=1))[len(b) // 4 :]
rows = []
with sync_playwright() as p:
    browser = p.chromium.launch(channel="chrome")
    for label, net, chunk in [
        ("chunk32", ls, 32),
        ("unchunked", ls, 1000),
        ("structured75", [(w[:, keep], b[keep]), (v[keep], c)], 32),
    ]:
        page = browser.new_page()
        css = compact(compile_css(net, chunk))
        page.set_content("<style>" + css + "</style><div class=network id=node></div>")
        _, z = forward(x, net)
        page.evaluate(MEASURE, x[:20].tolist())
        pred, _, t = np.array(page.evaluate(MEASURE, x[20:120].tolist())).T
        assert np.array_equal(pred, z[20:120].argmax(1))
        rows.append(
            dict(
                name=label,
                bytes=len(css),
                validation=float(np.mean(z.argmax(1) == y)),
                median_ms=float(np.median(t)),
            )
        )
        page.close()
Path("results/ablations.json").write_text(json.dumps(rows, indent=2))

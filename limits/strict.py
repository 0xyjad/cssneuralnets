"""Build and verify a scriptless MNIST instrument using the baseline stylesheet."""

from pathlib import Path
import json, numpy as np
from playwright.sync_api import sync_playwright
from training.train import dataset, layers, forward
from compiler.css import export

ROOT = Path("limits")


def build():
    _, _, _, _, x, y = dataset(196)
    ids = [int(np.where(y == k)[0][0]) for k in range(10)]
    # CSS properties carry actual pooled grayscale intensities at float32 precision.
    rules = []
    buttons = []
    for idx in ids:
        buttons.append(
            f'<label><input type="radio" name="mode" id="s{idx}"> {idx}</label>'
        )
        pixels = ";".join(f"--x{i}:{v:.9g}" for i, v in enumerate(x[idx]) if v)
        rules.append(f".network:has(#s{idx}:checked){{{pixels}}}")
    cells = []
    for i in range(196):
        rules.append(f".network:has(#draw:checked):has(#p{i}:checked){{--x{i}:1}}")
        cells.append(
            f'<label style="--ink:var(--x{i},0)"><input type="checkbox" aria-label="Row {i // 14 + 1}, column {i % 14 + 1}" id="p{i}"></label>'
        )
    page = (
        """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>MNIST · Strict worksheet</title>
<link rel="stylesheet" href="../demo/model.min.css"><link rel="stylesheet" href="../demo/interface.css"><style>
.network{display:block}.bench{display:flex;gap:5vw;flex-wrap:wrap;margin:18px 0}.grid{display:grid;width:min(350px,85vw);aspect-ratio:1;grid-template-columns:repeat(14,1fr);grid-template-rows:repeat(14,1fr)}
.grid label{background:color-mix(in srgb,#292d25 calc(var(--ink)*100%),#f6f4ec);border:1px solid #bbb7;position:relative}.grid input{opacity:0;width:100%;height:100%;margin:0}.grid label:focus-within{outline:2px solid #b40;z-index:1}
form:not(:has(#draw:checked)) .grid{pointer-events:none}fieldset{border:1px solid #c9c9bc}fieldset label{display:inline-block;margin:3px}
"""
        + "".join(rules)
        + """</style><header><b>COMPUTING INSTRUMENTS</b><a href="../demo/index.html">Drawing instrument ↗</a></header><h1>MNIST worksheet</h1><p>14 × 14 inputs · 64 hidden units · native HTML controls</p><form class="network"><fieldset><legend>Input source · official test image index</legend><label><input id="draw" type="radio" name="mode" checked>Binary grid</label>"""
        + "".join(buttons)
        + """</fieldset><div class="bench"><div class="grid">"""
        + "".join(cells)
        + """</div><div><h2>Prediction</h2><output class="prediction"></output></div></div><button type="reset">Reset worksheet</button></form></html>"""
    )
    (ROOT / "strict.html").write_text(page)
    return ids


def verify():
    ids = build()
    _, _, _, _, x, y = dataset(196)
    ls = export(layers("196-64-10"))
    binary = (x >= 0.5).astype(float)
    binary_scores = forward(binary, ls)[1]
    records = []
    with sync_playwright() as p:
        for engine in ["chrome", "firefox", "webkit"]:
            b = getattr(p, "chromium" if engine == "chrome" else engine).launch(
                **({"channel": "chrome"} if engine == "chrome" else {})
            )
            page = b.new_page(java_script_enabled=False)
            urls = []
            page.on("request", lambda req: urls.append(req.url))
            page.goto((ROOT / "strict.html").resolve().as_uri())
            assert page.locator("script").count() == 0

            def check(pixels):
                vals = page.locator("form").evaluate(
                    """e=>{const c=getComputedStyle(e);return [...Array.from({length:196},(_,i)=>+(c.getPropertyValue('--x'+i)||0)),...Array.from({length:10},(_,i)=>+c.getPropertyValue('--s'+i)),+c.getPropertyValue('--winner')]}"""
                )
                scores = forward(pixels.astype(float), ls)[1]
                np.testing.assert_allclose(vals[:196], pixels, atol=1e-7)
                np.testing.assert_allclose(
                    vals[196:-1], scores, atol=0.00025, rtol=0.00002
                )
                assert vals[-1] == scores.argmax()

            for idx in ids:
                page.locator(f"#s{idx}").check()
                check(x[idx])
            page.locator("#draw").check()
            for i in np.flatnonzero(binary[0]):
                page.locator(f"#p{i}").check()
            check(binary[0])
            page.locator("button").click()
            check(np.zeros(196))
            assert all(u.startswith("file:") for u in urls)
            records.append(
                dict(
                    engine=engine,
                    version=b.version,
                    sample_ids=ids,
                    binary_id=0,
                    reset=True,
                )
            )
            if engine == "chrome":
                page.locator(f"#s{ids[2]}").check()
                page.screenshot(path="limits/figures/worksheet.png")
            b.close()
    (ROOT / "results/strict.json").write_text(
        json.dumps(
            dict(
                runs=records,
                threshold=0.5,
                binarized_reference_correct=int((binary_scores.argmax(1) == y).sum()),
                n=len(y),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    verify()

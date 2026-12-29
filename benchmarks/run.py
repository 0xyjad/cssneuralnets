"""Run from the repository root with python -m benchmarks.run."""

import csv, gzip, json, platform, subprocess, time
from pathlib import Path
import brotli, numpy as np
from playwright.sync_api import sync_playwright
from sklearn.model_selection import StratifiedShuffleSplit
from compiler.css import compile_css, compact, export
from training.train import dataset, forward, layers

# The page writes pixels and reads browser-computed values only.
MEASURE = """(batch)=>batch.map(xs=>{
 const start=performance.now();
 for(let i=0;i<xs.length;i++) node.style.setProperty('--x'+i,xs[i]);
 const written=performance.now(), cs=getComputedStyle(node);
 const win=Number(cs.getPropertyValue('--winner'));
 return [win,written-start,performance.now()-written]
})"""


def main():
    train = json.loads(Path("results/training.json").read_text())
    selected = max((r for r in train if r["n"] > 64), key=lambda r: r["validation"])[
        "name"
    ]
    rows = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome")
        for r in train:
            n = r["n"]
            name = r["name"]
            _, _, _, _, xt, yt = dataset(n)
            variants = [("default", 4, 0, False)]
            if name == selected:
                variants += [("rounded", 2, 0, False), ("sparse-int8", 4, 0.05, True)]
            for label, digits, threshold, quant in variants:
                ls = export(layers(name), digits, threshold, quant)
                css = compile_css(ls)
                mini = compact(css)
                page = browser.new_page()
                page.set_content("<div id=node class=network></div>")
                parse, first = page.evaluate(
                    """s=>{let sheet=new CSSStyleSheet(),t=performance.now();sheet.replaceSync(s);let u=performance.now();document.adoptedStyleSheets=[sheet];getComputedStyle(node).getPropertyValue('--winner');return [u-t,performance.now()-u]}""",
                    mini,
                )
                count = (
                    len(yt)
                    if n == 64 or (name == selected and label == "default")
                    else 500
                )
                ids = (
                    np.arange(len(yt))
                    if count == len(yt)
                    else next(
                        StratifiedShuffleSplit(
                            1, test_size=count, random_state=417
                        ).split(xt, yt)
                    )[1]
                )
                hidden, z = forward(xt, ls)
                reference = z.argmax(1)
                page.evaluate(MEASURE, xt[ids[:20]].tolist())
                measurements = []
                for batch in np.array_split(ids, (count + 39) // 40):
                    measurements.extend(page.evaluate(MEASURE, xt[batch].tolist()))
                pred, write, warm = np.array(measurements).T
                keys = [
                    f"h{i}_{j}" for i, h in enumerate(hidden) for j in range(h.shape[1])
                ] + [f"s{i}" for i in range(10)]

                def inspect(idx):
                    page.evaluate(MEASURE, [xt[idx].tolist()])
                    actual = page.evaluate(
                        "keys=>keys.map(k=>parseFloat(getComputedStyle(node).getPropertyValue('--'+k)))",
                        keys,
                    )
                    expected = np.concatenate([h[idx] for h in hidden] + [z[idx]])
                    np.testing.assert_allclose(
                        actual, expected, rtol=2e-5, atol=0.00025
                    )
                    return max(abs(actual - expected))

                error = max(inspect(idx) for idx in ids[:12])
                assert np.array_equal(pred, reference[ids])
                row = dict(
                    **r,
                    variant=label,
                    samples=count,
                    export_accuracy=float(np.mean(reference == yt)),
                    css_accuracy=float(np.mean(pred == yt[ids])),
                    agreement=float(np.mean(pred == reference[ids])),
                    max_probe_error=error,
                    raw=len(css),
                    minified=len(mini),
                    gzip=len(gzip.compress(mini.encode())),
                    brotli=len(brotli.compress(mini.encode())),
                    declarations=css.count(";"),
                    dense_ops=int(sum(2 * np.count_nonzero(w) for w, b in ls) + r["h"]),
                    parse_ms=parse,
                    first_ms=first,
                    write_median_ms=float(np.median(write)),
                )
                for q in (50, 95, 99):
                    row[f"warm_p{q}_ms"] = float(np.percentile(warm, q))
                rows.append(row)
                print(name, label, row["css_accuracy"], row["warm_p50_ms"], flush=True)
                meta = dict(
                    browser=browser.version,
                    os=platform.platform(),
                    cpu=subprocess.check_output(
                        ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
                    ).strip(),
                    selected=selected,
                    rows=rows,
                )
                Path("results/benchmarks.json").write_text(json.dumps(meta, indent=2))
                with open("results/comparison.csv", "w") as f:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                    writer.writerows(rows)
                page.close()


if __name__ == "__main__":
    main()

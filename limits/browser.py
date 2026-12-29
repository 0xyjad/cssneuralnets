"""Evaluate a frozen stylesheet on every official image, logging every class discrepancy."""

import argparse, json, platform
from pathlib import Path
import numpy as np
from playwright.sync_api import sync_playwright
from training.train import dataset, forward, layers
from compiler.css import export
from benchmarks.run import MEASURE


def run(name, engines):
    _, _, _, _, x, y = dataset(196)
    root = Path("limits/models") / name
    if name == "baseline":
        css = Path("demo/model.min.css").read_text()
        ls = export(layers("196-64-10"))
    else:
        css = root.with_suffix(".css").read_text()
        data = np.load(root.with_suffix(".npz"))
        ls = [(data[f"w{i}"], data[f"b{i}"]) for i in range(len(data.files) // 2)]
    z = forward(x, ls)[1]
    # Read logits after the timed winner read to preserve baseline timing boundary.
    measure = MEASURE.replace(
        "return [win,written-start,performance.now()-written]",
        """return [win,written-start,performance.now()-written,...Array.from({length:10},(_,i)=>parseFloat(cs.getPropertyValue('--s'+i)))]""",
    )
    with sync_playwright() as p:
        for engine in engines:
            b = getattr(p, "chromium" if engine == "chrome" else engine).launch(
                **({"channel": "chrome"} if engine == "chrome" else {})
            )
            page = b.new_page()
            page.set_content(
                "<style>" + css + "</style><div id=node class=network></div>"
            )
            page.evaluate(measure, x[:20].tolist())
            obs = np.concatenate(
                [
                    page.evaluate(measure, x[i : i + 40].tolist())
                    for i in range(0, len(x), 40)
                ]
            )
            idx = np.where(obs[:, 0] != z.argmax(1))[0]
            out = Path(f"limits/results/{name}-{engine}")
            np.savez_compressed(out.with_suffix(".npz"), observed=obs)
            err = abs(obs[:, 3:] - z)
            record = dict(
                engine=engine,
                version=b.version,
                os=platform.platform(),
                model=name,
                n=len(y),
                correct=int((obs[:, 0] == y).sum()),
                winner_disagreements=idx.tolist(),
                max_logit_error=float(err.max()),
                outside_tolerance=np.argwhere(
                    err > 0.00025 + 0.00002 * abs(z)
                ).tolist(),
                p50_p95_p99_ms=np.percentile(obs[:, 2], [50, 95, 99]).tolist(),
                write_median_ms=float(np.median(obs[:, 1])),
            )
            out.with_suffix(".json").write_text(json.dumps(record, indent=2))
            print(engine, name, record["correct"], flush=True)
            b.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("engines", nargs="*", default=["chrome", "firefox", "webkit"])
    a = p.parse_args()
    run(a.model, a.engines)

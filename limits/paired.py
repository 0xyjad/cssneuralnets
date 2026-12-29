"""Sequential Chrome latency control, identical stratified images, forward/reverse order."""

import json
from pathlib import Path
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from playwright.sync_api import sync_playwright
from benchmarks.run import MEASURE
from training.train import dataset

R = Path("limits/results")


def main():
    _, _, _, _, x, y = dataset(196)
    ids = next(StratifiedShuffleSplit(1, test_size=500, random_state=124).split(x, y))[
        1
    ]
    names = [
        "baseline",
        json.loads((R / "selection.json").read_text())["model"],
        json.loads((R / "final.json").read_text())["model"],
    ]
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="chrome")
        for run, order in enumerate([names, list(reversed(names))]):
            for name in order:
                page = b.new_page()
                css = Path(
                    "demo/model.min.css"
                    if name == "baseline"
                    else "limits/models/" + name + ".css"
                ).read_text()
                page.set_content(
                    "<style>" + css + "</style><div class=network id=node></div>"
                )
                page.evaluate(MEASURE, x[ids[:20]].tolist())
                m = np.concatenate(
                    [
                        page.evaluate(MEASURE, x[batch].tolist())
                        for batch in np.array_split(ids, 20)
                    ]
                )
                reference = np.load(R / (name + "-chrome.npz"))["observed"][ids, 0]
                np.testing.assert_array_equal(m[:, 0], reference)
                rows.append(
                    dict(
                        model=name,
                        run=run,
                        n=len(m),
                        p50=float(np.median(m[:, 2])),
                        p95=float(np.percentile(m[:, 2], 95)),
                        p99=float(np.percentile(m[:, 2], 99)),
                        write=float(np.median(m[:, 1])),
                    )
                )
                page.close()
    (R / "paired.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

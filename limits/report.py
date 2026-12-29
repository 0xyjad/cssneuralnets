"""Generate the paper tables and vector plots from measured data."""

import csv, itertools, json
from pathlib import Path
import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from training.train import dataset, layers, forward
from compiler.css import export

R = Path("limits/results")
F = Path("limits/figures")


def read(name):
    return json.loads((R / (name + ".json")).read_text())


def table(name, rows):
    with (R / (name + ".csv")).open("w") as f:
        writer = csv.DictWriter(
            f, lineterminator="\n", fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)


def save(fig, name):
    fig.savefig(F / (name + ".svg"), bbox_inches="tight")
    svg = F / (name + ".svg")
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(F / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def main():
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )
    _, _, xv, yv, _, yt = dataset(196)
    dev, _ = train_test_split(
        np.arange(len(yv)), test_size=0.5, stratify=yv, random_state=124
    )
    base = next(
        r
        for r in json.loads(Path("results/benchmarks.json").read_text())["rows"]
        if r["samples"] == 10000
    )
    rows = (
        read("search")
        + read("augment")
        + read("factors")
        + [
            dict(
                name="baseline",
                bytes=base["minified"],
                br=base["brotli"],
                gzip=base["gzip"],
                dev=(
                    forward(xv[dev], export(layers("196-64-10")))[1].argmax(1)
                    == yv[dev]
                ).mean(),
            )
        ]
    )
    for key in ["bytes", "br", "gzip"]:
        best = -1
        for r in sorted(rows, key=lambda r: (r[key], -r["dev"])):
            r[key + "_frontier"] = r["dev"] > best
            best = max(best, r["dev"])
    table("frontier", rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for ax, key, title in zip(
        axes, ["br", "bytes"], ["Brotli transfer size", "Uncompressed CSS size"]
    ):
        ax.set_title(title, loc="left")
        ax.set_xscale("log")
        for prefix, color, marker in [
            ("w", "#234e68", "o"),
            ("aug", "#bd5527", "D"),
            ("svd", "#8a886c", "^"),
            ("baseline", "#292e2f", "s"),
        ]:
            group = [r for r in rows if r["name"].startswith(prefix)]
            ax.scatter(
                [r[key] / 1000 for r in group],
                [100 * r["dev"] for r in group],
                s=24,
                c=color,
                marker=marker,
                label={
                    "w": "Sparse QAT",
                    "aug": "Augmented",
                    "svd": "SVD",
                    "baseline": "Baseline",
                }[prefix],
            )
        edge = sorted((r for r in rows if r[key + "_frontier"]), key=lambda r: r[key])
        ax.plot(
            [r[key] / 1000 for r in edge],
            [r["dev"] * 100 for r in edge],
            color="#888",
            lw=0.8,
            zorder=0,
        )
        ax.set_xlabel("Stylesheet size (decimal kB)")
        ax.grid(axis="y", alpha=0.18)
    axes[0].set_ylabel("Development accuracy (%)")
    axes[0].legend(frameon=False, fontsize=8)
    save(fig, "frontier")
    chosen = read("final")["model"]
    models = list(dict.fromkeys(["baseline", read("selection")["model"], chosen]))
    cross = []
    deltas = []
    errors = []
    fig, axs = plt.subplots(
        1, len(models), figsize=(9, 3.5), layout="constrained", sharey=True
    )
    for ax, model in zip(axs, models):
        observed = {}
        for engine, color in [
            ("chrome", "#234e68"),
            ("firefox", "#bd5527"),
            ("webkit", "#738463"),
        ]:
            r = read(model + "-" + engine)
            m = np.load(R / (model + "-" + engine + ".npz"))["observed"]
            observed[engine] = m
            for i in np.where(m[:, 0] != yt)[0]:
                errors.append(
                    dict(
                        model=model,
                        engine=engine,
                        index=i,
                        label=yt[i],
                        winner=int(m[i, 0]),
                    )
                )
            p50, p95, p99 = r["p50_p95_p99_ms"]
            cross.append(
                dict(
                    model=model,
                    engine=engine,
                    version=r["version"],
                    n=len(m),
                    correct=r["correct"],
                    p50=p50,
                    p95=p95,
                    p99=p99,
                    write=r["write_median_ms"],
                    max_logit_error=r["max_logit_error"],
                    winner_differences=len(r["winner_disagreements"]),
                    logits_outside_tolerance=len(r["outside_tolerance"]),
                )
            )
            t = np.sort(m[:, 2])
            ax.step(
                t,
                np.arange(1, len(t) + 1) / len(t),
                where="post",
                color=color,
                lw=1.5,
                label=engine,
            )
        for a, b in itertools.combinations(observed, 2):
            u, v = observed[a], observed[b]
            err = abs(u[:, 3:] - v[:, 3:])
            deltas.append(
                dict(
                    model=model,
                    engines=a + "/" + b,
                    winner_differences=int((u[:, 0] != v[:, 0]).sum()),
                    unequal_serialized_logits=int(np.count_nonzero(err)),
                    max_absolute_difference=float(err.max()),
                )
            )
        ax.set_title(model, loc="left")
        ax.set_xlabel("Style read (ms)")
        ax.set_xlim(0, 25)
        ax.set_ylim(0, 1.025)
        ax.grid(alpha=0.18)
    axs[0].set_ylabel("Cumulative fraction of images")
    axs[0].legend(frameon=False)
    save(fig, "latency")
    table("engines", cross)
    table("pairwise", deltas)
    table("misclassifications", errors)


if __name__ == "__main__":
    main()

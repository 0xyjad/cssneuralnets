import html, json
from pathlib import Path
from compiler.css import compile_css, compact, export
from training.train import dataset, layers

D = Path("demo")
rows = json.loads(Path("results/training.json").read_text())


def select(strict):
    return max(
        (r for r in rows if (r["n"] == 64) == strict), key=lambda r: r["validation"]
    )


def build(strict):
    r = select(strict)
    n, h = r["n"], r["h"]
    side = int(n**0.5)
    base = "strict-model" if strict else "model"
    css = compile_css(export(layers(r["name"])))
    for suffix, content in [(".css", css), (".min.css", compact(css))]:
        (D / (base + suffix)).write_text(content)
    head = f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Cascading Neural Sheets</title><link rel="stylesheet" href="{base}.min.css"><link rel="stylesheet" href="interface.css">'''
    header = (
        '<header><b><i></i> COMPUTING INSTRUMENTS</b><a href="'
        + (
            'index.html">Drawing instrument'
            if strict
            else 'strict.html">Zero-JS instrument'
        )
        + ' ↗</a></header><h1>Cascading Neural Sheets</h1><p class="subtitle">A neural network running entirely in CSS.</p>'
    )
    bars = "".join(
        f'<div class="bar" style="--score:var(--s{i});--active:calc(1 - min(1,abs(var(--winner) - {i})))"><b>{i}</b><span><em></em></span></div>'
        for i in range(10)
    )
    output = (
        '<section><h2>Classification</h2><output class="prediction" aria-label="Predicted digit"></output><h3>Class logits · clipped ±20</h3>'
        + bars
        + "</section>"
    )
    if strict:
        rules = "".join(f".network:has(#p{i}:checked){{--x{i}:1}}" for i in range(n))
        pixels = "".join(
            f'<label><input type="checkbox" id="p{i}" aria-label="Row {i // 8 + 1}, column {i % 8 + 1}"></label>'
            for i in range(n)
        )
        body = (
            "<style>"
            + rules
            + "</style>"
            + header
            + '<form class="network strict"><section><h2>Binary input <small>8 × 8</small></h2><div class="pixels">'
            + pixels
            + '</div><button type="reset">Clear grid</button></section>'
            + output
            + "</form><footer>SCIKIT-LEARN DIGITS　 /　 BINARY THRESHOLD 8 OF 16　 /　 NATIVE HTML CONTROLS</footer>"
        )
    else:
        _, _, x, y, _, _ = dataset(n)
        examples = "".join(
            f'<button class="example" data-pixels="{bytes((x[list(y).index(k)] * 255).round().astype("uint8")).hex()}">{k}</button>'
            for k in [2, 5, 8]
        )
        cells = "".join(
            f'<i style="--a:var(--h0_{i})" title="Hidden unit {i}"></i>'
            for i in range(h)
        )
        accuracy_label, accuracy = "Test · Python", f"{r['test']:.2%}"
        benchmark = Path("results/benchmarks.json")
        if benchmark.exists():
            for record in json.loads(benchmark.read_text())["rows"]:
                if (
                    record["name"] == r["name"]
                    and record["variant"] == "default"
                    and record["samples"] == 10000
                    and record["test"] == r["test"]
                ):
                    accuracy_label, accuracy = (
                        "Test · Chrome",
                        f"{record['css_accuracy']:.2%}",
                    )
        stats = [
            ("Architecture", f"{n} → {h} → 10"),
            ("Parameters", f"{r['params']:,}"),
            ("Stylesheet", f"{len(compact(css)) / 1024:.1f} KiB"),
            ("Dataset", "MNIST"),
            (accuracy_label, accuracy),
            ("Style read", '<strong id="lat">—</strong>'),
            ("CSS engine", '<strong class="status"></strong>'),
        ]
        dashboard = "".join(f"<div><h3>{k}</h3><b>{v}</b></div>" for k, v in stats)
        excerpt = css.split(".network {")[1].splitlines()[1].strip()
        body = (
            header
            + f"""<main class="network"><section><h2>Input field <small>{side} × {side}</small></h2><div class="surface"><canvas id="pad" width="280" height="280" aria-label="Draw a digit"></canvas></div><nav><button id="clear">Clear ↺</button><span>Samples</span>{examples}</nav></section><section><h2>Hidden layer <small>ReLU</small></h2><div class="matrix">{cells}</div><p class="legend">Activation intensity <span>0 ─── 6+</span></p></section>{output}</main><footer>{dashboard}</footer><details><summary>View compiled source</summary><pre>{html.escape(excerpt)}</pre><a href="model.css">Complete stylesheet ↗</a></details><script defer src="input.js"></script>"""
        )
    (D / ("strict.html" if strict else "index.html")).write_text(
        head + "<body>" + body + "</body></html>"
    )


build(True)
build(False)

# CSS inference limits

Start with the [technical report](REPORT.md), [measured Pareto frontier](results/frontier.csv), or [standalone MNIST worksheet](strict.html). The experiment branch adds new files. The original training, demos, compiler, model weights and results remain available at f752a86.

## Reproduction on the M4 Mac

Run from the repository root, with the baseline MNIST archive in data/ or the original training script's download enabled. Use the installed Google Chrome and the Firefox and WebKit builds matching the pinned Playwright package. The package itself requires only NumPy and PyTorch. The following order rebuilds the experimental artifacts.

```sh
uv venv --allow-existing --python 3.12
uv pip install -r limits/requirements.txt
uv pip install -e .
.venv/bin/playwright install firefox webkit
source .venv/bin/activate
python -m limits.test_package
python -m limits.strict
python -m limits.search
python -m limits.factors
python -m limits.augment
python -m limits.browser baseline
python -m limits.browser "$(python -c 'import json;print(json.load(open("limits/results/selection.json"))["model"])')"
python -m limits.browser "$(python -c 'import json;print(json.load(open("limits/results/final.json"))["model"])')"
python -m limits.topology
python -m limits.report
python -m limits.paired
```

## Python API

```python
from torch import nn
from cascading import compile_css

model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 3)).eval()
css = compile_css(model, output="model.css")
```

Link the resulting CSS, set input properties on an element with class network, and put an output with class prediction inside it. The stylesheet generates the displayed integer. With no output path the function only returns the CSS string. For a trained example run `python -m limits.example /tmp/mnist.css`.

```html
<link rel="stylesheet" href="model.css">
<div class="network" style="--x0:.5; --x1:.25; --x2:0; --x3:1">
  <output class="prediction"></output>
</div>
```

Supported modules are real-valued Linear layers (with or without bias), ReLU and nested Sequential containers. Adjacent linear layers permit explicit low-rank factors. Input and output dimensions must be positive and consecutive widths must agree. The compiler checks for unsupported modules, instance forward hooks and nonfinite coefficients. It targets the declared module semantics. Custom Python control flow, global hooks, convolutions, dynamic shapes and autograd fall outside the format. Use one model per document because registered property names are document-wide. Exporting an ordinary PyTorch model preserves its weights to 12 significant digits in CSS literals; tiny margins can be affected by browser arithmetic. The research quantizer is a separate offline training step.

## Data files

Each browser NPZ contains one row per official test image in canonical order. Columns hold CSS winner, property-writing milliseconds, forced-read milliseconds, then all ten computed logits. JSON companions list every out-of-tolerance logit by image and class and every winner discrepancy against the numerical export. The pairwise table compares the three browsers directly. The misclassification table records every incorrect CSS prediction. The frontier CSV includes dominated candidates and separate Pareto flags for raw, gzip and Brotli size.

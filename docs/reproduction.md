# Reproduce the experiments

Run these commands from the repository root. For the static demos, only a browser and the checked-in files are needed. The research scripts were run on a consumer Apple M4 with single-threaded CPU training. Some benchmark inventory code uses macOS sysctl. Local Chrome and the Playwright-managed Firefox and WebKit builds are required for the three-engine checks.

## Environment and data

```sh
uv venv --allow-existing --python 3.12
uv pip install -r limits/requirements.txt
uv pip install -e .
.venv/bin/playwright install firefox webkit
source .venv/bin/activate
python -c 'from training.train import dataset; dataset(196)'
```

The last command obtains the original MNIST archive, checks its SHA-256 and prepares the pooled split. scikit-learn supplies the 8×8 data. Python package versions are pinned in limits/requirements.txt. The installed Chrome version can differ from the recorded run.

## Baseline

```sh
make train        # trains all six candidates and writes weight archives
make compile      # exports the validation winners and rebuilds the HTML demos
make test         # neuron, tie and three-browser demo checks
make bench        # full selected MNIST model, plus comparison configurations
make experiments  # layout and structured-pruning ablations
```

Training and benchmarking write new artifacts into the checkout. Use a separate clone to compare a new run with the published results. The checked-in weights can be compiled and tested directly.

## Compressed students and browser verification

```sh
python -m limits.test_package
python -m limits.strict
python -m limits.browser baseline
python -m limits.browser w64-k35-q7
python -m limits.browser aug-w64-k35-q7
```

Each browser command measures one frozen stylesheet on all 10,000 test images in three engines. The full training and analysis sequence, including the SVD experiments, selection, paired timing control and plots, is in the [experimental reproduction guide](../limits/README.md). The original and optimized methods are documented in the [baseline study](../RESULTS.md) and [technical report](../limits/REPORT.md).

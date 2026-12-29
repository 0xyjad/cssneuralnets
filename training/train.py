"""Seeded CPU training. Select width/resolution by validation accuracy."""

import hashlib, json, urllib.request, warnings
from pathlib import Path
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.exceptions import ConvergenceWarning
from threadpoolctl import threadpool_limits

SEED = 417


def split(x, y, size):
    return train_test_split(x, y, test_size=size, stratify=y, random_state=SEED)


def dataset(n):
    if n == 64:
        x, y = load_digits(return_X_y=True)
        x, xt, y, yt = split((x >= 8).astype("float32"), y, 0.2)
    else:
        path = Path("data/mnist.npz")
        path.parent.mkdir(exist_ok=True)
        if not path.exists():
            urllib.request.urlretrieve(
                "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz",
                path,
            )
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == "731c5ac602752760c8e48fbffcf8c3b850d9dc2a2aedcf2cc48468fc17b673d1"
        )
        with np.load(path) as d:
            x, xt, y, yt = [d[k] for k in ("x_train", "x_test", "y_train", "y_test")]

        def prepare(a):
            a = a.astype("float32") / 255
            if n == 196:
                a = a.reshape(-1, 14, 2, 14, 2).mean(axis=(2, 4))
            return a.reshape(-1, n)

        x, xt = map(prepare, (x, xt))
    x, xv, y, yv = split(x, y, 0.1)
    return x, y, xv, yv, xt, yt


def layers(name):
    with np.load(f"models/{name}.npz") as d:
        return [(d[f"w{i}"], d[f"b{i}"]) for i in range(len(d.files) // 2)]


def forward(x, ls):
    hidden = []
    for i, (w, b) in enumerate(ls):
        x = x @ w + b
        if i < len(ls) - 1:
            x = np.maximum(x, 0)
            hidden.append(x)
    return hidden, x


def train():
    rows = []
    for n, widths in [(64, [0, 16, 32]), (196, [32, 64]), (784, [32])]:
        x, y, xv, yv, xt, yt = dataset(n)
        for h in widths:
            model = MLPClassifier(
                hidden_layer_sizes=(h,) if h else (),
                random_state=SEED,
                max_iter=150 if n == 64 else 35,
                batch_size=128,
                learning_rate_init=0.002,
                tol=0,
            )
            model.fit(x, y)
            name = f"{n}-{h}-10"
            weights = {
                f"{key}{i}": a
                for key, arrays in [("w", model.coefs_), ("b", model.intercepts_)]
                for i, a in enumerate(arrays)
            }
            np.savez(f"models/{name}.npz", **weights)
            row = dict(
                name=name,
                n=n,
                h=h,
                params=sum(a.size for a in weights.values()),
                weight_bytes=sum(a.nbytes for a in weights.values()),
                train=model.score(x, y),
                validation=model.score(xv, yv),
                test=model.score(xt, yt),
            )
            rows.append(row)
            Path("results/training.json").write_text(json.dumps(rows, indent=2))
            print(row, flush=True)


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    with threadpool_limits(1):
        train()

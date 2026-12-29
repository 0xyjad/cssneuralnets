"""Validation-only truncated SVD: factor first affine layer through a linear bottleneck."""

import gzip, json
from pathlib import Path
import brotli, numpy as np
from sklearn.model_selection import train_test_split
from training.train import dataset, layers
from cascading import render
from compiler.css import export


def main():
    _, _, x, y, _, _ = dataset(196)
    dev, _ = train_test_split(
        np.arange(len(y)), test_size=0.5, stratify=y, random_state=124
    )
    (w, b), (v, c) = export(layers("196-64-10"))
    u, s, vt = np.linalg.svd(w, full_matrices=False)
    rows = []
    for rank in (4, 8, 16, 32, 48):
        arrays = []
        for mat, bias, relu in [
            (u[:, :rank] * s[:rank], np.zeros(rank), False),
            (vt[:rank], b, True),
            (v, c, False),
        ]:
            scale = float(abs(mat).max() / 31)
            arrays.append((np.rint(mat / scale), bias, scale, relu))
        z = x[dev].astype(float)
        for mat, bias, scale, relu in arrays:
            z = z @ (mat * scale) + bias
            if relu:
                z = np.maximum(z, 0)
        css = render(arrays).encode()
        rows.append(
            dict(
                name=f"svd{rank}",
                bytes=len(css),
                br=len(brotli.compress(css)),
                gzip=len(gzip.compress(css)),
                dev=float((z.argmax(1) == y[dev]).mean()),
            )
        )
    Path("limits/results/factors.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()

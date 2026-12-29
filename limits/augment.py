"""Second development pass: optimize sparse student robustness to mild affine transforms."""

import json, gzip
from pathlib import Path
import numpy as np, torch, brotli
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from training.train import dataset, layers, forward
from cascading import render

R = Path("limits")


def main():
    torch.set_num_threads(1)
    x, y, xv, yv, _, _ = dataset(196)
    dev, audit = train_test_split(
        np.arange(len(yv)), test_size=0.5, stratify=yv, random_state=124
    )
    x = torch.tensor(x)
    y = torch.tensor(y.astype("int64"))
    teacher = layers("196-64-10")
    w, b = teacher[0]
    v, c = teacher[1]
    target = (x @ torch.tensor(w) + torch.tensor(b)).relu() @ torch.tensor(
        v
    ) + torch.tensor(c)
    rows = []
    for initial in ["w64-k35-q7", "w64-k22-q7", "w48-k25-q7"]:
        torch.manual_seed(831)
        file = np.load(R / "models" / (initial + ".npz"))
        W = []
        B = []
        M = []
        S = []
        for i in range(2):
            weights = torch.tensor(file[f"w{i}"], dtype=torch.float32)
            W.append(torch.nn.Parameter(weights))
            B.append(torch.nn.Parameter(torch.tensor(file[f"b{i}"])))
            M.append(weights != 0)
            S.append(float(weights.abs().max()) / 7)
        opt = torch.optim.Adam(W + B, lr=0.002)

        def quant(i):
            raw = W[i] / S[i]
            return (raw + (raw.round().clamp(-7, 7) - raw).detach()) * M[i]

        def net(inputs):
            return (inputs @ (quant(0) * S[0]) + B[0]).relu() @ (quant(1) * S[1]) + B[1]

        for epoch in range(45):
            if epoch == 30:
                opt.param_groups[0]["lr"] = 0.0007
            for ids in torch.randperm(len(x)).split(512):
                a = torch.rand(len(ids), 2, 3) * 0.30 - 0.15
                a[:, 0, 0] += 1
                a[:, 1, 1] += 1
                batch = x[ids].reshape(-1, 1, 14, 14)
                aug = F.grid_sample(
                    batch,
                    F.affine_grid(a, batch.size(), align_corners=False),
                    align_corners=False,
                ).flatten(1)
                loss = (
                    F.cross_entropy(net(aug), y[ids])
                    + 0.2 * F.cross_entropy(net(x[ids]), y[ids])
                    + 0.8
                    * F.kl_div(
                        F.log_softmax(net(x[ids]) / 2, 1),
                        F.softmax(target[ids] / 2, 1),
                        reduction="batchmean",
                    )
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        name = "aug-" + initial
        arrays = [
            (quant(i).detach().round().numpy(), B[i].detach().numpy(), S[i], i == 0)
            for i in range(2)
        ]
        css = render(arrays)
        params = {}
        for i, (q, b, s, relu) in enumerate(arrays):
            params[f"w{i}"] = q.astype(float) * s
            params[f"b{i}"] = b
        (R / "models" / (name + ".css")).write_text(css)
        np.savez_compressed(R / "models" / (name + ".npz"), **params)
        scores = forward(
            xv[dev], [(params[f"w{i}"], params[f"b{i}"]) for i in range(2)]
        )[1]
        row = dict(
            name=name,
            dev=float((scores.argmax(1) == yv[dev]).mean()),
            bytes=len(css),
            br=len(brotli.compress(css.encode())),
            gzip=len(gzip.compress(css.encode())),
        )
        rows.append(row)
        (R / "results/augment.json").write_text(json.dumps(rows, indent=2))
        print(row, flush=True)
    all_rows = (
        rows
        + json.loads((R / "results/search.json").read_text())
        + json.loads((R / "results/factors.json").read_text())
    )
    chosen = max(
        (r for r in all_rows if r["br"] < 10000), key=lambda r: (r["dev"], -r["br"])
    )["name"]
    d = np.load(R / "models" / (chosen + ".npz"))
    scores = forward(xv[audit], [(d[f"w{i}"], d[f"b{i}"]) for i in range(2)])[1]
    (R / "results/final.json").write_text(
        json.dumps(
            dict(
                model=chosen,
                audit=float((scores.argmax(1) == yv[audit]).mean()),
                audit_n=len(audit),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

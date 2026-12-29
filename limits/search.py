"""Train quantized sparse students. Select solely on development accuracy and actual bytes."""

import json, gzip
from pathlib import Path
import brotli, numpy as np, torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from training.train import dataset, layers
from cascading import render

ROOT = Path("limits")
CONFIGS = [
    (64, 0.35, 7),
    (64, 0.22, 7),
    (64, 0.15, 7),
    (48, 0.25, 7),
    (32, 0.28, 7),
    (24, 0.20, 3),
    (16, 0.16, 3),
    (8, 0.14, 1),
    (64, 0.28, 1),
    (48, 0.3, -1),
    (64, 0.22, 3),
    (48, 0.18, 3),
]


def main():
    torch.set_num_threads(1)
    x, y, xv, yv, _, _ = dataset(196)
    dev, audit = train_test_split(
        np.arange(len(yv)), test_size=0.5, stratify=yv, random_state=124
    )
    w, b = layers("196-64-10")[0]
    v, c = layers("196-64-10")[1]
    x, y = torch.from_numpy(x), torch.from_numpy(y.astype("int64"))
    logits = (x @ torch.tensor(w) + torch.tensor(b)).relu() @ torch.tensor(
        v
    ) + torch.tensor(c)
    rows = []
    for width, keep, level in CONFIGS:
        torch.manual_seed(831)
        name = f"w{width}-k{int(round(keep * 100))}-q{level}"
        order = np.sort(
            np.argsort(np.linalg.norm(w, axis=0) * np.linalg.norm(v, axis=1))[-width:]
        )
        ws = [
            torch.nn.Parameter(torch.tensor(t.copy())) for t in [w[:, order], v[order]]
        ]
        bs = [torch.nn.Parameter(torch.tensor(t.copy())) for t in [b[order], c]]
        masks = [
            a.detach().abs() >= torch.quantile(a.detach().abs(), 1 - density)
            for a, density in zip(ws, [keep, 0.85])
        ]
        scales = [
            float(
                torch.quantile(
                    a.detach()[mask].abs(), 0.60 if abs(level) == 1 else 0.97
                )
            )
            / abs(level)
            for a, mask in zip(ws, masks)
        ]

        def quant(i):
            raw = ws[i] / scales[i]
            code = (
                torch.where(raw >= 0, 1, -1)
                if level < 0
                else raw.round().clamp(-level, level)
            )
            return (raw + (code - raw).detach()) * masks[i]

        opt = torch.optim.Adam([*ws, *bs], lr=0.002)
        for epoch in range(18):
            for ids in torch.randperm(len(y)).split(512):
                pred = (x[ids] @ (quant(0) * scales[0]) + bs[0]).relu() @ (
                    quant(1) * scales[1]
                ) + bs[1]
                loss = 0.5 * F.cross_entropy(pred, y[ids]) + 2 * F.kl_div(
                    F.log_softmax(pred / 2, 1),
                    F.softmax(logits[ids] / 2, 1),
                    reduction="batchmean",
                )
                opt.zero_grad()
                loss.backward()
                opt.step()
        arrays = [
            (
                quant(i).detach().round().numpy(),
                bs[i].detach().numpy(),
                scales[i],
                i == 0,
            )
            for i in range(2)
        ]
        css = render(arrays)
        path = ROOT / "models" / name
        path.with_suffix(".css").write_text(css)
        params = {}
        a = xv.astype(float)
        for i, (q, bias, s, relu) in enumerate(arrays):
            params[f"w{i}"] = q.astype(float) * s
            params[f"b{i}"] = bias
            a = a @ params[f"w{i}"] + bias
            if relu:
                a = np.maximum(a, 0)
        np.savez_compressed(path.with_suffix(".npz"), **params)
        correct = a.argmax(1) == yv
        row = dict(
            name=name,
            bytes=len(css),
            gzip=len(gzip.compress(css.encode())),
            br=len(brotli.compress(css.encode())),
            dev=float(correct[dev].mean()),
            nonzero=int(sum(np.count_nonzero(q) for q, _, _, _ in arrays)),
        )
        rows.append(row)
        (ROOT / "results/search.json").write_text(json.dumps(rows, indent=2))
        print(row, flush=True)
    candidates = [r for r in rows if r["br"] < 10000]
    pick = max(candidates, key=lambda r: (r["dev"], -r["br"]))
    from training.train import forward

    data = np.load(ROOT / "models" / (pick["name"] + ".npz"))
    ls = [(data[f"w{i}"], data[f"b{i}"]) for i in range(2)]
    scores = forward(xv[audit], ls)[1]
    (ROOT / "results/selection.json").write_text(
        json.dumps(
            dict(
                model=pick["name"],
                audit=float((scores.argmax(1) == yv[audit]).mean()),
                audit_n=len(audit),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

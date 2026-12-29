"""Compile a sequence of dense layers; all internal layers have ReLU."""

import argparse, re
from pathlib import Path
import numpy as np
from training.train import layers


def export(ls, digits=4, prune=0, quant=False):
    out = []
    for w, b in ls:
        w = np.where(abs(w) < prune, 0, w).astype(float)
        if quant and w.any():
            scale = abs(w).max() / 127
            w = np.rint(w / scale) * scale
        out.append((w.round(digits), b.astype(float).round(digits)))
    return out


def compile_css(ls, chunk=32):
    regs = []
    decl = []

    def emit(key, value):
        regs.append(
            f'@property --{key} {{ syntax: "<number>"; inherits: true; initial-value: 0; }}'
        )
        decl.append(f"  --{key}: {value};")
        return f"var(--{key})"

    inputs = [f"var(--x{i},0)" for i in range(ls[0][0].shape[0])]
    for layer, (w, b) in enumerate(ls):
        assert len(inputs) == len(w) and len(b) == w.shape[1]
        outputs = []
        for j, bias in enumerate(b):
            terms = [f"{v} * {a:g}" for v, a in zip(inputs, w[:, j]) if a]
            if len(terms) > chunk:
                terms = [
                    emit(
                        f"t{layer}_{j}_{k}",
                        "calc(" + " + ".join(terms[k : k + chunk]) + ")",
                    )
                    for k in range(0, len(terms), chunk)
                ]
            expr = " + ".join([f"{bias:g}", *terms])
            last = layer == len(ls) - 1
            outputs.append(
                emit(
                    f"s{j}" if last else f"h{layer}_{j}",
                    f"calc({expr})" if last else f"max(0, {expr})",
                )
            )
        inputs = outputs
    peak = emit("peak", "max(" + ", ".join(outputs) + ")")
    candidates = [
        f"{i} + {len(outputs)} * sign({peak} - {v})" for i, v in enumerate(outputs)
    ]
    emit("winner", "min(" + ", ".join(candidates) + ")")
    return "\n".join(
        regs
        + [
            ".network {",
            *decl,
            "}",
            ".prediction { counter-reset: digit var(--winner); }",
            ".prediction::after { content: counter(digit); }",
            "",
        ]
    )


def compact(css):
    return re.sub(r"\s*([{}:;,*/])\s*", r"\1", css).strip()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("output", type=Path)
    p.add_argument("--digits", type=int, default=4)
    p.add_argument("--prune", type=float, default=0)
    p.add_argument("--quant", action="store_true")
    a = p.parse_args()
    css = compile_css(export(layers(a.name), a.digits, a.prune, a.quant))
    a.output.write_text(css)
    a.output.with_suffix(".min.css").write_text(compact(css))

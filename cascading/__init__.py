"""Static CPU export of sequential PyTorch dense classifiers into CSS."""

from pathlib import Path
import numpy as np


def render(layers, *, grouped=True, inherited=True):
    """Each layer contains (in×out matrix, bias vector, scalar weight scale, relu)."""
    rules = []
    declarations = []
    expressions = {}

    def emit(key, expr, inherit=True):
        rules.append(
            f'@property --{key}{{syntax:"<number>";inherits:{str(inherit).lower()};initial-value:0}}'
        )
        declarations.append(f"--{key}:{expr};")
        return f"var(--{key})"

    for i, (weights, bias, scale, relu) in enumerate(layers):
        if i == 0:
            inputs = [f"var(--x{j},0)" for j in range(len(weights))]
        if len(inputs) != len(weights) or len(bias) != weights.shape[1]:
            raise ValueError("Inconsistent dense layer shapes")
        outputs = []
        for j, column in enumerate(weights.T):
            groups = {}
            for x, w in zip(inputs, column):
                if w:
                    groups.setdefault(float(w), []).append(x)
            terms = []
            for w, items in groups.items():
                for group in [items] if grouped else [[item] for item in items]:
                    key = tuple(group)
                    # Reuse exactly repeated variable sums across different outputs.
                    s = " + ".join(group)
                    if len(group) > 1:
                        if key in expressions:
                            if expressions[key] is None:
                                expressions[key] = emit(
                                    f"c{len(declarations)}", f"calc({s})", inherited
                                )
                            s = expressions[key]
                        else:
                            expressions[key] = None
                            s = f"({s})"
                    terms.append(s if w == 1 else f"{s}*{w:.12g}")
            dot = " + ".join(terms) or "0"
            expr = (
                f"{bias[j]:.12g} + ({dot})*{scale:.12g}"
                if scale != 1
                else f"{bias[j]:.12g} + {dot}"
            )
            outputs.append(
                emit(
                    f"s{j}" if i == len(layers) - 1 else f"h{i}_{j}",
                    f"max(0,{expr})" if relu else f"calc({expr})",
                    inherited,
                )
            )
        inputs = outputs
    peak = emit("peak", "max(" + ",".join(inputs) + ")", inherited)
    emit(
        "winner",
        "min("
        + ",".join(
            f"{i} + {len(inputs)}*sign({peak} - {s})" for i, s in enumerate(inputs)
        )
        + ")",
    )
    return (
        "".join(rules)
        + ".network{"
        + "".join(declarations)
        + "}.prediction{counter-reset:digit var(--winner)}.prediction::after{content:counter(digit)}"
    )


def compile_css(model, output=None):
    """Compile nn.Sequential of Linear and ReLU modules. Return the standalone stylesheet."""
    import torch.nn as nn

    def flatten(module):
        if module._forward_hooks or module._forward_pre_hooks:
            raise ValueError("Forward hooks are unsupported")
        if type(module) is nn.Sequential:
            for child in module:
                yield from flatten(child)
        else:
            yield module

    layers = []
    for module in flatten(model):
        if type(module) is nn.Linear:
            if (
                not module.weight.is_floating_point()
                or module.in_features < 1
                or module.out_features < 1
            ):
                raise ValueError("Expected a nonempty real-valued Linear layer")
            w = module.weight.detach().cpu().double().numpy().T
            b = (
                module.bias.detach().cpu().double().numpy()
                if module.bias is not None
                else np.zeros(w.shape[1])
            )
            if not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError("Weights must be finite")
            layers.append([w, b, 1, False])
        elif type(module) is nn.ReLU and layers:
            layers[-1][-1] = True
        else:
            raise TypeError(f"Unsupported module: {type(module).__name__}")

    if not layers:
        raise ValueError("Expected a dense classifier")
    css = render(layers)
    if output is not None:
        Path(output).write_text(css)
    return css

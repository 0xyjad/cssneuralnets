# Cascading Neural Sheets

A trained handwritten-digit classifier evaluated by the browser's CSS engine. Open **demo/index.html** directly for the drawing instrument or **demo/strict.html** for the checkbox instrument. Both work from local files. The strict file works with page JavaScript disabled.

![Drawing instrument](results/screenshots/showcase-chrome.png)

## Reproduce

The checked-in models and demos are ready to use. For experiments, install uv and Google Chrome. From this directory run:

```sh
make install       # Python 3.12 environment and Playwright Firefox / WebKit
make train         # download checksum-verified MNIST if absent
make compile       # rebuild both demos from validation-selected weights
make serve         # http://127.0.0.1:8000
make test          # offline file URLs, three browser engines
make bench         # classifier-only Chromium benchmarks
make experiments   # chunking and structured pruning
```

The benchmark hardware inventory uses macOS sysctl. Browser revisions come from the pinned Playwright package except for installed Chrome. All training is single-threaded CPU. Seed 417 controls stratified splits, initialization and minibatch ordering. Numerical libraries, processor and browser revisions can affect timings and rounding.

## From weights to pixels on screen

For each output column of a weight matrix, the compiler emits a bias plus the sum of input properties multiplied by literal weights. Internal layers apply max(0, sum). The final layer emits signed logits. If M is the largest logit and K is the class count, the winner is the minimum over all i of **i + K × sign(M − logitᵢ)**. Every maximizing class retains its index and all other classes receive a penalty K. Thus the lowest tied index wins. A single generated counter displays that index. A blank input also has a prediction, determined by learned biases.

Each intermediate, partial sum, logit and winner is a registered numeric property. Inputs default to zero at the point of use. The standalone stylesheet needs one element of class network with normalized row-major inputs named --x0, --x1, etc. A descendant with class prediction renders its counter. Registering and inheriting scalar intermediate values allows the instrument's descendants to reference computed numbers. Browser work scales with coefficients, style invalidation and the number of descendants inheriting state. Timing the instrument can cost more than timing one classifier element.

```sh
.venv/bin/python -m compiler.css 196-64-10 /tmp/model.css --digits 4
```

The Python API accepts a list of (weight matrix, bias vector) pairs. Every internal layer uses ReLU. The CLI reads the numbered NumPy arrays under models/. The default export rounds to four decimal places and omits exact zeros. Minification retains whitespace surrounding CSS addition and subtraction.

## Training and inputs

* **Digits** uses scikit-learn's 1,797 samples. A pixel is on at intensity ≥8 of 16. A stratified 20% test split leaves 360 test images. A further 10% validation split leaves 1,293 training and 144 validation images. Training uses Adam with up to 150 epochs. The zero-hidden-width configuration is multinomial linear classification. Clicking a strict grid checkbox changes one CSS input on the form through :has(:checked). Native form reset clears all pixels.
* **MNIST** retains the official 10,000 test images. The original 60,000 training images supply 54,000 training and 6,000 validation images. Divide intensities by 255 and, for 196-input models, average each disjoint 2×2 block. Train with Adam for up to 35 epochs, batch size 128, learning rate 0.002. Select the highest validation accuracy separately for each instrument. All model comparisons and tests are recorded by architecture.
* **Freehand** strokes are rasterized into an alpha mask, scaled to fit a 20-pixel box and centered by alpha-weighted centroid on a 28×28 field before pooling. This approximates the alignment of MNIST images. Freehand performance is unmeasured. Sample buttons contain validation-image intensities rounded to bytes and feed the same CSS input properties. JavaScript supplies pixels and times a computed-style read. The matrix uses actual hidden activations clipped to [0,6]. Bars show signed logits mapped to a clipped [−20,20] range with a zero marker.

## Evidence

[Measured results](RESULTS.md) · [Prior art and feasibility](RESEARCH.md) · [Run log](PROGRESS.md) · [Machine-readable benchmarks](results/benchmarks.json) · [Full comparison](results/comparison.csv)

This is a small, inspectable compiler target for experimenting with declarative numerical computation and for teaching how a forward pass works. Fixed tensor dimensions, verbose unrolled coefficient expressions and browser-dependent numerical precision limit scaling. There is no softmax or calibrated confidence estimate.

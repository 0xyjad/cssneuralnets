# Experimental results

**The selected 196 → 64 → 10 stylesheet classified 9,752 of 10,000 official MNIST test images correctly in Chrome. Every CSS winner agreed with the exported numerical reference.** The strict binary Digits instrument scored 327/360 on its separate test split.

## Classifier comparison

Python original and exported accuracy use the full corresponding test set. The CSS column uses the indicated number of held-out samples. The 500-image MNIST splits use identical stratified indices. Full-set and subset percentages have different denominators.

| Inputs / hidden | Export | Original | Exported | Browser | Count | Minified bytes | Style read p50 |
|---|---|---:|---:|---:|---:|---:|---:|
| 64 / 0 | default | 90.83% | 90.83% | 90.83% | 360 | 15,569 | 0.5 ms |
| 64 / 16 | default | 90.28% | 90.28% | 90.28% | 360 | 28,684 | 0.9 ms |
| 64 / 32 | default | 89.72% | 89.72% | 89.72% | 360 | 55,893 | 1.8 ms |
| 196 / 32 | default | 96.68% | 96.68% | 96.80% | 500 | 159,666 | 6.4 ms |
| 196 / 64 | default | 97.52% | 97.52% | 97.52% | 10,000 | 322,587 | 7.9 ms |
| 196 / 64 | rounded | 97.52% | 97.50% | 97.80% | 500 | 289,988 | 7.7 ms |
| 196 / 64 | sparse-int8 | 97.52% | 97.48% | 97.40% | 500 | 273,499 | 6.8 ms |
| 784 / 32 | default | 96.69% | 96.69% | 97.00% | 500 | 579,675 | 19.8 ms |

The best full-test MNIST accuracy came from the default 64-unit pooled model. Within MNIST, the 32-unit pooled model was the smallest and had the lowest median read latency among the benchmarked architectures. Two-decimal rounding reduced source size at a full-set exported accuracy cost of 0.02 percentage points. The binary linear model was smallest overall and serves a different input distribution.

## Measurement conditions

Apple M4, macOS 27.2.1 arm64, headless Google Chrome 159.0.8154.113. The harness parses minified CSS synchronously with CSSStyleSheet.replaceSync, adopts it onto a document with one classifier element, and forces a read of its zero-input winner. Parse and first-read times are single observations. The selected stylesheet took 3.9 ms to parse and 12.9 ms for adoption plus first read.

After 20 warmups, each observation writes every pixel property then reads the computed winner. The timer around the read includes browser style resolution, serialization and measurement overhead. Median write time was 0.1 ms. Median, p95 and p99 forced-read times were 7.9, 11.0 and 15.5 ms. These measurements exclude drawing preprocessing, frame scheduling and paint. The demo measures its own forced read with the visualization attached. System load, timer resolution, DOM size and browser version affect timings.

The selected model has 13,258 float32 parameters (53,032 bytes before compilation). The readable sheet occupies 352,924 bytes, minified 322,587 bytes, gzip 61,246 bytes and Brotli 39,938 bytes. The operation estimate of 24,124 counts two operations per emitted nonzero weight and one comparison per hidden unit. It excludes argmax and rendering. Declaration counts include registration descriptors.

In addition to comparing every measured winner, the harness compares hidden units and logits on 12 inputs per configuration. Absolute tolerance is 0.00025 plus relative tolerance 0.00002 to account for numerical evaluation and CSSOM serialization. The largest observed absolute discrepancy in those probes for the selected model was 0.000094 (rounded up). Separate demo tests check native input, resets, repeated changes, local requests, counter rendering and browser-engine compatibility.

The unchunked model also passed the 100-image validation latency probe. It reduced size to 281,674 bytes, with a median read of 11.1 ms versus 11.0 ms chunked in that separate run. The structured-pruned model used 245,539 bytes and a median of 8.3 ms but retained only 82.00% validation accuracy. These experiments used validation inputs and an independent timing run.

The full metrics table includes training and validation accuracy, serialized weight payload, compression formats, declaration counts and latency percentiles. [CSV](results/comparison.csv) · [Benchmark JSON](results/benchmarks.json) · [Layout ablations](results/ablations.json) · [Browser checks](results/tests.log)

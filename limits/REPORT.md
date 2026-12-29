# How small and fast can a CSS digit classifier be?

**A standalone 8,620-byte Brotli stylesheet predicted 9,706 of 10,000 official MNIST labels correctly in each of three browser engines.** On the Apple M4 its median forced style read was 2.0 ms in Chrome, 1 ms in Firefox and 2 ms in WebKit. A second student retained 24 additional correct labels for 767 additional compressed bytes. Both fit the 10,000-byte model budget. The smaller model scored 96.50% on the 3,000-image audit split.

| Frozen stylesheet | Raw CSS bytes | Brotli bytes | Correct / 10,000 in each engine | Chrome p50 / p95 / p99, ms |
|---|---:|---:|---:|---:|
| Baseline | 322,587 | 39,938 | 9,752 | 7.9 / 10.8 / 12.7 |
| Sparse distilled student | 88,062 | 9,387 | 9,730 | 2.8 / 3.8 / 4.5 |
| Student with affine augmentation | 79,716 | 8,620 | 9,706 | 2.0 / 2.6 / 2.9 |

## Compression and selection

The 196 → 64 → 10 teacher supplied the initial weights and soft targets. Students retained a subset of hidden units and the largest-magnitude connections. Training simulated a shared integer codebook per layer and optimized floating shadow weights through each quantization step. The compiler omits zeros, factors groups with equal coefficients into sums, and can name identical input sums shared across neurons. A layer scale and floating bias preserve the student's real-valued logits. CSS performs every multiply, add, ReLU and winner comparison. The byte budget includes the complete model stylesheet and excludes the input document, browser and training artifacts.

Across 21 configurations including the original, development accuracy ranged from 28.23% (rank-four factorization) to the dense baseline. A ternary eight-unit student reached 56.97% in 858 Brotli bytes. A 24-unit multilevel student reached 92.33% in 2,409 bytes. Low-rank truncation without retraining lost more accuracy than the best sparse student at comparable sizes. Binary retained connections performed worse than the larger codebook configurations in this search. Width, density and codebook size varied together, so the grid cannot isolate each training technique's causal effect.

![Development accuracy versus CSS size](figures/frontier.svg)

Architecture and compression choices used 3,000 development images from the baseline validation split. The remaining 3,000 supplied an audit score after each selection. Both halves had historical exposure through baseline model selection. The 10,000 official test images had already been used for baseline evaluation. We report both frozen students because development favored the smaller augmented student (96.97% versus 96.83%) while official test accuracy favored the earlier student (97.30% versus 97.06%). Neither result establishes 97% accuracy on a fresh population of writers. [Full frontier](results/frontier.csv) · [Experiment ledger](LEDGER.md)

## Engine agreement and latency

All **90,000 browser predictions** matched the corresponding exported numerical model. Across all 900,000 observed logits, every absolute discrepancy from the reference was within 0.00025 + 0.00002 × |reference|. The largest observed reference discrepancy was 0.000194. Browser serializations often differed even when the winner agreed. For example, 30,676 of the baseline's 100,000 logits differed numerically between Chrome and Firefox, with a maximum absolute difference of 0.000300. The NPZ files preserve every observed value and the pairwise table gives the counts for every combination. [Engine results](results/engines.csv) · [Pairwise differences](results/pairwise.csv) · [Every incorrect prediction](results/misclassifications.csv)

![Empirical latency distributions](figures/latency.svg)

Measurements used macOS 27.2.1 arm64, Chrome 159.0.8154.113, Firefox 162.0.1 and Playwright WebKit 27.2. Each run warmed up on 20 images, wrote all 196 inputs per observation and forced a read of the computed winner. Timing stops before sampling the ten logits. Results include style evaluation and CSSOM access. End-to-end input processing, layout, painting and display refresh were outside the timing interval. Whole-millisecond timer readings in Firefox and WebKit limit resolution; a zero-duration write measures below the clock's granularity. Some full-set runs overlapped CPU training or another browser. A separate forward/reverse-order Chrome control used identical 500-image stratified subsets with one active benchmark at a time. Both orders gave medians of 8.0 ms for the baseline, 2.2 ms for the sparse student and 2.0 ms for the augmented student. [Paired control](results/paired.json)

On the 240-image topology probe all ten layouts delivered the correct numerical winner for every image. Removing numerical registration from the dense hidden layer increased median read time from 9.8 to 65.4 ms. Splitting dense hidden and output computation across two DOM elements took 9.7 ms. The grouped sparse export took 3.0 ms versus 4.4 ms for the equivalent flat decimal-weight export. Adding 196 controls increased the grouped read to 3.5 ms. Making intermediate properties non-inherited reduced that result to 3.4 ms. Native checkbox invalidation took 3.85 ms versus 3.1 ms for the binary inline-property control. These are local paired-input probes, and the two sparse code generators differ in both grouping and scalar representation. [Topology measurements](results/topology.json)

## Strict input and package

The scriptless worksheet links the **unchanged baseline model**. Ten native radio choices load grayscale test images using CSS declarations, and 196 checkboxes support manual binary input. With page JavaScript disabled, all three engines matched Python on each grayscale image, one checkbox reconstruction and the reset state. Verification checked each pixel, each logit and the CSS winner. Binarizing the full test set at 0.5 yielded 9,088/10,000 correct in the numerical reference. Freehand accuracy remains unmeasured. [Open worksheet](strict.html) · [Verification record](results/strict.json)

The installable Python package exports supported PyTorch Sequential, Linear and ReLU graphs with the public compile_css function. Tests compare emitted CSS against PyTorch, including exact ties and adjacent linear layers. [API and reproduction commands](README.md) · [Prior art](PRIOR_ART.md)

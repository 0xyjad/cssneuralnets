# Experiment log

1. Inspected the empty workspace and installed a pinned CPU Python environment. Read prior work on stylesheet inference and the CSS substitution model.
2. Compared three inputs to a scalar ReLU and two-class predictor in Chrome. Typed properties survived the doubling probe. Untyped substitution failed at depth 20.
3. Trained and compiled binary Digits models. The validation winner was linear. Its strict worksheet uses native form controls. Browser test accuracy on all 360 held-out images was 90.83%.
4. Trained all three MNIST candidates. Validation selected the 14×14 input with 64 ReLU units. The 28×28 model ran successfully but had lower validation accuracy and a larger stylesheet.
5. Evaluated the selected compiled model across the complete official test split. All 10,000 CSS predictions matched the exported numerical reference. Accuracy was 97.52%.
6. Compared decimal rounding, unstructured pruning with quantization, structured unit removal, chunking and source compression. Removing a quarter of units without retraining reduced validation accuracy to 82%.
7. Built and recorded the drawing instrument and checked freehand input writes. The screenshot and video capture real computation from embedded sample pixels.
8. Validated both demos using local files in Chrome, Firefox and WebKit. Automated checks exercise actual strict checkbox transitions with document JavaScript disabled, compare intermediates to Python and inspect the rendered counter style. The cross-engine checks cover representative inputs. Full test-set benchmarking was performed in Chrome.

All requested milestones have executable entry points in the Makefile. Future work could measure freehand generalization on independently collected strokes and measure compositor presentation time.

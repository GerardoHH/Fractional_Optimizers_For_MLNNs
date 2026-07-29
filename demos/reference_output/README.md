# Reference output

Logs captured on **TensorFlow 2.20.0 / Keras 3.15.0, CPU only** (backend
`keras3`). They are provided so you can check that a fresh installation
behaves sanely, not as expected values to assert against: as explained in the
top-level README, per-run numbers differ between this stack and the pinned
TensorFlow 2.10.1 used for the paper.

| File | Command |
|---|---|
| `demo1_iris_adam_150ep.txt` | `python demos/demo1_two_pass_protocol.py` (defaults) |
| `demo2_iris_wine_120ep.txt` | `python demos/demo2_geometric_regularization.py --datasets IRIS WINE --epochs 120 --plot` |

## Demo 3

No captured log is shipped, because the run exceeds the time budget of the
machine these references were produced on. Generate your own with:

```bash
python demos/demo3_multiseed_statistics.py --datasets IRIS WINE --seeds 2 --epochs 60
```

For the record, that exact command was run during validation on the stack above
and produced the following median paired differences (fractional − baseline),
which is the row of Table 5 the demo targets:

| family | observed Δlog₁₀V | published (27 benchmarks × 5 seeds) |
|---|---|---|
| sgd | −0.002 | −0.027 |
| adam | −0.771 | −0.824 |
| rmsprop | −0.287 | −0.345 |

All three are negative (compression) and the ordering
`adam` > `rmsprop` > `sgd` matches the paper. The Holm-corrected p-values read
`ns` at this sample size, as the demo's own output explains.

## A note on the epoch budget

The demos default to 120–150 epochs so they finish in minutes; the paper uses
**500 epochs without early stopping**. Configurations with aggressive filtering
(large α combined with large M — for instance WINE/Adam at α\*=0.7, M\*=15, or
IRIS/Adam at α\*=0.8, M\*=30) are the ones that suffer most from the shortened
budget, because the GL correction builds up over the trajectory and needs the
long horizon to pay off. In `demo2_iris_wine_120ep.txt` those two cells show a
large accuracy drop that does **not** appear in Table 3 of the paper.

Run any demo with `--full` to use the paper's 500-epoch budget.


## Fixed in v1.0.1

`demos/_common.py::get_splits` used to flatten the labels with `.ravel()`.
For the binary benchmarks the loader returns `y` with shape `(n, 1)`, matching
the `Dense(1, activation='sigmoid')` head, and flattening it to `(n,)` made
`binary_crossentropy` fail on **TensorFlow 2.10** with

```
ValueError: `logits` and `labels` must have the same shape, received ((None, 1) vs (None,))
```

Keras 3 broadcasts the mismatch silently, so the bug only surfaced on the
pinned paper stack. `get_splits` now preserves the loader's native shapes and
dtypes (`float32 (n, 1)` for binary, `int64 (n,)` for multiclass), which is the
convention the campaign drivers in `experiments/` already used, and raises a
clear error if that invariant is ever broken again.

Affected: any demo run touching a binary benchmark (WDBC, and every non-offline
binary alias). Multiclass runs (IRIS, WINE, DIGITS) were unaffected.

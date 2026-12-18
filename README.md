# Fractional-Order Backpropagation as an Implicit Geometric Regularizer for Morphological-Linear Neural Networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GerardoHH/Fractional_Optimizers_For_MLNNs/blob/main/notebooks/01_quickstart_colab.ipynb)

Reference implementation and reproduction package for the paper

> G. Hernández-Hernández, A. Rodríguez-Molina, E. Zamora, W. Gómez-Flores,
> M.G. Villarreal-Cervantes, *Fractional-Order Backpropagation as an Implicit
> Geometric Regularizer for Morphological-Linear Neural Networks*.

The paper introduces **Fractional SGD, Fractional Adam and Fractional RMSProp**
for Morphological-Linear Neural Networks (MLNNs), derived in one framework from
the truncated Grünwald–Letnikov (GL) operator applied to the temporal sequence
of gradients. Each optimizer differs from its integer-order baseline by exactly
one substitution,

$$
g_t \;\longmapsto\; g_t^{(\alpha,M)} \;=\; \sum_{k=0}^{M-1} c_k^{(\alpha)}\, g_{t-k}
$$

$$
c_0^{(\alpha)} = 1,
\qquad
c_k^{(\alpha)} = \left(1 - \frac{\alpha+1}{k}\right) c_{k-1}^{(\alpha)},
\qquad k = 1,\dots,M-1
$$

The central finding is that the GL memory acts as an **implicit geometric
regularizer**, not as a convergence accelerator: it damps persistent gradient
directions, which compresses the hyperboxes of the morphological layer by up to
six orders of magnitude while preserving accuracy for the adaptive families.

---

## What reproduces, and on which stack

The numbers in Tables 3–5 and Figures 3–12 were produced on **TensorFlow 2.10.1
/ Keras 2.10.0** (`environment-paper.yml`). That stack needs Python 3.9/3.10
and is increasingly hard to install, so this package also runs on **modern
TensorFlow (≥ 2.16, Keras 3)** through a second optimizer backend that
implements the same equations.

| | TF 2.10.1 (`environment-paper.yml`) | TF ≥ 2.16 (`environment.yml`) |
|---|---|---|
| Exact values of Tables 3–5 | yes | **no** |
| Volume compression, sign and order of magnitude | yes | yes |
| Family ordering FAdam > FRMSProp > FSGD | yes | yes |
| Accuracy neutrality of the adaptive families | yes | yes |
| GL coefficients, update rule, warm-up | identical | identical |

Random number generation, weight-initialization order and floating-point
reduction order all differ between Keras 2.10 and Keras 3, so per-run values
differ. What survives is what the paper actually claims. As a concrete example,
`demo3` on a two-dataset subset under TF 2.20 gives median $\Delta\log_{10} V$ of $-0.77$
(adam), −0.29 (rmsprop) and −0.002 (sgd), against the published 27-benchmark
values of $-0.824$, $-0.345$ and $-0.027$: the ordering and the magnitudes carry over.

`model/fractional/_optimizers_tf210.py` is the archival artifact: its code is
unmodified from the runs that produced the paper (only comments and docstrings
were removed, see below). The dispatcher in
`model/fractional/FractionalOptimizers.py` picks the backend automatically and
records the choice in `ACTIVE_BACKEND`.

### Source comments

The library, experiment drivers and dataset loader are shipped **without
comments or docstrings**. The five files a reader is meant to start from keep
their full documentation, because they are what explains the method:

```
tests/test_gl_properties.py            properties (P1)-(P3) of Section 4.2
tests/test_optimizer_update_rule.py    Eqs. (13) and (19), verified numerically
demos/demo1_two_pass_protocol.py       Algorithm 2, Section 5.2
demos/demo2_geometric_regularization.py  Sections 5.4-5.6, Tables 3-4, Fig. 4
demos/demo3_multiseed_statistics.py    Section 5.10, Table 5
```

Comment removal was verified not to alter code: for every processed file the
token stream, excluding comments and docstrings, is byte-identical before and
after, and the whole tree still compiles and passes both test suites.

---

## Install

Two conda environment files are provided. Pick the one that matches your goal.

### To reproduce the paper — `environment-paper.yml`

This is the development environment the campaign was run in: **Python 3.9,
TensorFlow 2.10.1, Keras 2.10.0, CUDA 11.2, cuDNN 8.1**.

```bash
conda env create -f environment-paper.yml
conda activate Tensorflow_2_10_GPU
python check_environment.py
```

TensorFlow 2.10 is the **last release with native GPU support on Windows**;
from 2.11 onward Windows GPU requires WSL2. That constraint, not inertia, is
why the project is pinned here. For a CPU-only install, delete the
`cudatoolkit` and `cudnn` lines from the file — the three demos are
CPU-friendly by design.

`check_environment.py` should report `ACTIVE_BACKEND: tf210`.

### To just run the code — `environment.yml`

TensorFlow 2.10 has no wheels for Python 3.11+, so on a current machine use
the modern stack (TensorFlow ≥ 2.16, Keras 3):

```bash
conda env create -f environment.yml
conda activate fomlnn
python check_environment.py
```

This reports `ACTIVE_BACKEND: keras3` and reproduces the qualitative findings
but not the exact values of Tables 3–5 — see the comparison table above.

### Without conda

`requirements-paper.txt` and `requirements.txt` mirror the two YAML files for
pip/venv users. They do **not** install the CUDA runtime, so GPU users should
prefer the conda route.

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python check_environment.py
```

### Verifying the install

`check_environment.py` reports the Python and package versions, whether a GPU
was detected, which fractional backend is active, that the library imports,
that the GL coefficients satisfy property (P1), and that the four offline
datasets load. Run it before launching a demo — it takes a second, the demos
take minutes.

The three demos use only datasets bundled with scikit-learn, so **they run
offline**. The remaining benchmarks are fetched from UCI/OpenML on first use
(needs `ucimlrepo`, included in both environment files) and cached under
`Datasource/`.

---

## Run it in your browser (Google Colab)

Three notebooks reproduce the paper's figures directly in Google Colab — no
install needed; each one clones this repository and runs on Colab's current
TensorFlow/Keras 3 stack (the `keras3` backend; see the note above on what
reproduces exactly on which stack).

| Notebook | Reproduces | ≈ runtime (Colab CPU) |
|---|---|---|
| [`01_quickstart_colab.ipynb`](https://colab.research.google.com/github/GerardoHH/Fractional_Optimizers_For_MLNNs/blob/main/notebooks/01_quickstart_colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GerardoHH/Fractional_Optimizers_For_MLNNs/blob/main/notebooks/01_quickstart_colab.ipynb) | the GL filter's coefficients and tail-mass law, and the paired baseline-vs-fractional protocol with convergence curves and hyperbox volumes | 10 min |
| [`02_hyperbox_geometry_colab.ipynb`](https://colab.research.google.com/github/GerardoHH/Fractional_Optimizers_For_MLNNs/blob/main/notebooks/02_hyperbox_geometry_colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GerardoHH/Fractional_Optimizers_For_MLNNs/blob/main/notebooks/02_hyperbox_geometry_colab.ipynb) | the hyperbox-evolution showcase (Fig. 5) on a 2-D projection of WDBC, and the volume-compression lollipop across datasets and families | 25–35 min |
| [`03_paper_figures_colab.ipynb`](https://colab.research.google.com/github/GerardoHH/Fractional_Optimizers_For_MLNNs/blob/main/notebooks/03_paper_figures_colab.ipynb) [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GerardoHH/Fractional_Optimizers_For_MLNNs/blob/main/notebooks/03_paper_figures_colab.ipynb) | $(\alpha, M)$ sensitivity heatmaps, the mechanistic instrumentation figure, the train–validation gap scatter, the critical-difference diagram and the regularizer Pareto frontier | 20–30 min with `QUICK = True` |

The notebooks favour readability and Colab's time budget: theory figures and
the aggregate diagrams are exact, training-based figures run at the paper's
protocol on small benchmarks or at a reduced scale clearly marked in each
section. Everything they do is also available as plain scripts under `demos/`
and `experiments/`.

---

## The three demos

```bash
python check_environment.py                          # < 5 s: verify the install
python tests/test_gl_properties.py                   # < 1 s, no training
python tests/test_optimizer_update_rule.py           # ~20 s
python tests/validate_fractional_rmsprop.py          # ~10 s
python tests/validate_adaptive_fractional_sgd.py     # ~20 s

python demos/demo1_two_pass_protocol.py
python demos/demo2_geometric_regularization.py
python demos/demo3_multiseed_statistics.py
```

Runtimes below are for CPU-only TensorFlow on a modest machine. Every demo takes
`--epochs`, and `--full` switches to the paper's 500-epoch budget.

### `demo1_two_pass_protocol.py` — the fairness protocol (§5.2, Algorithm 2)

Runs both passes on one benchmark. **Pass 1** gives the *integer-order baseline*
its own learning-rate sweep over five values; the winner $\eta^{\ast}$ is selected
on validation accuracy. **Pass 2** evaluates the fractional $(\alpha, M)$ grid
**at that same** $\eta^{\ast}$, from identical initial weights. The test partition is touched exactly
once per arm, after all selection is done.

The point is that the asymmetry criticized in part of the fractional-optimization
literature is *reversed in favour of the baseline*: the fractional arm inherits
$\eta^{\ast}$ and can never win by having a better-tuned step size.

*Default: IRIS, Adam, 150 epochs, reduced 3×2 grid — about 4 minutes.*
Options: `--dataset {IRIS,WINE,WDBC,DIGITS}`, `--family {sgd,adam,rmsprop}`,
`--full` (500 epochs and the complete 10×8 grid).

### `demo2_geometric_regularization.py` — the central claim (§5.4–5.6, Tables 3–4, Fig. 4)

At the $(\eta^{\ast}, \alpha^{\ast}, M^{\ast})$ already selected in the paper, trains each baseline and its
fractional counterpart from identical weights and reports accuracy, mean finite
hyperbox volume, compression in orders of magnitude, and the optimization gap.
Prints the published Tables 3–4 rows underneath for comparison, and aggregates
the per-family geometric-mean compression that Figure 4 plots.

*Default: IRIS + WINE + WDBC × 3 families, 150 epochs — about 10 minutes.*
Options: `--datasets`, `--families`, `--full`, `--plot` (writes a lollipop
figure in the style of Figure 4). Results go to `results/demo2_results.csv`.

Expect the family ordering of §5.5 — FAdam compresses most, FRMSProp next,
FSGD least — because the adaptive normalization preserves the directional
anti-persistence, while FSGD inherits only the magnitude damping of (P3).

**On the epoch budget.** The demos default to 120–150 epochs so they finish in
minutes; the paper uses 500 epochs without early stopping. Cells with aggressive
filtering (large $\alpha$ with large $M$) are the ones that suffer most from the short
budget, because the GL correction is cumulative along the trajectory — expect a
visible accuracy drop there that does not appear in Table 3. Use `--full` for
the paper's budget. See `demos/reference_output/README.md`.

### `demo3_multiseed_statistics.py` — the inferential claim (§5.10, Table 5)

Repeats each paired run under several seeds with the data partitions held fixed,
so the seed varies only initialization and minibatch shuffling. Accuracy is read
on the validation partition, volume as the per-unit geometric mean. Then runs the
nine two-sided Wilcoxon signed-rank tests and corrects them with Holm, exactly as
in the paper.

*Default: IRIS + WINE × 3 families × 3 seeds, 120 epochs — about 12 minutes.*
Options: `--datasets`, `--seeds`, `--epochs`. Results go to
`results/demo3_multiseed.csv`.

With two or three datasets the Wilcoxon test has almost no power, so the
p-values here will read `ns`. That is expected: the demo reproduces the
**procedure** and the sign and magnitude of the effects; the published
p-values need all 27 benchmarks.

---

## Layout

```
environment-paper.yml              conda env of the paper: TF 2.10.1 GPU, Python 3.9
environment.yml                    conda env for modern TensorFlow (>= 2.16)
check_environment.py               verifies the install and reports the active backend
model/
  _compat.py                       Keras 2 / Keras 3 shims
  dendral/DendralLayer.py          morphological neuron; hyperbox W_min / W_max
  dendral/MLNN.py                  baseline MLNN (integer-order optimizers)
  fractional/FactionalCalculus.py  GL coefficients, Eqs. 15–17
  fractional/FractionalOptimizers.py   backend dispatcher (import this)
  fractional/_optimizers_tf210.py      paper artifact, TF 2.10, code unmodified
  fractional/_optimizers_keras3.py     mirror for TF >= 2.16
  fractional/FractionalMLNN.py     MLNN wired to a fractional optimizer
  fair_comparison.py               paired init, seeds, two-pass protocol (Alg. 2)
Datasource/DatasetsLoader.py       27 benchmarks, stratified 60/20/20, train-only scaling
paper_configs.py                   frozen (η*, α*, M*) + published Tables 3–5 values
demos/                             the three demos above
notebooks/                         Colab-ready reproductions of the paper's figures
experiments/                       full-campaign drivers (see below)
tests/                             four validation suites; see below
```

## Tests

| File | What it checks |
|---|---|
| `test_gl_properties.py` | Properties (P1)–(P3) of Section 4.2, including that the truncated mass matches the closed form of Eq. 18. Pure numerics, no training. |
| `test_optimizer_update_rule.py` | That the shipped optimizer reproduces Eqs. (13) and (19) literally, against a NumPy reference: warm-up, the $S_M^{(\alpha)}$ scaling of (P3), and that the buffer holds raw rather than filtered gradients. |
| `validate_fractional_rmsprop.py` | Six checks on `FractionalRMSProp`: argument validation, GL weights, two closed-form update steps, and parity with stock Keras RMSProp at $\alpha=1$, $M=1$. |
| `validate_adaptive_fractional_sgd.py` | Seven checks on `AdaptiveFractionalSGD`: the $\alpha$ schedules, the callback that drives them during `fit`, and parity with `FractionalSGD` when adaptation is off. |

All four run on either backend. One detail is backend-dependent and the RMSProp
suite reports it explicitly: the paper's optimizers normalize with
$g/(\sqrt{v}+\epsilon)$, whereas stock Keras uses $g/\sqrt{v+\epsilon}$. The two
differ by $O(\epsilon)=O(10^{-7})$ — the asymmetry described in footnote 1 of the
paper — so the closed-form assertions are evaluated against whichever
convention the active backend uses.

## Reproducing the full campaign

The drivers that produced the published figures are in `experiments/`. They are
long-running and expect the complete 27-benchmark suite (`pip install ucimlrepo`).

```bash
python experiments/multiseed_campaign.py            # §5.10, Table 5, 810 paired runs
python experiments/ablation_training_regime.py      # §5.9, Figure 10
python experiments/mechanistic_instrumentation.py   # §5.8, Figures 8–9
python experiments/benchmark_frac_overhead.py       # the per-step overhead below 8%
python experiments/plot_cd_diagram.py               # Figure 11
python experiments/plot_sensitivity_heatmaps.py     # Figure 7
```

`experiments/mechanistic_instrumentation.py` is worth singling out: it records
the raw gradient and its GL-filtered counterpart at every iteration and produces
the damping-ratio, lag-one-cosine and autocorrelation panels that show the
filtered sequence is **anti-persistent** — the mechanism behind Conclusion 2.

## Datasets

27 public benchmarks, 14 binary and 13 multiclass, from 150 to 20,000 samples
and 4 to 64 features. Stratified 60/20/20 train/validation/test splits at a
fixed seed; features standardized with statistics computed on the training
partition only. IRIS, WINE, WDBC and DIGITS ship with scikit-learn; the rest are
downloaded on first use and cached.

## Citation

Please cite both the paper and the software.

**Paper**

```bibtex
@article{HernandezHernandez2026FractionalMLNN,
  author  = {Hern{\'a}ndez-Hern{\'a}ndez, Gerardo and Rodr{\'i}guez-Molina,
             Alejandro and Zamora, Erik and G{\'o}mez-Flores, Wilfrido and
             Villarreal-Cervantes, Miguel Gabriel},
  title   = {Fractional-Order Backpropagation as an Implicit Geometric
             Regularizer for Morphological-Linear Neural Networks},
  year    = {2026},
  note    = {Manuscript under review}
}
```

**Software**

```bibtex
@software{HernandezHernandez2026FractionalOptimizers,
  author    = {Hern{\'a}ndez-Hern{\'a}ndez, Gerardo},
  title     = {Fractional Optimizers for Morphological-Linear
               Neural Networks},
  version   = {1.1.0},
  year      = {2026},
  url       = {https://github.com/GerardoHH/Fractional_Optimizers_For_MLNNs}
}
```


## License

MIT — see `LICENSE`.

# Sub-Gaussian Variance Proxy for Discrete and Continuous Distributions

### Authors

* [Soufiane Atouani](https://www.linkedin.com/in/soufiane-atouani-93722a15b/), Université Grenoble Alpes, Inria, CNRS, Grenoble INP, LJK, 38000 Grenoble, France
* [Olivier Marchal](https://math.univ-lyon1.fr/~marchal/index.html), Université Jean Monnet Saint-Étienne, CNRS, Institut Camille Jordan UMR 5208
Institut Universitaire de France, Les Forges 2, 20 Rue du Dr Annino, 42000 Saint-Étienne, France
* [Julyan Arbel](https://www.julyanarbel.com/), Université Grenoble Alpes, Inria, CNRS, Grenoble INP, LJK, 38000 Grenoble, France

### Abstract

We investigate the problem of characterizing the optimal variance proxy for sub-Gaussian random variables. We apply a general characterization method to discrete random variables with equally spaced atoms. We thoroughly study 3-mass distributions, thereby generalizing the well-studied Bernoulli case. We also prove that the discrete uniform distribution is strictly sub-Gaussian. Finally, we provide an open-source Python package that combines analytical and numerical approaches to compute optimal sub-Gaussian variance proxies across a wide range of distributions.

---

## 🛠 Project Overview

This repository contains the implementation of the optimal sub-Gaussian variance proxy for:

- **Bernoulli and Binomial**: Compute the optimal sub-Gaussian variance proxy for Bernoulli and Binomial distributions.
- **Uniform (Continuous and Discrete)**: Compute the proxy for uniform distributions, including sums of independent uniforms.
- **Truncated Normal**: Compute the proxy for truncated normal distributions.
- **Triangular Distribution**: Advanced class for strict sub-Gaussian proxy variance, including numerical optimization and plotting.
- **3-Mass Discrete Distributions**: Classes for symmetric and asymmetric 3-mass distributions.
- **Beta and Kumaraswamy Distributions**: Compute the proxy for Beta and Kumaraswamy distributions, with adaptive optimization.



### Symmetric vs. Asymmetric Formulas

One of the key features of this implementation is the handling of **3-mass distributions**:

1. **Symmetric Case ():** Uses a specialized analytical formula derived specifically for symmetry.
2. **Asymmetric Case ():** Uses a generalized numerical optimization approach to solve for the proxy across the probability simplex.

We demonstrate that in the special case where the generalized asymmetric implementation converges to the same results as the symmetric formula.

---

## 🚀 How to Run the Tests

To ensure reproducibility, we provide a validation suite that replicates the paper's figures and checks numerical consistency.

### Requirements

* `numpy`
* `scipy`
* `matplotlib`
* `mpmath` (increased internal precision for the three-mass, triangular, Beta and truncated laws)

```bash
pip install -r src/requirements.txt
```

### Regression suite

From the project root:

```bash
python -m pytest -v
```

* `tests/test_unit_variance_proxy.py`: smoke and regression tests for every routine of the package.
* `tests/test_variance_proxy.py`: independent two-sided MGF cross-check of the three-mass solver (236 laws), regime boundaries, the negative-contact example, and reflection and scaling invariances.

### Paper figures

The figures of the paper (and the paired-classifier table of the supplement) are produced by `generate_figures.py` at the project root, which Quarto runs before rendering:

```bash
python generate_figures.py
```

### Visual checks

```bash
python -m tests.visual_checks
```

**Via VS Code Debugger:**
Use the provided `launch.json` configuration to run the `tests.visual_checks` module directly. Each check is switched on or off by a flag at the top of the script.

---

## 📊 Expected Outputs

The visual checks script (`tests/visual_checks.py`) produces several plots and logs that validate the theoretical findings:

### 1. Numerical Equivalence (`plot_sym_vs_asym`)

The script compares `SubGaussian3MassAsymmetricProxy` and `SubGaussian3MassSymmetricProxy`. For $p_1 = p_2 = p < 1/6$, it calculates the maximum absolute error between the two different formulas.

* **Output:** `Numerical equivalence (rtol=1e-10): True`
* **Significance:** Confirms that the two distinct mathematical approaches yield consistent results in the symmetric limit. This is a consistency check only: the asymmetric cases are validated against the MGF by `tests/test_variance_proxy.py`.

### 2. Beta & Bernoulli Reproduction (`plot_marchal_arbel_2017_beta`)

Reproduces Figure 1 from [Marchal and Arbel (2017)](https://projecteuclid.org/journals/electronic-communications-in-probability/volume-22/issue-none/On-the-sub-Gaussianity-of-the-Beta-and-Dirichlet-distributions/10.1214/17-ECP92.full), comparing the optimal proxy for Beta distributions against the Bernoulli case and the theoretical upper bound.


### 3. Symmetric Bounds (`plot_symmetric_bounds`)

Plots $2p \le \sigma^2_{\mathrm{opt}} \le \sigma^2_{\mathrm{up}} = (1-2p)^2/(4(1-4p))$ for the symmetric 3-mass law with $p < 1/6$.

### 4. 3-Mass Stability Sweep (`sweep_asymmetric_nan`, off by default)

An exhaustive run (249,500 pairs, about 7 minutes) through every pair $(p_1, p_2)$ of the $0.001$ grid with $p_1 \le p_2$ and $p_1 + p_2 < 1$ (the other pairs are reflections), to ensure that the numerical solver for the asymmetric case remains stable and never produces `NaN` values (success rate 1.0). It checks finiteness only, not the values.

---

## 📂 Repository Structure

* `src/`: Contains the core logic for `variance_proxy`.
* `tests/`: Contains the regression suite (`test_unit_variance_proxy.py`, `test_variance_proxy.py`), `visual_checks.py` for interactive sanity plots and the usage demo notebook.
* `generate_figures.py`: produces the figures of the paper.
* `notebooks/`: (Optional) If you have Quarto/Jupyter examples for Computo.

---

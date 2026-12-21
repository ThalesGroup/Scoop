<h1 align="center">Scoop</h1>

<p align="center">
  <b>An Optimization Algorithm for Profiling Attacks against Higher-Order Masking</b><br>
  <sub><b>S</b>e<b>C</b>ond-<b>O</b>rder prec<b>O</b>nditioned s<b>P</b>arse stochastic mirror descent, in PyTorch</sub>
</p>

<p align="center">
  <a href="https://doi.org/10.46586/tches.v2025.i3.56-80"><img alt="Paper: TCHES 2025, issue 3" src="https://img.shields.io/badge/TCHES-2025%20(3)-1d4f9f"></a>
  <a href="https://eprint.iacr.org/2025/498"><img alt="ePrint 2025/498" src="https://img.shields.io/badge/ePrint-2025%2F498-b23a26"></a>
  <img alt="Python 3.12" src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white">
  <a href="https://pytorch.org"><img alt="PyTorch 2.6 or later" src="https://img.shields.io/badge/PyTorch-2.6%2B-EE4C2C?logo=pytorch&logoColor=white"></a>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-2da44e"></a>
</p>

<p align="center">
  <a href="#about">About</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#hyperparameters">Hyperparameters</a> ·
  <a href="#examples">Examples</a> ·
  <a href="#reproducing-the-paper">Reproducing the paper</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/scoop-algorithm-dark.svg">
    <img src="assets/scoop-algorithm-light.svg" alt="One iteration of Scoop: the mini-batch gradient feeds a Hutchinson estimate of the Hessian and a gradient momentum, the momentum is preconditioned and clipped, then applied as a step in the dual space" width="900">
  </picture>
</p>

> [!NOTE]
> Improvements have been made to the Scoop implementation since the publication of the paper. Results obtained with the `main` branch may therefore differ from those of the paper, even with the same seed. The code that produced the results of the paper is kept on the [`ches25-paper`](https://github.com/ThalesGroup/Scoop/tree/ches25-paper) branch.

## About

Gradient-based deep learning profiling attacks (DL-SCA) suffer from masking: the learning process initially stalls on a *plateau*. As the masking order increases, the gradients get smaller and the loss landscape exhibits a prominent saddle point that interferes with the optimization.

**Scoop** is an optimization algorithm designed for this setting. It gathers two ingredients:

- **Second-order information.** The update is preconditioned by a Hutchinson estimation of the diagonal of the Hessian, which mitigates the impact of low-gradient areas.
- **Sparse mirror descent.** The step is taken in the dual space of an $\ell_{1+\epsilon}$ potential. Its implicit regularization leverages the intrinsic sparsity of the valuable information in side-channel traces.

This repository contains the PyTorch implementation of Scoop, as well as supplementary materials for additional figures and reproducing the results of the paper:

> **Scoop: An Optimization Algorithm for Profiling Attacks against Higher-Order Masking**<br>
> Nathan Rousselot, Karine Heydemann, Loïc Masure and Vincent Migairou<br>
> *IACR Transactions on Cryptographic Hardware and Embedded Systems*, 2025(3), 56–80.
> [Paper](https://doi.org/10.46586/tches.v2025.i3.56-80) · [Extended version](https://eprint.iacr.org/2025/498)

## Installation

To avoid any conflicts, we recommend using a virtual environment, created with [`uv`](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/ThalesGroup/Scoop
cd Scoop
```

Create a new virtual environment and activate it:

```bash
uv venv scoop_ches25 --python 3.12.2
source scoop_ches25/bin/activate
```

Then, install the required packages. The main ones are `torch`, `numpy`, `optuna` and `sympy`, and their versions are pinned in `requirements.txt`:

```bash
uv pip install -r requirements.txt
```

> [!WARNING]
> The `requirements.txt` file has been generated on a Linux platform. If you are using a different platform, you may need to manually install the required packages.

<details>
<summary><b>Using another CUDA version</b></summary>
<br>

The CUDA version on our platform is 12.0. If you have CUDA 11.8 or CUDA 12.6 (or any prior or subsequent version), you may need to install the corresponding version of `torch` and `torchvision`. You can find the appropriate step to install `torch` for your CUDA version [here](https://pytorch.org/get-started/locally/).

</details>

<details>
<summary><b>LaTeX rendering of the figures</b></summary>
<br>

Some figures require LaTeX compilation, you might have to install the following packages:

```bash
sudo apt-get install texlive texlive-latex-extra texlive-fonts-recommended dvipng cm-super
```

</details>

## Quick start

At this time, Scoop has only been implemented in PyTorch. `Scoop` is a class that inherits from `torch.optim.Optimizer`, hence one can use it as any other optimizer in PyTorch:

```python
from scoop.scoop import Scoop

optimizer = Scoop(model.parameters(), lr=lr)
```

The main difference with a standard optimizer is that Scoop relies on a Hessian estimator. `Scoop` has a `hutchinson_hessian` method that updates the Hessian estimation in-place. This method differentiates the gradients a second time, so the backward pass that precedes it must keep its graph (`create_graph=True`). The training loop is then slightly modified:

```python
import math
import torch.nn.functional as F

hessian_update = 10  # update the Hessian estimation every 10 mini-batches

for iteration, (X_batch, Y_batch) in enumerate(train_loader):
    optimizer.zero_grad()
    Y_pred = model(X_batch)  # log-probabilities
    loss = F.nll_loss(Y_pred, Y_batch) / math.log(2)
    update_hessian = iteration % hessian_update == 0
    loss.backward(create_graph=update_hessian)
    if update_hessian:
        optimizer.hutchinson_hessian()  # SCOOP SPECIFIC LINE
    optimizer.step()
```

In case the update is too costly, one can decide to update the Hessian estimation every $k$ iterations (meaning $k$ mini-batches), as done above. This should not hinder the performance of the algorithm too much and is actually used in some second-order optimization algorithms.

> [!TIP]
> `scoop.train_model.train_model` implements this loop, with validation and saving of the best model.

`hutchinson_hessian` raises an error if the gradients were computed without `create_graph=True`, and can only be called once per backward pass.

## Hyperparameters

| **Hyperparameter** | **Description**                                    | **Default**           | **Suggested Range**                |
|--------------------|----------------------------------------------------|-----------------------|------------------------------------|
| `lr`               | Learning rate                                      | 1e-4                  | [1e-5, 1e-2]                       |
| `betas`            | Momentum parameters                                | (0.965, 0.99)         | [0.9, 0.999]                       |
| `weight_decay`     | $\ell_2$ regularization                            | 0                     | [0, 0.3]                           |
| `rho`              | Scaling of the Hessian in the clipping $c(\cdot)$  | 1                     | See below                          |
| `eps`              | $\epsilon$ of the $\ell_{1+\epsilon}$ mirror map   | 0.1                   | See below                          |
| `estimator`        | Hessian estimator                                  | `"biased_hutchinson"` | `"classic"`, `"biased_hutchinson"` |
| `hessian_iter`     | # of iterations for Hessian estimator              | 5                     | As much as you can afford[^1]      |

[^1]: One iteration is already much better than **Adam**.

While default values are given, we suggest adding those hyperparameters to the fine-tuning search grid.

- `estimator`: `"classic"` draws the probing vector from a Rademacher distribution (unbiased Hutchinson estimator), `"biased_hutchinson"` from a Rademacher distribution scaled to $\pm 0.9$ (Theorem 3 of the paper). `"low_variance"` is accepted as a former name of `"biased_hutchinson"`.
- `rho`: the update is $c(h^{-1}g) = \text{sign}(g)\min\left(|g| / \max(\rho h, 10^{-15}), 1\right)$. $\rho = 1$ is Algorithm 1 of the paper. A lower value clips more coordinates (in the limit, the update is a sign descent in the dual space), a higher value gives smaller steps.
- `eps`: $\epsilon$ where $\psi(x) = \|x\|_{1+\epsilon}$. It is by default set to 0.1, but in case you face a problem where sparsity in $\mathbf{F}$ is not desired, you can set $\epsilon \geq 1$. $\epsilon = 1$ would be Newton's method approximation of **Scoop**, and would behave similarly to the Hutchinson variant of [Sophia](https://arxiv.org/abs/2305.14342) (Liu *et al.*).

## Repository layout

```
Scoop
├── scoop
│   ├── scoop.py              # the Scoop optimizer, originally a fork of the Sophia optimizer
│   ├── train_model.py        # training loop with the Hessian updates
│   ├── custom_mlp.py         # MLP used for the hyperparameter search
│   ├── metrics.py            # guessing entropy
│   ├── load_ascad_data.py    # loading of the ASCADv1 dataset
│   ├── analysis.py           # analytical DL-SCA model (Section 2 of the paper)
│   └── utils.py              # AES S-box and labels construction
├── examples                  # scripts and notebooks, see below
├── assets                    # figures of this README
└── requirements.txt
```

## Examples

`Scoop` is shipped with some demonstration scripts and notebooks that reproduce some of the main results of the paper. They are found in the `examples/` directory:

| **File Name** | **Type** | **Description** |
|---------------|----------|-----------------|
| `analytical_model.py` | Python Script | Performs analytical DL-SCA on a toy example. Computes the exact loss landscape and reproduce figures 2.4.1a and 2.4.1b. |
| `ascadv2_attack.ipynb` | Jupyter Notebook | Given a pre-trained model, reproduces the attack on ASCADv2 and generates Fig. 6.3.1b. |
| `ascadv2_profiling.ipynb` | Jupyter Notebook | Reproducing the profiling on ASCADv2 and generates Fig. 6.3.1a. |
| `finetuning_table_generation.ipynb` | Jupyter Notebook | Given a hyperparameter optimization database output, recompute the different performance metrics in Section 6.2.3. |
| `hutchinson_impact_of_z.py` | Python Script | Studies the role of the law of z for the Hessian estimation (Section 3.3.2), and showcases the potential gain induced by biasing the estimation. |

### Running the examples

To run the examples scripts, you can use the following command from the root of the repository:

```bash
python -m examples.<example_name>
```

For the Jupyter notebooks, install the notebook package if not already done, then open the desired notebook and run the cells:

```bash
pip install notebook
cd examples
jupyter notebook
```

> [!IMPORTANT]
> **Pre-trained model**: the pre-trained model is heavy (>900MB) and is not included in this repository. You can download it from the GitHub repository.

## Reproducing the paper

To reproduce the results of the paper, use the [`ches25-paper`](https://github.com/ThalesGroup/Scoop/tree/ches25-paper) branch, which holds the code that produced them:

```bash
git clone --branch ches25-paper https://github.com/ThalesGroup/Scoop
```

The `main` branch contains improvements of the Scoop implementation, and may give different results, even with the same seed.

## Citation

If you use Scoop, or this code, in your research please cite the following paper:

```bibtex
@article{rousselot2025scoop,
  title={Scoop: An Optimization Algorithm for Profiling Attacks against Higher-Order Masking},
  author={Rousselot, Nathan and Heydemann, Karine and Masure, Lo{\"\i}c and Migairou, Vincent},
  journal={IACR Transactions on Cryptographic Hardware and Embedded Systems},
  volume={2025},
  number={3},
  pages={56--80},
  year={2025},
  doi={10.46586/tches.v2025.i3.56-80}
}
```

## Authors

Nathan Rousselot<sup>1,2</sup>, Karine Heydemann<sup>1</sup>, Loïc Masure<sup>2</sup> and Vincent Migairou<sup>1</sup>

<sup>1</sup> Thales, France<br>
<sup>2</sup> LIRMM, Univ. Montpellier, CNRS

## Code of conduct and security

This project follows a [Code of Conduct](CODE_OF_CONDUCT.md). To report a vulnerability, follow the [Security Policy](SECURITY.md).

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

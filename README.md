# NeuralExcitedStates

Natural Excited States (NES) for discrete spin lattices and fixed-particle-number bosonic lattices.

This repository is a lattice adaptation of the continuous-space Natural Excited States variational Monte Carlo algorithm introduced by Pfau *et al.* and implemented in the [Google DeepMind FermiNet repository](https://github.com/google-deepmind/ferminet). It keeps the determinant-expanded-state idea while replacing continuous electronic coordinates and electronic Hamiltonians with discrete spin configurations or bosonic Fock configurations. It is an independent research implementation and is not part of Google DeepMind, FermiNet, or NetKet.

The lattice ViT follows the factored-attention design studied by Rende and Viteritti, with NES-specific multi-output and complex-amplitude adaptations. See [Are queries and keys always relevant?](https://doi.org/10.1088/2632-2153/ada1a0) and their [NetKet ViT tutorial](https://netket.readthedocs.io/en/stable/tutorials/ViT-wave-function.html).

## Repository layout

~~~text
NeuralExcitedStates/
├── NES/
│   └── nes_lattice/          # spin-lattice NES package
├── BNES/
│   └── nes_bosons/           # bosonic extension; imports nes_lattice
├── examples/
│   └── boson_hofstadter.py   # tiny end-to-end boson example
├── notebooks/
│   └── nes_bosons_tutorial.ipynb
├── pyproject.toml             # installs both packages together
└── README.md
~~~

`nes_bosons` reuses the determinant, optimizer, stochastic-reconfiguration, SPRING, model, and generalized-Ritz utilities in `nes_lattice`. Both packages are installed from the repository root, so no local path hacks or symlinks are required.

## Installation

Python 3.10 or newer is required. From the repository root:

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
~~~

For the tutorial notebook:

~~~bash
python -m pip install -e '.[notebook]'
jupyter lab notebooks/nes_bosons_tutorial.ipynb
~~~

The ordinary `jax` installation targets CPU. For CUDA or other accelerators, install the matching JAX build for the machine before installing this project.

## Quick start: bosons

The included example trains two states for two optimization steps on a tiny $`3\times2`$, one-boson Hofstadter--Bose--Hubbard system and then performs an exact Ritz evaluation:

~~~bash
python examples/boson_hofstadter.py
~~~

This creates `runs/boson_hofstadter_smoke/`. It is deliberately a smoke test, not a converged scientific calculation. Inspect its complete embedded configuration without running JAX:

~~~bash
python examples/boson_hofstadter.py --show-config
~~~

Choose a new run directory or a longer run with:

~~~bash
python examples/boson_hofstadter.py \
  --run-dir runs/my_boson_run \
  --steps 100 \
  --evaluate-after all
~~~

The installed command-line interface can resume and evaluate trusted runs:

~~~bash
nes-bosons train --resume runs/my_boson_run --steps 100
nes-bosons eval --checkpoint runs/my_boson_run --method all
~~~

On resume, `--steps` means additional optimization steps. Checkpoints use Python pickle; only load checkpoints that you created or otherwise trust.

## Quick start: spin lattices

The `nes_lattice` API supports TFIM, Heisenberg, and toric-code Hamiltonians, several neural ansätze, determinant-weighted sampling, Adam, stochastic reconfiguration, and SPRING. A minimal Heisenberg run is:

~~~python
from nes_lattice.train import TrainConfig, save_history, train

config = TrainConfig(
    shape=(4, 4),
    hamiltonian="heisenberg",
    magnetization=0,
    k=2,
    model="rbm",
    rbm_hidden=64,
    optimizer="sr",
    steps=100,
    n_chains=64,
    n_samples=8,
    print_every=20,
)

parameters, history = train(config)
save_history(history, "runs/heisenberg_4x4/history.json", config)
~~~

Increase sampling and optimization budgets, repeat several seeds, and inspect overlap conditioning and estimator variance before interpreting a production result.

## NES mathematics

Let $`K`$ neural wavefunctions $`\psi_i(\sigma)`$ represent the lowest $`K`$ states of a lattice Hamiltonian. NES works in an expanded configuration space containing $`K`$ replicas,

```math
X=\left(\sigma^{(1)},\ldots,\sigma^{(K)}\right).
```

With the state-as-row and replica-as-column convention used in this code,

```math
A_{ij}(X)=\psi_i\!\left(\sigma^{(j)}\right),
\qquad
\Psi_{\mathrm{NES}}(X)=\det A(X),
```

and Metropolis sampling targets

```math
p_\theta(X)
=
\frac{\left|\det A_\theta(X)\right|^2}
{\sum_{X'}\left|\det A_\theta(X')\right|^2}.
```

The determinant makes the expanded wavefunction antisymmetric under replica exchange and removes the need to add pairwise orthogonality penalties between the $`K`$ neural states.

Define

```math
B_{ij}(X)
=
\left(H\psi_i\right)\!\left(\sigma^{(j)}\right).
```

The matrix local energy and scalar training objective are

```math
E_{\mathrm{L}}(X)=B(X)A(X)^{-1},
\qquad
\mathcal{E}(\theta)
=
\mathbb{E}_{p_\theta(X)}
\left[\operatorname{Tr}E_{\mathrm{L}}(X)\right].
```

The low-energy estimates are obtained from the eigenvalues of the sampled mean matrix. The code also provides an independent generalized-Ritz check in the neural span:

```math
H_{\mathrm{sub}}c=ESc,
\qquad
S_{ij}=\langle\psi_i|\psi_j\rangle,
\qquad
(H_{\mathrm{sub}})_{ij}=\langle\psi_i|H|\psi_j\rangle.
```

The notebook contains the same derivation as typeset MathJax mathematics and connects each object to the implementation.

## Bosonic Hamiltonian

The bosonic package implements a fixed-particle-number Hofstadter--Bose--Hubbard model. In Landau gauge its bulk convention is

```math
\begin{aligned}
H={}&-t_x\sum_{x,y}
\left(b^\dagger_{x+1,y}b_{x,y}+\mathrm{h.c.}\right)\\
&-t_y\sum_{x,y}
\left(e^{2\pi i\alpha x}b^\dagger_{x,y+1}b_{x,y}
+\mathrm{h.c.}\right)
+\frac{U}{2}\sum_{x,y}n_{x,y}(n_{x,y}-1).
\end{aligned}
```

`boundary_x` and `boundary_y` are each `"open"` or `"periodic"`. Periodic boundaries support twist angles for spectral flow and use the compensating seam phase required by the chosen gauge. Configurations obey

```math
\sum_i n_i=N_b,
\qquad
0\le n_i\le n_{\max}.
```

`nmax` is a numerical Hilbert-space cutoff, so bosonic conclusions require a cutoff-convergence check. If `n_bosons` is omitted, the particle count is derived from the filling $`\nu`$ and the number of flux quanta; setting `n_bosons` explicitly is often clearer for small examples.

## Outputs and diagnostics

A bosonic run writes a configuration, CSV history, trusted-local pickle checkpoint, and requested NES/Ritz evaluations. Useful diagnostics include:

- determinant-sampler acceptance and the number of valid walkers;
- the imaginary part and non-Hermiticity noise of the sampled NES matrix;
- overlap rank and condition number in Ritz evaluation;
- agreement between NES, exact Ritz, Monte Carlo Ritz, and exact diagonalization where feasible;
- stability across independent seeds, walker counts, and local occupation cutoffs.

Do not infer a phase or degeneracy only from the requested value of $`K`$. Finite-size scaling, symmetry or topological diagnostics, and independent convergence checks remain necessary.

## Tutorial notebook

Open [`notebooks/nes_bosons_tutorial.ipynb`](notebooks/nes_bosons_tutorial.ipynb) for rendered equations, construction of the bosonic Hamiltonian, exact diagonalization of a tiny sector, neural-state initialization, and the command for the end-to-end smoke run. Markdown mathematics is rendered by MathJax in Jupyter and by GitHub's notebook viewer.

## Attribution and citations

The NES method and its original continuous-space implementation:

- David Pfau, Simon Axelrod, Halvard Sutterud, Ingrid von Glehn, and James S. Spencer, “Accurate computation of quantum excited states with neural networks,” *Science* **385**, eadn0137 (2024). [DOI](https://doi.org/10.1126/science.adn0137), [arXiv](https://arxiv.org/abs/2308.16848), [FermiNet code](https://github.com/google-deepmind/ferminet).

The factored-attention ViT design adapted in `nes_lattice.vit`:

- Riccardo Rende and Luciano Loris Viteritti, “Are queries and keys always relevant? A case study on transformer wave functions,” *Machine Learning: Science and Technology* **6**, 010501 (2025). [DOI](https://doi.org/10.1088/2632-2153/ada1a0), [arXiv](https://arxiv.org/abs/2405.18874), [NetKet tutorial](https://netket.readthedocs.io/en/stable/tutorials/ViT-wave-function.html).

~~~bibtex
@article{pfau2024accurate,
  author  = {Pfau, David and Axelrod, Simon and Sutterud, Halvard
             and von Glehn, Ingrid and Spencer, James S.},
  title   = {Accurate computation of quantum excited states with neural networks},
  journal = {Science},
  volume  = {385},
  number  = {6711},
  pages   = {eadn0137},
  year    = {2024},
  doi     = {10.1126/science.adn0137}
}

@article{rende2025queries,
  author  = {Rende, Riccardo and Viteritti, Luciano Loris},
  title   = {Are queries and keys always relevant? A case study on transformer wave functions},
  journal = {Machine Learning: Science and Technology},
  volume  = {6},
  number  = {1},
  pages   = {010501},
  year    = {2025},
  doi     = {10.1088/2632-2153/ada1a0}
}
~~~

This is research code. No claim of convergence or production readiness is made.

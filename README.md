> **Archived note:** Active development moved into [invaria v1.1.0](https://github.com/zuhalsicim/invaria) (`physics.symplectic_energy` and `invaria.adapters.tesseract`) and [physdeck v1.1.0](https://github.com/zuhalsicim/physdeck) (2D lattice-Boltzmann wind tunnel and trace inspector).

# multifidelity-fno-cfd

Fixed-budget multi-fidelity CFD corpus design and Laplace-regularized Fourier Neural Operator conservation gating for 2D incompressible Kolmogorov shear flows.

## Problem Statement

Training neural PDE surrogates and large physics models is bottlenecked by the compute cost of generating high-resolution computational fluid dynamics (CFD) corpora. Relying exclusively on fast coarse-grid simulations introduces systematic truncation error in sharp high-Reynolds-number shear layers, whereas spending a fixed simulation budget exclusively on fine-grid simulations starves the operator of parameter and phase coverage. Even after training, unconstrained neural surrogates can violate physical conservation laws under out-of-distribution (OOD) shifts or low-bit weight and activation quantization.

This repository addresses two coupled questions under an explicit simulation cost budget:

1. **Corpus allocation:** Given a fixed CFD compute budget and an empirical runtime cost ratio `c_fine / c_coarse`, how should simulation runs be split and selected across a cheap coarse solver and an expensive fine reference solver?
2. **Promotion gating:** How can a deterministic runtime gate reject out-of-distribution or quantized conservation-violating surrogate predictions without training multi-model ensembles, routing unsafe predictions back to the fine solver?

## Architecture

The package lives in `src/multifidelity_fno_cfd/` and passes `mypy --strict`:

- `solvers.py`: Pseudo-spectral 4th-order Runge-Kutta (RK4) 2D incompressible vorticity-streamfunction Navier-Stokes solver on `[0, 2*pi)^2` with Kolmogorov shear forcing, linear Ekman drag, Orszag 2/3 dealiasing, exact spectral Poisson inversion, trigonometric grid prolongation and restriction, and trajectory kinetic-energy and enstrophy balance diagnostics.
- `fno_uq.py`: Shift-equivariant, resolution-invariant `SpectralConv2d`, `FNO2d`, and coarse-to-fine `ResidualFNO2d` (`base_prediction + FNO_correction`), Parseval-exact spectral divergence and curl training penalties, closed-form last-layer ridge/Laplace precision estimation (`LaplaceSpectralUQ`), and static `W8A8` signed `int8` quantization (`quantize_model_int8`).
- `acquisition.py`: Empirical wall-clock and asymptotic FLOP cost modeling (`measure_solver_cost_model`), strict budget accounting (`compute_budget_allocation`), and four equal-budget corpus strategies (`coarse_only`, `fine_uniform`, `multifidelity_random`, and `multifidelity_active`).
- `conservation_gate.py`: Deterministic four-criterion promotion gate (`ConservationGate`) checking velocity divergence `||div u||_inf`, kinematic curl-vorticity consistency, an analytic differential Gronwall kinetic-energy envelope, and Laplace epistemic uncertainty, with automatic fallback routing to the fine reference solver.
- `benchmark.py` and `cli.py`: Reproducible benchmark runner and CLI entry point emitting verified JSON and Markdown tables in under 20 seconds on CPU.

## Mathematical Formulation

### 1. Governing PDE and Multi-Fidelity Spectral Discretization

On the doubly periodic torus `[0, 2*pi)^2`, scalar vorticity `omega = d_x v - d_y u` evolves under Kolmogorov horizontal shear forcing `F = (A sin(k_f y), 0)` as:

```text
d_t omega + d_x (u * omega) + d_y (v * omega) = (1 / Re) * Lap(omega) - alpha * omega - A * k_f * cos(k_f * y)
-Lap(psi) = omega,    u = d_y psi,    v = -d_x psi
```

with Reynolds number `Re in [100, 1200]`, forcing wavenumber `k_f in {2, 3, 4, 5}`, and Ekman drag `alpha = 0.1`. Zeroing the Nyquist frequency in first-order spectral derivatives makes `d_x u + d_y v = d_x d_y psi - d_y d_x psi = 0` hold to machine precision (`< 1e-14`).

- **Fine reference solver (`N_fine = 64, dt = 0.015`):** Resolves active dealiased modes `|k| <= 21` and preserves kinetic-energy and enstrophy balances accurately across thin high-`Re` shear filaments.
- **Coarse solver (`N_coarse = 16, dt = 0.10`):** Truncates dealiased modes at `|k| <= 5`. At low Reynolds numbers (`Re < 400`), viscous damping suppresses fine shear harmonics so coarse discretization error remains modest (`0.1079`). At high Reynolds numbers (`Re >= 700`), undamped shear filaments and triad interactions more than double the coarse vorticity error (`0.2492`) while concentrating energy in the coarse cutoff shell (`3 <= max(|k_x|, |k_y|) <= 5`).

### 2. Shift-Equivariant FNO, Residual Correction, and Spectral Laplace UQ

`encode_pde_inputs` maps `(omega_0, Re, k_f)` to five shift-equivariant physical channels `(u_0, v_0, omega_0 / 6, 100 / Re, -(k_f / 6) cos(k_f y))`. `FNO2d` predicts the time-advancement increment on top of `(u_0, v_0, omega_0 / 6)` using normalized 2D Fourier integral kernels (`rfft2(h) / (H * W)`), preserving spatial shift equivariance and cross-grid resolution invariance. For multi-fidelity corpora, `ResidualFNO2d` freezes the coarse-trained base operator and learns a weight-decayed spectral residual correction `y_hat(x) = y_base(x) + Delta_FNO(x, y_base(x))` initialized at zero.

To quantify epistemic uncertainty without training ensembles, `LaplaceSpectralUQ` extracts standardized PDE regime coordinates and pooled penultimate spectral-spatial operator statistics, maps them through a three-scale Random Fourier Feature embedding `psi(x) in R^D`, and computes the closed-form ridge/Laplace posterior covariance:

```text
P = beta * Psi_train^T Psi_train + lambda * I,    Sigma = P^{-1}
sigma_epistemic^2(x) = tau * psi(x)^T Sigma psi(x)
```

During `multifidelity_active` corpus construction, fine CFD candidates are selected sequentially from the coarse pool by combining normalized coarse PDE conservation/cutoff residual `r_norm(i)` with current Laplace epistemic uncertainty `uq_norm_t(i)`. After each selection `i*`, updating `P_{t+1} = P_t + beta * psi(x_{i*}) psi(x_{i*})^T` collapses local epistemic variance around `x_{i*}` before running any fine CFD solve, diversifying the batch across distinct high-residual shear regimes.

### 3. Physical Conservation and Epistemic Promotion Gate

Before accepting a surrogate prediction `(u_hat, v_hat, omega_hat)`, `ConservationGate` verifies four deterministic conditions:

1. **Incompressibility:** `||d_x u_hat + d_y v_hat||_inf <= tau_div`.
2. **Curl-vorticity consistency:** `||d_x v_hat - d_y u_hat - omega_hat||_2 / ||omega_hat||_2 <= tau_curl`.
3. **Analytic Gronwall kinetic-energy envelope:** From `dE/dt + 2 * alpha * E <= A * sqrt(E)`, exact integration requires `sqrt(E(T)) <= exp(-alpha * T) * sqrt(E(0)) + (A / (2 * alpha)) * (1 - exp(-alpha * T))`, paired with positive dissipation and enstrophy-to-energy ratio bounds.
4. **Epistemic support:** `sigma_epistemic(x) <= tau_uq`.

Any sample failing a check is routed automatically to `solve_kolmogorov_flow` at `N_fine = 64`.

## Verified Benchmark Results

Reproduced locally with `python -m multifidelity_fno_cfd.cli --seed 42` (total runtime `18.71 s` on CPU, fixed budget `B = 7.50` fine-solver equivalents):

### Solver Cost and Discretization Profile

| Metric | Value |
| :--- | ---: |
| Fine solver (`N=64`, `dt=0.015`, 2/3 dealiased RK4) | 77.57 ms/run |
| Coarse solver (`N=16`, `dt=0.1`, 2/3 dealiased RK4) | 5.60 ms/run |
| Empirical wall-clock cost ratio (`c_fine / c_coarse`) | 13.86x |
| Nominal budget accounting cost ratio | 10.0x |
| Asymptotic FFT-RK4 FLOP ratio | 160.0x |
| Fine solver max divergence `||div u||_2` | 7.57e-15 |
| Fine solver mean energy-balance residual | 6.32e-06 |
| Coarse vorticity relative L2 error (`Re < 400`) | 0.1079 |
| Coarse vorticity relative L2 error (`Re >= 700`) | 0.2492 |

### Fixed-Budget Multi-Fidelity Corpus Comparison

| Strategy | Coarse Runs | Fine Runs | Budget Spent (Fine Eq.) | Rel. L2 (All) | Rel. L2 (`Re >= 700`) | Vorticity Rel. L2 | Drag Proxy Rel. Err. |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `coarse_only` | 54 | 0 | 5.40 / 7.50 | 0.1568 | 0.2150 | 0.1852 | 0.0507 |
| `fine_uniform` | 0 | 7 | 7.00 / 7.50 | 0.2455 | 0.2988 | 0.2211 | 0.0989 |
| `multifidelity_random` | 33 | 4 | 7.30 / 7.50 | 0.1941 | 0.2459 | 0.1968 | 0.1202 |
| `multifidelity_active` | 33 | 4 | 7.30 / 7.50 | 0.1339 | 0.1455 | 0.1493 | 0.0849 |

Under the same `7.30` fine-equivalent expenditure (`33` coarse runs + `4` fine runs), `multifidelity_active` selects fine runs with 23.0% higher mean coarse PDE residual (`0.4998` vs `0.4062` for `multifidelity_random`), lowering overall test relative L2 error by 31.0% against random multi-fidelity (`0.1941 -> 0.1339`), by 45.5% against `fine_uniform` (`0.2455 -> 0.1339`), and lowering high-Reynolds (`Re >= 700`) error by 32.3% against `coarse_only` (`0.2150 -> 0.1455`).

### Physical Conservation and Epistemic Gate Audit

| Audit Regime / Metric | Measured Value |
| :--- | ---: |
| In-distribution test acceptance rate | 93.8% |
| In-distribution vs OOD mean Laplace epistemic std | 0.2199 vs 0.6919 |
| Unseen high-`Re` OOD gate catch rate | 100.0% |
| OOD relative L2 error (before gate vs after fine-CFD fallback) | 0.3923 -> 0.0000 |
| Shared-scale `int8` quantized weight violation catch rate | 100.0% |
| `int8` max `||div u||_inf` (before gate vs after fine-CFD fallback) | 0.992 -> 3.23e-14 |

Static `W8A8` `int8` quantization introduces grid-scale staircase steps whose high-wavenumber spectral derivatives spike velocity divergence `||div u||_inf` to `0.992`; the conservation gate catches 100.0% of these violations and restores divergence-free accuracy (`3.23e-14`) through fine-solver fallback.

## Quickstart

### Installation

```bash
python -m pip install -e ".[dev]"
```

### Run the Reproducible Benchmark CLI

```bash
# Human-readable Markdown tables
python -m multifidelity_fno_cfd.cli --seed 42

# Structured JSON output (and optional file export)
python -m multifidelity_fno_cfd.cli --seed 42 --json
python -m multifidelity_fno_cfd.cli --seed 42 --output-json artifacts/benchmark.json --output-md artifacts/tables.md
```

### Python API Example

```python
from multifidelity_fno_cfd import (
    FINE_SOLVER_CONFIG,
    FlowParameters,
    solve_kolmogorov_flow,
)

params = FlowParameters(reynolds=850.0, k_forcing=4, shear_amplitude=1.9)
result = solve_kolmogorov_flow(params, FINE_SOLVER_CONFIG)
print(f"div_l2={result.divergence_l2:.2e}, energy_res={result.energy_balance_residual:.2e}")
```

### Verification Suite

```bash
ruff check .
ruff format --check .
mypy --strict src tests
pytest -q
```

## References

1. Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., and Anandkumar, A. (2021). Fourier Neural Operator for Parametric Partial Differential Equations. *International Conference on Learning Representations (ICLR)*.
2. Matveev, S., et al. (2025). Lightweight Uncertainty Quantification for Fourier Neural Operators. *arXiv:2508.00643*.
3. Daxberger, E., Kristiadi, A., Immer, A., Eschenhagen, R., Bauer, M., and Hennig, P. (2021). Laplace Redux: Effortless Bayesian Deep Learning. *Advances in Neural Information Processing Systems (NeurIPS)*.
4. Chandler, G. J., and Kerswell, R. R. (2013). Invariant recurrent solutions embedded in a turbulent two-dimensional Kolmogorov flow. *Journal of Fluid Mechanics*, 722, 554-595.

## License

MIT License. See `LICENSE` for details.

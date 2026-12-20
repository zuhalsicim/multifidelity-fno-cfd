"""Fixed-compute-budget multi-fidelity CFD corpus design and active acquisition.

Compares four equal-budget training corpus allocation strategies under an empirical
wall-clock and FLOP cost model (c_fine / c_coarse):
  1. coarse_only
  2. fine_uniform
  3. multifidelity_random
  4. multifidelity_active (combined Laplace epistemic UQ + coarse PDE residual)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import NDArray

from multifidelity_fno_cfd.fno_uq import (
    VORTICITY_SCALE,
    FeatureOperator,
    FNO2d,
    LaplaceSpectralUQ,
    TrainingConfig,
    encode_pde_inputs,
    stack_target_fields,
    train_fno_surrogate,
    train_residual_fno_surrogate,
    unpack_predicted_fields,
)
from multifidelity_fno_cfd.solvers import (
    COARSE_SOLVER_CONFIG,
    FINE_SOLVER_CONFIG,
    FlowParameters,
    SolverConfig,
    SolverResult,
    generate_initial_vorticity,
    solve_kolmogorov_flow,
    spectral_resample,
)

FloatArray = NDArray[np.float64]
StrategyName = Literal[
    "coarse_only",
    "fine_uniform",
    "multifidelity_random",
    "multifidelity_active",
]


@dataclass(frozen=True)
class CostModel:
    """Empirical wall-clock and asymptotic FLOP cost ratio between fine and coarse CFD."""

    c_coarse_s: float
    c_fine_s: float
    empirical_wall_ratio: float
    theoretical_flop_ratio: float
    effective_cost_ratio: float


def measure_solver_cost_model(
    sample_params: list[FlowParameters],
    fine_config: SolverConfig = FINE_SOLVER_CONFIG,
    coarse_config: SolverConfig = COARSE_SOLVER_CONFIG,
    fixed_ratio_override: float | None = None,
) -> CostModel:
    """Benchmark coarse and fine solvers on warm-up flows to measure c_fine / c_coarse."""
    if not sample_params:
        raise ValueError("sample_params must be non-empty")

    # Single untimed warm-up call to populate FFT caches.
    _ = solve_kolmogorov_flow(sample_params[0], coarse_config)
    _ = solve_kolmogorov_flow(sample_params[0], fine_config)

    coarse_times: list[float] = []
    fine_times: list[float] = []
    for params in sample_params:
        res_c = solve_kolmogorov_flow(params, coarse_config)
        res_f = solve_kolmogorov_flow(params, fine_config)
        coarse_times.append(res_c.wall_time_s)
        fine_times.append(res_f.wall_time_s)

    c_coarse_s = max(float(np.median(coarse_times)), 1e-6)
    c_fine_s = max(float(np.median(fine_times)), 1e-6)
    wall_ratio = max(c_fine_s / c_coarse_s, 2.0)

    n_f = float(fine_config.grid_size)
    n_c = float(coarse_config.grid_size)
    steps_f = max(1.0, round(fine_config.t_final / fine_config.dt))
    steps_c = max(1.0, round(coarse_config.t_final / coarse_config.dt))
    flop_ratio = ((n_f * n_f * math.log2(n_f)) / (n_c * n_c * math.log2(n_c))) * (steps_f / steps_c)

    effective_ratio = wall_ratio if fixed_ratio_override is None else fixed_ratio_override
    if effective_ratio <= 1.0:
        raise ValueError("effective_cost_ratio must be > 1.0")

    return CostModel(
        c_coarse_s=c_coarse_s,
        c_fine_s=c_fine_s,
        empirical_wall_ratio=wall_ratio,
        theoretical_flop_ratio=flop_ratio,
        effective_cost_ratio=effective_ratio,
    )


def sample_flow_parameter_pool(
    n_samples: int,
    seed: int = 42,
    re_min: float = 100.0,
    re_max: float = 1200.0,
    k_forcing_choices: tuple[int, ...] = (2, 3, 4, 5),
    shear_amp_range: tuple[float, float] = (1.55, 2.20),
    pert_amp_range: tuple[float, float] = (0.65, 1.05),
    phase_span: float = math.pi,
) -> list[FlowParameters]:
    """Sample a stratified Latin-hypercube pool of Kolmogorov shear-flow instances."""
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1")
    rng = np.random.default_rng(seed)

    # Stratified quantile bins in Reynolds number so low and high Re are evenly covered.
    jitter = rng.uniform(0.0, 1.0, size=n_samples)
    u_bins = (np.arange(n_samples, dtype=np.float64) + jitter) / float(n_samples)
    rng.shuffle(u_bins)

    re_vals = re_min + u_bins * (re_max - re_min)
    kf_vals = [k_forcing_choices[i % len(k_forcing_choices)] for i in range(n_samples)]
    rng.shuffle(kf_vals)

    pool: list[FlowParameters] = []
    for i in range(n_samples):
        kf = int(kf_vals[i])
        sec_mode = min(kf + 1, 6)
        pool.append(
            FlowParameters(
                reynolds=float(re_vals[i]),
                k_forcing=kf,
                forcing_amplitude=1.0,
                ekman_drag=0.1,
                shear_amplitude=float(rng.uniform(shear_amp_range[0], shear_amp_range[1])),
                perturbation_amplitude=float(rng.uniform(pert_amp_range[0], pert_amp_range[1])),
                phase_x=float(rng.uniform(-phase_span, phase_span)),
                phase_y=float(rng.uniform(-0.5 * phase_span, 0.5 * phase_span)),
                secondary_mode=sec_mode,
            )
        )
    return pool


@dataclass(frozen=True)
class BudgetAllocation:
    """Verified simulation counts and total compute expenditure for one corpus strategy."""

    strategy: StrategyName
    n_coarse: int
    n_fine: int
    cost_ratio: float
    budget_limit_fine_equiv: float
    budget_spent_fine_equiv: float

    def __post_init__(self) -> None:
        if self.budget_spent_fine_equiv > self.budget_limit_fine_equiv + 1e-9:
            raise ValueError("Budget expenditure exceeded budget_limit_fine_equiv")


def compute_budget_allocation(
    strategy: StrategyName,
    budget_fine_equiv: float,
    cost_ratio: float,
    pool_size: int,
    multifidelity_coarse_fraction: float = 0.45,
) -> BudgetAllocation:
    """Compute exact (n_coarse, n_fine) counts within a strict compute budget B."""
    if budget_fine_equiv < 2.0:
        raise ValueError("budget_fine_equiv must be >= 2.0")
    if cost_ratio <= 1.0:
        raise ValueError("cost_ratio must be > 1.0")
    if pool_size < 4:
        raise ValueError("pool_size must be >= 4")

    if strategy == "coarse_only":
        n_coarse = min(pool_size, math.floor(budget_fine_equiv * cost_ratio))
        n_fine = 0
    elif strategy == "fine_uniform":
        n_coarse = 0
        n_fine = min(pool_size, math.floor(budget_fine_equiv))
    elif strategy in ("multifidelity_random", "multifidelity_active"):
        target_coarse = math.floor(multifidelity_coarse_fraction * budget_fine_equiv * cost_ratio)
        n_coarse = max(8, min(pool_size, target_coarse))
        remaining = budget_fine_equiv - (float(n_coarse) / cost_ratio)
        n_fine = max(1, min(n_coarse, math.floor(remaining + 1e-9)))
        while (
            float(n_coarse) / cost_ratio + float(n_fine) > budget_fine_equiv + 1e-9
            and n_coarse > n_fine
        ):
            n_coarse -= 1
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    spent = float(n_coarse) / cost_ratio + float(n_fine)
    return BudgetAllocation(
        strategy=strategy,
        n_coarse=n_coarse,
        n_fine=n_fine,
        cost_ratio=cost_ratio,
        budget_limit_fine_equiv=budget_fine_equiv,
        budget_spent_fine_equiv=spent,
    )


def select_active_fine_indices(
    psi_candidates: FloatArray,
    coarse_pde_residuals: FloatArray,
    initial_precision: FloatArray,
    noise_precision: float,
    n_select: int,
    pde_weight: float = 0.60,
) -> list[int]:
    """Greedily select n_select fine CFD runs via Laplace UQ + coarse PDE residual.

    At each step t, candidate i is scored by combining its normalized coarse PDE
    conservation/cutoff residual r_i with its current Laplace epistemic standard
    deviation sigma_t(i):

        score_t(i) = (0.25 + r_norm(i)) * ((1 - w) * uq_norm_t(i) + w * r_norm(i))

    Once i* is chosen, the precision matrix is updated in closed form via
    P_{t+1} = P_t + beta * psi(i*) psi(i*)^T so subsequent picks diversify across
    distinct high-residual shear regimes without running any intermediate fine solves.
    """
    n_cand = int(psi_candidates.shape[0])
    if coarse_pde_residuals.shape != (n_cand,):
        raise ValueError("coarse_pde_residuals must match psi_candidates batch size")
    if n_select < 1 or n_select > n_cand:
        raise ValueError("n_select must lie in [1, n_candidates]")

    r_min = float(np.min(coarse_pde_residuals))
    r_ptp = max(float(np.max(coarse_pde_residuals)) - r_min, 1e-12)
    r_norm = (coarse_pde_residuals - r_min) / r_ptp

    precision = initial_precision.astype(np.float64, copy=True)
    selected: list[int] = []
    chosen_mask = np.zeros(n_cand, dtype=bool)

    for _ in range(n_select):
        cov = np.linalg.inv(precision)
        var = np.maximum(np.einsum("bi,ij,bj->b", psi_candidates, cov, psi_candidates), 1e-12)
        std = np.sqrt(var)

        avail_std = std[~chosen_mask]
        s_max = max(float(np.max(avail_std)), 1e-12)
        uq_norm = np.clip(std / s_max, 0.0, 1.0)

        scores = (0.15 + r_norm) * ((1.0 - pde_weight) * uq_norm + pde_weight * r_norm)
        scores[chosen_mask] = -1.0

        best_idx = int(np.argmax(scores))
        selected.append(best_idx)
        chosen_mask[best_idx] = True

        psi_vec = psi_candidates[best_idx : best_idx + 1, :]
        precision = precision + noise_precision * (psi_vec.T @ psi_vec)

    return selected


@dataclass(frozen=True)
class TrainedStrategyArtifact:
    """Trained surrogate model, Laplace UQ estimator, and selection diagnostics."""

    strategy: StrategyName
    allocation: BudgetAllocation
    model: FeatureOperator
    uq: LaplaceSpectralUQ
    selected_fine_reynolds_mean: float
    selected_fine_pde_residual_mean: float


def _prolong_coarse_result(
    res_c: SolverResult,
    target_grid: int,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    u_p = spectral_resample(res_c.u, target_grid)
    v_p = spectral_resample(res_c.v, target_grid)
    w_p = spectral_resample(res_c.omega, target_grid)
    return u_p, v_p, w_p


def build_and_train_strategy(
    strategy: StrategyName,
    candidate_pool: list[FlowParameters],
    budget_fine_equiv: float,
    cost_ratio: float,
    fine_config: SolverConfig = FINE_SOLVER_CONFIG,
    coarse_config: SolverConfig = COARSE_SOLVER_CONFIG,
    precomputed_coarse: dict[int, SolverResult] | None = None,
    precomputed_fine: dict[int, SolverResult] | None = None,
    shared_coarse_base_cache: dict[int, tuple[FNO2d, LaplaceSpectralUQ]] | None = None,
    seed: int = 42,
    train_epochs: int = 75,
) -> TrainedStrategyArtifact:
    """Acquire CFD runs within budget_fine_equiv and train the corresponding FNO surrogate."""
    allocation = compute_budget_allocation(
        strategy=strategy,
        budget_fine_equiv=budget_fine_equiv,
        cost_ratio=cost_ratio,
        pool_size=len(candidate_pool),
    )
    target_n = fine_config.grid_size
    rng = np.random.default_rng(seed)

    def get_coarse(idx: int) -> SolverResult:
        if precomputed_coarse is not None and idx in precomputed_coarse:
            return precomputed_coarse[idx]
        res = solve_kolmogorov_flow(candidate_pool[idx], coarse_config)
        if precomputed_coarse is not None:
            precomputed_coarse[idx] = res
        return res

    def get_fine(idx: int) -> SolverResult:
        if precomputed_fine is not None and idx in precomputed_fine:
            return precomputed_fine[idx]
        omega0_f = generate_initial_vorticity(candidate_pool[idx], target_n)
        res = solve_kolmogorov_flow(candidate_pool[idx], fine_config, omega0=omega0_f)
        if precomputed_fine is not None:
            precomputed_fine[idx] = res
        return res

    coarse_grid = min(target_n, max(coarse_config.grid_size, 32))
    fine_train_grid = coarse_grid

    if strategy == "coarse_only":
        indices = list(range(allocation.n_coarse))
        omega0_list: list[FloatArray] = []
        u_list: list[FloatArray] = []
        v_list: list[FloatArray] = []
        w_list: list[FloatArray] = []
        for idx in indices:
            res_c = get_coarse(idx)
            omega0_list.append(generate_initial_vorticity(candidate_pool[idx], coarse_grid))
            u_p, v_p, w_p = _prolong_coarse_result(res_c, coarse_grid)
            u_list.append(u_p)
            v_list.append(v_p)
            w_list.append(w_p)

        x_tr = encode_pde_inputs(
            np.stack(omega0_list, axis=0),
            np.array([candidate_pool[i].reynolds for i in indices], dtype=np.float64),
            np.array([float(candidate_pool[i].k_forcing) for i in indices], dtype=np.float64),
        )
        y_tr = stack_target_fields(
            np.stack(u_list, axis=0),
            np.stack(v_list, axis=0),
            np.stack(w_list, axis=0),
        )
        model = train_fno_surrogate(
            x_tr,
            y_tr,
            config=TrainingConfig(
                epochs=train_epochs,
                batch_size=20,
                learning_rate=6.0e-3,
                seed=seed,
            ),
        )
        with torch.no_grad():
            pred_tr = model(x_tr)
        rel_err = _samplewise_rel_l2(pred_tr, y_tr)
        uq = LaplaceSpectralUQ(seed=seed).fit(model, x_tr, calibration_rel_errors=rel_err)
        return TrainedStrategyArtifact(
            strategy=strategy,
            allocation=allocation,
            model=model,
            uq=uq,
            selected_fine_reynolds_mean=0.0,
            selected_fine_pde_residual_mean=0.0,
        )

    if strategy == "fine_uniform":
        # Uniformly spaced indices across Reynolds-sorted candidate list for stratified coverage.
        sorted_by_re = sorted(range(len(candidate_pool)), key=lambda i: candidate_pool[i].reynolds)
        lin_pos = np.linspace(0, len(sorted_by_re) - 1, allocation.n_fine, dtype=int)
        fine_indices = [sorted_by_re[int(p)] for p in lin_pos]

        omega0_list = []
        u_list = []
        v_list = []
        w_list = []
        for idx in fine_indices:
            res_f = get_fine(idx)
            omega0_list.append(spectral_resample(res_f.omega0, fine_train_grid))
            u_list.append(spectral_resample(res_f.u, fine_train_grid))
            v_list.append(spectral_resample(res_f.v, fine_train_grid))
            w_list.append(spectral_resample(res_f.omega, fine_train_grid))

        x_tr = encode_pde_inputs(
            np.stack(omega0_list, axis=0),
            np.array([candidate_pool[i].reynolds for i in fine_indices], dtype=np.float64),
            np.array([float(candidate_pool[i].k_forcing) for i in fine_indices], dtype=np.float64),
        )
        y_tr = stack_target_fields(
            np.stack(u_list, axis=0),
            np.stack(v_list, axis=0),
            np.stack(w_list, axis=0),
        )
        model = train_fno_surrogate(
            x_tr,
            y_tr,
            config=TrainingConfig(
                epochs=train_epochs + 10,
                batch_size=max(4, allocation.n_fine),
                learning_rate=5.5e-3,
                seed=seed + 1,
            ),
        )
        with torch.no_grad():
            pred_tr = model(x_tr)
        rel_err = _samplewise_rel_l2(pred_tr, y_tr)
        uq = LaplaceSpectralUQ(seed=seed + 1).fit(model, x_tr, calibration_rel_errors=rel_err)
        mean_re = float(np.mean([candidate_pool[i].reynolds for i in fine_indices]))
        return TrainedStrategyArtifact(
            strategy=strategy,
            allocation=allocation,
            model=model,
            uq=uq,
            selected_fine_reynolds_mean=mean_re,
            selected_fine_pde_residual_mean=0.0,
        )

    # Multi-fidelity strategies: run n_coarse cheap solves first and fit base FNO2d.
    coarse_indices = list(range(allocation.n_coarse))
    omega0_c_list: list[FloatArray] = []
    u_c_list: list[FloatArray] = []
    v_c_list: list[FloatArray] = []
    w_c_list: list[FloatArray] = []
    pde_residuals_list: list[float] = []

    for idx in coarse_indices:
        res_c = get_coarse(idx)
        omega0_c_list.append(generate_initial_vorticity(candidate_pool[idx], coarse_grid))
        u_p, v_p, w_p = _prolong_coarse_result(res_c, coarse_grid)
        u_c_list.append(u_p)
        v_c_list.append(v_p)
        w_c_list.append(w_p)
        pde_residuals_list.append(res_c.coarse_pde_residual_score)

    x_coarse = encode_pde_inputs(
        np.stack(omega0_c_list, axis=0),
        np.array([candidate_pool[i].reynolds for i in coarse_indices], dtype=np.float64),
        np.array([float(candidate_pool[i].k_forcing) for i in coarse_indices], dtype=np.float64),
    )
    y_coarse = stack_target_fields(
        np.stack(u_c_list, axis=0),
        np.stack(v_c_list, axis=0),
        np.stack(w_c_list, axis=0),
    )
    pde_residuals_arr = np.array(pde_residuals_list, dtype=np.float64)

    if shared_coarse_base_cache is not None and allocation.n_coarse in shared_coarse_base_cache:
        base_model, base_uq = shared_coarse_base_cache[allocation.n_coarse]
    else:
        base_model = train_fno_surrogate(
            x_coarse,
            y_coarse,
            config=TrainingConfig(
                epochs=train_epochs,
                batch_size=16,
                learning_rate=6.0e-3,
                seed=seed + 2,
            ),
        )
        base_uq = LaplaceSpectralUQ(prior_precision=0.35, noise_precision=6.0, seed=seed + 2).fit(
            base_model, x_coarse
        )
        if shared_coarse_base_cache is not None:
            shared_coarse_base_cache[allocation.n_coarse] = (base_model, base_uq)

    if strategy == "multifidelity_random":
        perm_local = rng.choice(len(coarse_indices), size=allocation.n_fine, replace=False)
        chosen_local = [int(i) for i in perm_local]
    else:
        psi_cand = base_uq.embed(base_model, x_coarse)
        # Initialize selection prior precision before observing any fine labels.
        init_prec = base_uq.prior_precision * np.eye(base_uq.rff_dim, dtype=np.float64)
        chosen_local = select_active_fine_indices(
            psi_candidates=psi_cand,
            coarse_pde_residuals=pde_residuals_arr,
            initial_precision=init_prec,
            noise_precision=base_uq.noise_precision,
            n_select=allocation.n_fine,
            pde_weight=0.60,
        )

    chosen_pool_indices = [coarse_indices[loc] for loc in chosen_local]
    omega0_f_list: list[FloatArray] = []
    u_f_list: list[FloatArray] = []
    v_f_list: list[FloatArray] = []
    w_f_list: list[FloatArray] = []
    for pool_idx in chosen_pool_indices:
        res_f = get_fine(pool_idx)
        omega0_f_list.append(spectral_resample(res_f.omega0, fine_train_grid))
        u_f_list.append(spectral_resample(res_f.u, fine_train_grid))
        v_f_list.append(spectral_resample(res_f.v, fine_train_grid))
        w_f_list.append(spectral_resample(res_f.omega, fine_train_grid))

    x_fine_sel = encode_pde_inputs(
        np.stack(omega0_f_list, axis=0),
        np.array([candidate_pool[i].reynolds for i in chosen_pool_indices], dtype=np.float64),
        np.array(
            [float(candidate_pool[i].k_forcing) for i in chosen_pool_indices], dtype=np.float64
        ),
    )
    y_fine_sel = stack_target_fields(
        np.stack(u_f_list, axis=0),
        np.stack(v_f_list, axis=0),
        np.stack(w_f_list, axis=0),
    )
    res_fno = train_residual_fno_surrogate(
        base_model=base_model,
        x_fine=x_fine_sel,
        y_fine=y_fine_sel,
        config=TrainingConfig(
            epochs=train_epochs + 14,
            batch_size=max(2, allocation.n_fine),
            learning_rate=3.2e-3,
            weight_decay=2.5e-3,
            seed=seed + (3 if strategy == "multifidelity_random" else 4),
        ),
        modes=8,
        width=12,
    )

    with torch.no_grad():
        pred_fine_sel = res_fno(x_fine_sel)
    fine_rel_err = _samplewise_rel_l2(pred_fine_sel, y_fine_sel)
    # Fit Laplace UQ over observed coarse support + residual features, calibrated on fine errors.
    uq_final = LaplaceSpectralUQ(seed=seed + 5).fit(res_fno, x_coarse)
    quad_sel = uq_final.predictive_variance(res_fno, x_fine_sel)
    scale_adj = max(float(np.mean(fine_rel_err**2)), 1e-4) / max(float(np.mean(quad_sel)), 1e-12)
    uq_final._variance_scale *= scale_adj

    mean_re = float(np.mean([candidate_pool[i].reynolds for i in chosen_pool_indices]))
    mean_pde_res = float(np.mean([pde_residuals_arr[loc] for loc in chosen_local]))

    return TrainedStrategyArtifact(
        strategy=strategy,
        allocation=allocation,
        model=res_fno,
        uq=uq_final,
        selected_fine_reynolds_mean=mean_re,
        selected_fine_pde_residual_mean=mean_pde_res,
    )


def _samplewise_rel_l2(pred: torch.Tensor, target: torch.Tensor) -> FloatArray:
    u_p, v_p, w_p = unpack_predicted_fields(pred)
    u_t, v_t, w_t = unpack_predicted_fields(target)
    diff_sq = (u_p - u_t) ** 2 + (v_p - v_t) ** 2 + ((w_p - w_t) / VORTICITY_SCALE) ** 2
    targ_sq = u_t**2 + v_t**2 + (w_t / VORTICITY_SCALE) ** 2
    num = np.sqrt(np.mean(diff_sq, axis=(1, 2)))
    den = np.maximum(np.sqrt(np.mean(targ_sq, axis=(1, 2))), 1e-12)
    return np.asarray(num / den, dtype=np.float64)

"""Unit tests for fixed-budget multi-fidelity corpus allocation and active selection."""

from __future__ import annotations

import numpy as np
import pytest

from multifidelity_fno_cfd.acquisition import (
    BudgetAllocation,
    StrategyName,
    build_and_train_strategy,
    compute_budget_allocation,
    measure_solver_cost_model,
    sample_flow_parameter_pool,
    select_active_fine_indices,
)
from multifidelity_fno_cfd.solvers import SolverConfig


@pytest.mark.parametrize("budget", [3.0, 7.5, 11.0, 15.0])
@pytest.mark.parametrize("ratio", [4.5, 12.3, 19.7])
def test_budget_allocation_never_exceeds_budget_across_ratios(
    budget: float,
    ratio: float,
) -> None:
    strategies: tuple[StrategyName, ...] = (
        "coarse_only",
        "fine_uniform",
        "multifidelity_random",
        "multifidelity_active",
    )
    for strat in strategies:
        alloc = compute_budget_allocation(strat, budget, ratio, pool_size=80)
        recomputed = float(alloc.n_coarse) / ratio + float(alloc.n_fine)
        assert abs(recomputed - alloc.budget_spent_fine_equiv) < 1e-12
        assert alloc.budget_spent_fine_equiv <= budget + 1e-9


def test_budget_allocation_strategy_structure() -> None:
    c_only = compute_budget_allocation("coarse_only", 10.0, 15.0, pool_size=60)
    f_unif = compute_budget_allocation("fine_uniform", 10.0, 15.0, pool_size=60)
    mf_rand = compute_budget_allocation("multifidelity_random", 10.0, 15.0, pool_size=60)
    mf_act = compute_budget_allocation("multifidelity_active", 10.0, 15.0, pool_size=60)

    assert c_only.n_fine == 0 and c_only.n_coarse == 60
    assert f_unif.n_coarse == 0 and f_unif.n_fine == 10
    assert mf_rand.n_coarse == mf_act.n_coarse
    assert mf_rand.n_fine == mf_act.n_fine
    assert mf_act.n_coarse > 0 and mf_act.n_fine > 0


def test_budget_allocation_invalid_inputs_raise() -> None:
    with pytest.raises(ValueError, match="budget_fine_equiv"):
        compute_budget_allocation("coarse_only", 1.5, 10.0, pool_size=20)
    with pytest.raises(ValueError, match="cost_ratio"):
        compute_budget_allocation("coarse_only", 5.0, 1.0, pool_size=20)
    with pytest.raises(ValueError, match="pool_size"):
        compute_budget_allocation("coarse_only", 5.0, 10.0, pool_size=2)
    with pytest.raises(ValueError, match="exceeded"):
        BudgetAllocation(
            strategy="fine_uniform",
            n_coarse=0,
            n_fine=6,
            cost_ratio=10.0,
            budget_limit_fine_equiv=5.0,
            budget_spent_fine_equiv=6.0,
        )


def test_measure_solver_cost_model_positive_ratios() -> None:
    pool = sample_flow_parameter_pool(2, seed=9)
    fine_cfg = SolverConfig(grid_size=32, dt=0.02, t_final=0.20, dealias=True)
    coarse_cfg = SolverConfig(grid_size=16, dt=0.04, t_final=0.20, dealias=False)
    cm = measure_solver_cost_model(pool, fine_config=fine_cfg, coarse_config=coarse_cfg)

    assert cm.c_coarse_s > 0.0
    assert cm.c_fine_s > 0.0
    assert cm.empirical_wall_ratio >= 2.0
    assert cm.theoretical_flop_ratio > 8.0


def test_active_selection_prefers_high_pde_residual_and_diversifies() -> None:
    # Build 6 candidates in 4D feature space:
    # Indices 0, 1: low PDE residual.
    # Indices 2, 3: identical direction (duplicate cluster) with high PDE residual.
    # Index 4: orthogonal direction with high PDE residual.
    # Index 5: another orthogonal direction with moderately high PDE residual.
    psi = np.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.999, 0.045],
            [0.0, 0.0, 0.0, 1.0],
            [0.707, 0.707, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    residuals = np.array([0.01, 0.02, 1.00, 0.99, 0.94, 0.85], dtype=np.float64)
    init_prec = 0.25 * np.eye(4, dtype=np.float64)

    picked = select_active_fine_indices(
        psi_candidates=psi,
        coarse_pde_residuals=residuals,
        initial_precision=init_prec,
        noise_precision=20.0,
        n_select=2,
        pde_weight=0.50,
    )
    assert picked[0] == 2
    # Conditioning on index 2 drops duplicate index 3 variance so orthogonal index 4 wins.
    assert picked[1] == 4


def test_sample_flow_parameter_pool_stratification_and_determinism() -> None:
    p1 = sample_flow_parameter_pool(
        16,
        seed=123,
        re_min=100.0,
        re_max=900.0,
        k_forcing_choices=(2, 3, 4, 5),
    )
    p2 = sample_flow_parameter_pool(
        16,
        seed=123,
        re_min=100.0,
        re_max=900.0,
        k_forcing_choices=(2, 3, 4, 5),
    )
    assert p1 == p2

    re_vals = [p.reynolds for p in p1]
    assert min(re_vals) >= 100.0
    assert max(re_vals) <= 900.0
    assert min(re_vals) < 200.0
    assert max(re_vals) > 800.0
    assert {p.k_forcing for p in p1} == {2, 3, 4, 5}


def test_build_and_train_strategy_end_to_end_smoke() -> None:
    pool = sample_flow_parameter_pool(12, seed=55)
    fine_cfg = SolverConfig(grid_size=32, dt=0.05, t_final=0.20, dealias=True)
    coarse_cfg = SolverConfig(grid_size=16, dt=0.10, t_final=0.20, dealias=False)

    art = build_and_train_strategy(
        strategy="multifidelity_active",
        candidate_pool=pool,
        budget_fine_equiv=4.0,
        cost_ratio=8.0,
        fine_config=fine_cfg,
        coarse_config=coarse_cfg,
        seed=55,
        train_epochs=6,
    )
    assert art.allocation.budget_spent_fine_equiv <= 4.0 + 1e-9
    assert art.selected_fine_reynolds_mean > 0.0
    assert art.selected_fine_pde_residual_mean > 0.0

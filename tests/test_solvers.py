"""Unit and numerical verification tests for 2D pseudo-spectral Kolmogorov solvers."""

from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.typing import NDArray

from multifidelity_fno_cfd.solvers import (
    COARSE_SOLVER_CONFIG,
    FINE_SOLVER_CONFIG,
    FlowParameters,
    SolverConfig,
    generate_initial_vorticity,
    get_spectral_grid,
    solve_kolmogorov_flow,
    spectral_curl,
    spectral_divergence,
    spectral_gradient,
    spectral_resample,
    vorticity_to_velocity,
)


def test_flow_parameters_validation() -> None:
    with pytest.raises(ValueError, match="reynolds"):
        FlowParameters(reynolds=0.0)
    with pytest.raises(ValueError, match="k_forcing"):
        FlowParameters(reynolds=200.0, k_forcing=0)
    with pytest.raises(ValueError, match="ekman_drag"):
        FlowParameters(reynolds=200.0, ekman_drag=-0.1)
    with pytest.raises(ValueError, match="secondary_mode"):
        FlowParameters(reynolds=200.0, secondary_mode=0)


def test_solver_config_validation() -> None:
    with pytest.raises(ValueError, match="grid_size"):
        SolverConfig(grid_size=15, dt=0.01)
    with pytest.raises(ValueError, match="grid_size"):
        SolverConfig(grid_size=6, dt=0.01)
    with pytest.raises(ValueError, match="dt"):
        SolverConfig(grid_size=16, dt=0.0)
    with pytest.raises(ValueError, match="t_final"):
        SolverConfig(grid_size=16, dt=0.01, t_final=-1.0)


def test_spectral_gradient_machine_accuracy() -> None:
    grid = get_spectral_grid(32)
    x, y = grid.x, grid.y
    field = np.sin(2.0 * x) * np.cos(3.0 * y) + 0.5 * np.cos(4.0 * x - y)
    expected_dx = 2.0 * np.cos(2.0 * x) * np.cos(3.0 * y) - 2.0 * np.sin(4.0 * x - y)
    expected_dy = -3.0 * np.sin(2.0 * x) * np.sin(3.0 * y) + 0.5 * np.sin(4.0 * x - y)

    df_dx, df_dy = spectral_gradient(field)
    assert float(np.max(np.abs(df_dx - expected_dx))) < 1e-13
    assert float(np.max(np.abs(df_dy - expected_dy))) < 1e-13


@pytest.mark.parametrize("grid_size", [16, 32, 64])
def test_vorticity_to_velocity_divergence_free_invariant(grid_size: int) -> None:
    params = FlowParameters(reynolds=450.0, k_forcing=4, phase_x=0.7, phase_y=1.2)
    omega = generate_initial_vorticity(params, grid_size)
    u, v, psi = vorticity_to_velocity(omega)

    div = spectral_divergence(u, v)
    div_l2 = float(np.sqrt(np.mean(div * div)))
    div_linf = float(np.max(np.abs(div)))

    assert div_l2 < 1e-12
    assert div_linf < 1e-12
    assert abs(float(np.mean(psi))) < 1e-14


def test_vorticity_to_velocity_curl_recovery() -> None:
    params = FlowParameters(reynolds=300.0, k_forcing=3, phase_x=0.3, phase_y=0.9)
    omega = generate_initial_vorticity(params, 32)
    u, v, _ = vorticity_to_velocity(omega)
    omega_rec = spectral_curl(u, v)
    assert float(np.max(np.abs(omega_rec - omega))) < 1e-12


def test_spectral_resample_exact_roundtrip_on_bandlimited_field() -> None:
    g16 = get_spectral_grid(16)
    g64 = get_spectral_grid(64)

    def eval_trig(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
        val = np.sin(2.0 * x + 0.4) * np.cos(3.0 * y - 0.2) - 0.6 * np.cos(x - 4.0 * y)
        return np.asarray(val, dtype=np.float64)

    f16 = eval_trig(g16.x, g16.y).astype(np.float64)
    f64_exact = eval_trig(g64.x, g64.y).astype(np.float64)

    f64_prolonged = spectral_resample(f16, 64)
    f16_restricted = spectral_resample(f64_prolonged, 16)

    assert float(np.max(np.abs(f64_prolonged - f64_exact))) < 1e-13
    assert float(np.max(np.abs(f16_restricted - f16))) < 1e-13


def test_rk4_fourth_order_temporal_convergence() -> None:
    params = FlowParameters(reynolds=250.0, k_forcing=3, phase_x=0.5, phase_y=0.8)
    t_end = 0.20
    ref_cfg = SolverConfig(grid_size=32, dt=0.0025, t_final=t_end, dealias=True)
    ref = solve_kolmogorov_flow(params, ref_cfg)

    dts = [0.04, 0.02, 0.01]
    errors: list[float] = []
    for dt in dts:
        res = solve_kolmogorov_flow(
            params,
            SolverConfig(grid_size=32, dt=dt, t_final=t_end, dealias=True),
            omega0=ref.omega0,
        )
        l2_err = float(np.sqrt(np.mean((res.omega - ref.omega) ** 2)))
        errors.append(l2_err)

    order_1 = math.log2(errors[0] / errors[1])
    order_2 = math.log2(errors[1] / errors[2])
    assert order_1 > 3.7
    assert order_2 > 3.7


def test_analytic_taylor_green_eigenmode_decay() -> None:
    # Single eigenmode sin(2x)*sin(2y) has vanishing nonlinear advection [psi, Lap(psi)] = 0.
    re = 200.0
    alpha = 0.15
    t_end = 0.40
    params = FlowParameters(reynolds=re, k_forcing=2, forcing_amplitude=0.0, ekman_drag=alpha)
    cfg = SolverConfig(grid_size=32, dt=0.01, t_final=t_end, dealias=True)

    grid = get_spectral_grid(32)
    omega0 = (np.sin(2.0 * grid.x) * np.sin(2.0 * grid.y)).astype(np.float64)
    res = solve_kolmogorov_flow(params, cfg, omega0=omega0)

    decay = math.exp(-((8.0 / re) + alpha) * t_end)
    expected = omega0 * decay
    assert float(np.max(np.abs(res.omega - expected))) < 1e-8


def test_fine_solver_divergence_and_energy_conservation() -> None:
    params = FlowParameters(reynolds=600.0, k_forcing=4, phase_x=1.1, phase_y=0.4)
    res = solve_kolmogorov_flow(params, FINE_SOLVER_CONFIG)

    assert res.divergence_l2 < 1e-12
    assert res.divergence_linf < 1e-12
    assert res.energy_balance_residual < 1e-4
    assert res.enstrophy_balance_residual < 1e-3


def test_high_re_increases_coarse_discretization_error_and_pde_residual() -> None:
    low_re_params = FlowParameters(
        reynolds=110.0,
        k_forcing=2,
        shear_amplitude=1.3,
        perturbation_amplitude=0.5,
        phase_x=0.4,
        phase_y=0.7,
    )
    high_re_params = FlowParameters(
        reynolds=1150.0,
        k_forcing=5,
        shear_amplitude=1.9,
        perturbation_amplitude=0.9,
        phase_x=0.4,
        phase_y=0.7,
    )

    low_f = solve_kolmogorov_flow(low_re_params, FINE_SOLVER_CONFIG)
    low_c = solve_kolmogorov_flow(low_re_params, COARSE_SOLVER_CONFIG)
    low_w_c = spectral_resample(low_c.omega, FINE_SOLVER_CONFIG.grid_size)
    low_err = float(
        np.linalg.norm(low_w_c - low_f.omega) / max(float(np.linalg.norm(low_f.omega)), 1e-12)
    )

    high_f = solve_kolmogorov_flow(high_re_params, FINE_SOLVER_CONFIG)
    high_c = solve_kolmogorov_flow(high_re_params, COARSE_SOLVER_CONFIG)
    high_w_c = spectral_resample(high_c.omega, FINE_SOLVER_CONFIG.grid_size)
    high_err = float(
        np.linalg.norm(high_w_c - high_f.omega) / max(float(np.linalg.norm(high_f.omega)), 1e-12)
    )

    assert high_err > 2.0 * low_err
    assert high_c.coarse_pde_residual_score > low_c.coarse_pde_residual_score


def test_generate_initial_vorticity_zero_mean_and_grid_consistency() -> None:
    params = FlowParameters(reynolds=500.0, k_forcing=4, secondary_mode=3, phase_x=0.9, phase_y=1.7)
    w16 = generate_initial_vorticity(params, 16)
    w64 = generate_initial_vorticity(params, 64)
    w16_to_64 = spectral_resample(w16, 64)

    assert abs(float(np.mean(w16))) < 1e-14
    assert abs(float(np.mean(w64))) < 1e-14
    assert float(np.max(np.abs(w16_to_64 - w64))) < 1e-13

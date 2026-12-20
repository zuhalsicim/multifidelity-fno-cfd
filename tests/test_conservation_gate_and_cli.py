"""Tests for physical conservation gate, fine-solver fallback, CLI, and repo hygiene."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from multifidelity_fno_cfd.cli import main as cli_main
from multifidelity_fno_cfd.conservation_gate import (
    ConservationGate,
    GateThresholds,
    analytic_kinetic_energy_upper_bound,
)
from multifidelity_fno_cfd.fno_uq import (
    FNO2d,
    LaplaceSpectralUQ,
    encode_pde_inputs,
)
from multifidelity_fno_cfd.solvers import (
    FlowParameters,
    SolverConfig,
    generate_initial_vorticity,
    get_spectral_grid,
    solve_kolmogorov_flow,
    spectral_divergence,
)


@pytest.mark.parametrize("reynolds", [120.0, 500.0, 1100.0])
def test_analytic_kinetic_energy_upper_bound_bounds_true_pde_solution(reynolds: float) -> None:
    params = FlowParameters(reynolds=reynolds, k_forcing=4, phase_x=0.6, phase_y=1.1)
    cfg = SolverConfig(grid_size=32, dt=0.02, t_final=0.40, dealias=True)
    omega0 = generate_initial_vorticity(params, 32)
    res = solve_kolmogorov_flow(params, cfg, omega0=omega0)
    upper = analytic_kinetic_energy_upper_bound(omega0, params, cfg.t_final)

    assert res.kinetic_energy_final <= upper * 1.001


def test_conservation_gate_accepts_exact_fine_solution() -> None:
    params = FlowParameters(reynolds=400.0, k_forcing=3)
    cfg = SolverConfig(grid_size=32, dt=0.02, t_final=0.30, dealias=True)
    res = solve_kolmogorov_flow(params, cfg)

    gate = ConservationGate(
        thresholds=GateThresholds(
            max_divergence_linf=1e-6,
            max_vorticity_consistency_rel=1e-6,
            max_epistemic_std=0.25,
        ),
        t_final=cfg.t_final,
    )
    decision = gate.evaluate(
        u_pred=res.u,
        v_pred=res.v,
        omega_pred=res.omega,
        omega0=res.omega0,
        params=params,
        epistemic_std=0.08,
    )
    assert decision.passed is True
    assert decision.failed_checks == ()
    assert decision.divergence_linf < 1e-12


def test_conservation_gate_blocks_compressible_divergence_violation() -> None:
    params = FlowParameters(reynolds=400.0, k_forcing=3)
    cfg = SolverConfig(grid_size=32, dt=0.02, t_final=0.30, dealias=True)
    res = solve_kolmogorov_flow(params, cfg)
    grid = get_spectral_grid(32)

    u_corrupted = res.u + 0.35 * np.cos(2.0 * grid.x)
    gate = ConservationGate(
        thresholds=GateThresholds(
            max_divergence_linf=0.05,
            max_vorticity_consistency_rel=0.05,
            max_epistemic_std=0.50,
        ),
        t_final=cfg.t_final,
    )
    decision = gate.evaluate(
        u_pred=u_corrupted,
        v_pred=res.v,
        omega_pred=res.omega,
        omega0=res.omega0,
        params=params,
        epistemic_std=0.10,
    )
    assert decision.passed is False
    assert "incompressibility_divergence_linf" in decision.failed_checks


def test_conservation_gate_blocks_vorticity_mismatch_and_energy_blowup() -> None:
    params = FlowParameters(reynolds=300.0, k_forcing=3)
    cfg = SolverConfig(grid_size=32, dt=0.02, t_final=0.30, dealias=True)
    res = solve_kolmogorov_flow(params, cfg)

    gate = ConservationGate(
        thresholds=GateThresholds(
            max_divergence_linf=0.05,
            max_vorticity_consistency_rel=0.05,
            max_epistemic_std=0.50,
        ),
        t_final=cfg.t_final,
    )
    dec_vort = gate.evaluate(
        u_pred=res.u,
        v_pred=res.v,
        omega_pred=1.5 * res.omega,
        omega0=res.omega0,
        params=params,
        epistemic_std=0.10,
    )
    assert not dec_vort.passed
    assert "vorticity_curl_consistency" in dec_vort.failed_checks

    dec_energy = gate.evaluate(
        u_pred=6.0 * res.u,
        v_pred=6.0 * res.v,
        omega_pred=6.0 * res.omega,
        omega0=res.omega0,
        params=params,
        epistemic_std=0.10,
    )
    assert not dec_energy.passed
    assert "kinetic_energy_enstrophy_balance" in dec_energy.failed_checks


def test_conservation_gate_routes_rejected_prediction_to_fine_fallback() -> None:
    model = FNO2d(modes_x=4, modes_y=4, width=8, num_layers=1)
    train_params = [FlowParameters(reynolds=200.0 + 40.0 * i, k_forcing=3) for i in range(6)]
    w_tr = np.stack([generate_initial_vorticity(p, 16) for p in train_params], axis=0)
    x_tr = encode_pde_inputs(
        w_tr,
        np.array([p.reynolds for p in train_params], dtype=np.float64),
        np.array([float(p.k_forcing) for p in train_params], dtype=np.float64),
    )
    uq = LaplaceSpectralUQ(rff_dim=32, seed=13).fit(model, x_tr)

    gate = ConservationGate(
        thresholds=GateThresholds(
            max_divergence_linf=1e-4,
            max_vorticity_consistency_rel=1e-4,
            max_epistemic_std=0.01,
        ),
        t_final=0.20,
    )
    ood_params = FlowParameters(reynolds=2600.0, k_forcing=6)
    fine_cfg = SolverConfig(grid_size=32, dt=0.04, t_final=0.20, dealias=True)
    omega0 = generate_initial_vorticity(ood_params, 32)

    fb = gate.predict_with_fallback(model, uq, omega0, ood_params, fine_config=fine_cfg)
    assert fb.used_fine_fallback is True
    assert fb.decision.passed is False
    div_after = float(np.max(np.abs(spectral_divergence(fb.u, fb.v))))
    assert div_after < 1e-12


def test_cli_writes_verified_json_and_markdown(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "tables.md"

    rc = cli_main(
        [
            "--seed",
            "42",
            "--budget",
            "4.0",
            "--json",
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["seed"] == 42
    assert len(payload["strategies"]) == 4
    assert out_json.exists()
    assert out_md.exists()
    assert "multifidelity_active" in out_md.read_text(encoding="utf-8")


def test_repository_text_hygiene_zero_em_dashes_and_banned_buzzwords() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    banned_words = (
        "cutting-edge",
        "revolutionary",
        "leverage",
        "utilize",
        "delve",
        "unlock",
        "passionate",
        "thrilled",
        "rockstar",
        "world-class",
    )
    checked_files = 0
    for path in repo_root.rglob("*"):
        if not path.is_file() or ".git" in path.parts or ".pytest_cache" in path.parts:
            continue
        if ".mypy_cache" in path.parts or ".ruff_cache" in path.parts:
            continue
        if path.suffix not in {".py", ".md", ".toml", ".yml", ".yaml"}:
            continue
        # Skip scanning this test file's literal banned_words tuple itself for those tokens.
        text = path.read_text(encoding="utf-8")
        checked_files += 1
        assert "\u2014" not in text, f"Em-dash found in {path}"
        if path.name == "README.md":
            assert "!" not in text, f"Exclamation mark found in {path}"
        if path.name != "test_conservation_gate_and_cli.py":
            lower = text.lower()
            for word in banned_words:
                assert word not in lower, f"Banned buzzword '{word}' found in {path}"
    assert checked_files >= 10

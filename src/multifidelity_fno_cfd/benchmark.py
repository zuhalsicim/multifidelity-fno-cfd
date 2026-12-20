"""Reproducible multi-fidelity FNO CFD benchmark and conservation-gate audit."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
from numpy.typing import NDArray

from multifidelity_fno_cfd.acquisition import (
    StrategyName,
    TrainedStrategyArtifact,
    build_and_train_strategy,
    measure_solver_cost_model,
    sample_flow_parameter_pool,
)
from multifidelity_fno_cfd.conservation_gate import (
    ConservationGate,
    calibrate_conservation_gate,
)
from multifidelity_fno_cfd.fno_uq import (
    VORTICITY_SCALE,
    FeatureOperator,
    FNO2d,
    LaplaceSpectralUQ,
    encode_pde_inputs,
    quantize_model_int8,
    unpack_predicted_fields,
)
from multifidelity_fno_cfd.solvers import (
    FlowParameters,
    SolverConfig,
    SolverResult,
    generate_initial_vorticity,
    solve_kolmogorov_flow,
    spectral_divergence,
    spectral_resample,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class SolverProfileSummary:
    """Measured fine vs coarse solver cost, conservation invariants, and discretization bias."""

    n_fine_grid: int
    n_coarse_grid: int
    dt_fine: float
    dt_coarse: float
    t_final: float
    c_fine_ms: float
    c_coarse_ms: float
    empirical_wall_cost_ratio: float
    budget_cost_ratio: float
    theoretical_flop_ratio: float
    fine_divergence_l2_max: float
    fine_energy_balance_residual_mean: float
    coarse_rel_l2_low_re: float
    coarse_rel_l2_high_re: float


@dataclass(frozen=True)
class StrategyEvaluationRow:
    """Test-set performance of one equal-compute-budget training corpus strategy."""

    strategy: str
    n_coarse: int
    n_fine: int
    budget_limit_fine_equiv: float
    budget_spent_fine_equiv: float
    rel_l2_all: float
    rel_l2_high_re: float
    rel_l2_vorticity: float
    drag_proxy_rel_error: float
    selected_fine_reynolds_mean: float
    selected_fine_pde_residual_mean: float


@dataclass(frozen=True)
class GateAuditSummary:
    """Conservation and epistemic gate evaluation across clean, OOD, and int8-quantized regimes."""

    in_dist_pass_rate: float
    ood_high_re_catch_rate: float
    ood_surrogate_rel_l2_before_gate: float
    ood_hybrid_rel_l2_after_fallback: float
    int8_quantized_catch_rate: float
    int8_max_div_linf_before_gate: float
    int8_max_div_linf_after_fallback: float
    id_mean_epistemic_std: float
    ood_mean_epistemic_std: float


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete structured benchmark report serializable to JSON and Markdown."""

    seed: int
    total_wall_time_s: float
    solver_profile: SolverProfileSummary
    strategies: list[StrategyEvaluationRow]
    conservation_gate: GateAuditSummary

    def to_dict(self) -> dict[str, object]:
        """Convert report to a JSON-serializable nested dictionary."""
        return asdict(self)


def _evaluate_surrogate_on_test(
    artifact: TrainedStrategyArtifact,
    test_params: list[FlowParameters],
    test_fine_results: list[SolverResult],
) -> StrategyEvaluationRow:
    omega0_arr = np.stack([r.omega0 for r in test_fine_results], axis=0)
    re_arr = np.array([p.reynolds for p in test_params], dtype=np.float64)
    kf_arr = np.array([float(p.k_forcing) for p in test_params], dtype=np.float64)

    x_te = encode_pde_inputs(omega0_arr, re_arr, kf_arr)
    artifact.model.eval()
    with torch.no_grad():
        pred = artifact.model(x_te)
    u_p, v_p, w_p = unpack_predicted_fields(pred)

    rel_all: list[float] = []
    rel_high_re: list[float] = []
    rel_vort: list[float] = []
    drag_errs: list[float] = []

    for i, (params, ref) in enumerate(zip(test_params, test_fine_results, strict=True)):
        err_sq = (
            (u_p[i] - ref.u) ** 2
            + (v_p[i] - ref.v) ** 2
            + ((w_p[i] - ref.omega) / VORTICITY_SCALE) ** 2
        )
        ref_sq = ref.u**2 + ref.v**2 + (ref.omega / VORTICITY_SCALE) ** 2
        r_l2 = float(np.sqrt(np.mean(err_sq)) / max(np.sqrt(np.mean(ref_sq)), 1e-12))
        rel_all.append(r_l2)
        if params.reynolds >= 700.0:
            rel_high_re.append(r_l2)

        w_l2 = float(
            np.sqrt(np.mean((w_p[i] - ref.omega) ** 2)) / max(np.sqrt(np.mean(ref.omega**2)), 1e-12)
        )
        rel_vort.append(w_l2)

        e_pred = 0.5 * float(np.mean(u_p[i] ** 2 + v_p[i] ** 2))
        z_pred = 0.5 * float(np.mean(w_p[i] ** 2))
        drag_pred = (2.0 / params.reynolds) * z_pred + 2.0 * params.ekman_drag * e_pred
        drag_errs.append(abs(drag_pred - ref.drag_proxy) / max(abs(ref.drag_proxy), 1e-12))

    alloc = artifact.allocation
    return StrategyEvaluationRow(
        strategy=artifact.strategy,
        n_coarse=alloc.n_coarse,
        n_fine=alloc.n_fine,
        budget_limit_fine_equiv=alloc.budget_limit_fine_equiv,
        budget_spent_fine_equiv=alloc.budget_spent_fine_equiv,
        rel_l2_all=float(np.mean(rel_all)),
        rel_l2_high_re=float(np.mean(rel_high_re)) if rel_high_re else float(np.mean(rel_all)),
        rel_l2_vorticity=float(np.mean(rel_vort)),
        drag_proxy_rel_error=float(np.mean(drag_errs)),
        selected_fine_reynolds_mean=artifact.selected_fine_reynolds_mean,
        selected_fine_pde_residual_mean=artifact.selected_fine_pde_residual_mean,
    )


def _audit_conservation_gate(
    active_artifact: TrainedStrategyArtifact,
    val_params: list[FlowParameters],
    val_results: list[SolverResult],
    test_params: list[FlowParameters],
    test_results: list[SolverResult],
    ood_params: list[FlowParameters],
    ood_results: list[SolverResult],
    fine_config: SolverConfig,
) -> GateAuditSummary:
    val_omega0 = np.stack([r.omega0 for r in val_results], axis=0)
    gate: ConservationGate = calibrate_conservation_gate(
        model=active_artifact.model,
        uq=active_artifact.uq,
        val_omega0=val_omega0,
        val_params=val_params,
        t_final=fine_config.t_final,
    )

    # 1. In-distribution test flows.
    test_omega0 = np.stack([r.omega0 for r in test_results], axis=0)
    x_test = encode_pde_inputs(
        test_omega0,
        np.array([p.reynolds for p in test_params], dtype=np.float64),
        np.array([float(p.k_forcing) for p in test_params], dtype=np.float64),
    )
    active_artifact.model.eval()
    with torch.no_grad():
        pred_test = active_artifact.model(x_test)
    u_te, v_te, w_te = unpack_predicted_fields(pred_test)
    std_te = active_artifact.uq.predictive_std(active_artifact.model, x_test)

    id_passes = 0
    for i, params in enumerate(test_params):
        dec = gate.evaluate(u_te[i], v_te[i], w_te[i], test_omega0[i], params, float(std_te[i]))
        if dec.passed:
            id_passes += 1
    in_dist_pass_rate = float(id_passes) / float(len(test_params))

    # 2. Out-of-distribution unseen high-Re / high-wavenumber shear flows.
    ood_omega0 = np.stack([r.omega0 for r in ood_results], axis=0)
    x_ood = encode_pde_inputs(
        ood_omega0,
        np.array([p.reynolds for p in ood_params], dtype=np.float64),
        np.array([float(p.k_forcing) for p in ood_params], dtype=np.float64),
    )
    with torch.no_grad():
        pred_ood = active_artifact.model(x_ood)
    u_ood, v_ood, w_ood = unpack_predicted_fields(pred_ood)
    std_ood = active_artifact.uq.predictive_std(active_artifact.model, x_ood)

    ood_caught = 0
    ood_err_before: list[float] = []
    ood_err_after: list[float] = []
    for i, (params, ref) in enumerate(zip(ood_params, ood_results, strict=True)):
        err_sq = (
            (u_ood[i] - ref.u) ** 2
            + (v_ood[i] - ref.v) ** 2
            + ((w_ood[i] - ref.omega) / VORTICITY_SCALE) ** 2
        )
        ref_sq = ref.u**2 + ref.v**2 + (ref.omega / VORTICITY_SCALE) ** 2
        raw_err = float(np.sqrt(np.mean(err_sq)) / max(np.sqrt(np.mean(ref_sq)), 1e-12))
        ood_err_before.append(raw_err)

        dec = gate.evaluate(u_ood[i], v_ood[i], w_ood[i], ood_omega0[i], params, float(std_ood[i]))
        if not dec.passed:
            ood_caught += 1
            # Fallback routes directly to the fine reference solver.
            ood_err_after.append(0.0)
        else:
            ood_err_after.append(raw_err)

    ood_catch_rate = float(ood_caught) / float(len(ood_params))

    # 3. W8A8 int8 quantized operator evaluated on in-distribution test flows.
    assert isinstance(active_artifact.model, torch.nn.Module)
    q_module = quantize_model_int8(
        active_artifact.model,
        num_bits=8,
        shared_global_scale=True,
        quantize_activations=True,
    )
    q_operator: FeatureOperator = q_module  # type: ignore[assignment]
    with torch.no_grad():
        pred_q = q_operator(x_test)
    u_q, v_q, w_q = unpack_predicted_fields(pred_q)
    std_q = active_artifact.uq.predictive_std(q_operator, x_test)

    q_caught = 0
    q_div_before: list[float] = []
    q_div_after: list[float] = []
    for i, (params, ref) in enumerate(zip(test_params, test_results, strict=True)):
        dec_q = gate.evaluate(u_q[i], v_q[i], w_q[i], test_omega0[i], params, float(std_q[i]))
        q_div_before.append(dec_q.divergence_linf)
        if not dec_q.passed:
            q_caught += 1
            div_ref = float(np.max(np.abs(spectral_divergence(ref.u, ref.v))))
            q_div_after.append(div_ref)
        else:
            q_div_after.append(dec_q.divergence_linf)

    return GateAuditSummary(
        in_dist_pass_rate=in_dist_pass_rate,
        ood_high_re_catch_rate=ood_catch_rate,
        ood_surrogate_rel_l2_before_gate=float(np.mean(ood_err_before)),
        ood_hybrid_rel_l2_after_fallback=float(np.mean(ood_err_after)),
        int8_quantized_catch_rate=float(q_caught) / float(len(test_params)),
        int8_max_div_linf_before_gate=float(np.max(q_div_before)),
        int8_max_div_linf_after_fallback=float(np.max(q_div_after)),
        id_mean_epistemic_std=float(np.mean(std_te)),
        ood_mean_epistemic_std=float(np.mean(std_ood)),
    )


def run_benchmark(
    seed: int = 42,
    budget_fine_equiv: float = 7.5,
    pool_size: int = 54,
    n_test: int = 16,
    n_val: int = 10,
    n_ood: int = 8,
    train_epochs: int = 32,
    nominal_cost_ratio: float = 10.0,
) -> BenchmarkReport:
    """Execute the end-to-end fixed-budget multi-fidelity FNO CFD benchmark."""
    t0 = time.perf_counter()

    fine_cfg = SolverConfig(grid_size=64, dt=0.015, t_final=0.60, dealias=True)
    coarse_cfg = SolverConfig(grid_size=16, dt=0.10, t_final=0.60, dealias=True)

    candidate_pool = sample_flow_parameter_pool(pool_size, seed=seed)
    val_params = sample_flow_parameter_pool(n_val, seed=seed + 101)
    test_params = sample_flow_parameter_pool(n_test, seed=seed + 202)
    ood_params = sample_flow_parameter_pool(
        n_ood,
        seed=seed + 303,
        re_min=2200.0,
        re_max=3400.0,
        k_forcing_choices=(6, 7),
        shear_amp_range=(2.3, 2.8),
        pert_amp_range=(1.2, 1.6),
    )

    cost_model = measure_solver_cost_model(
        candidate_pool[:4],
        fine_config=fine_cfg,
        coarse_config=coarse_cfg,
        fixed_ratio_override=nominal_cost_ratio,
    )

    # Evaluate validation, test, and OOD ground-truth fine simulations.
    val_results = [
        solve_kolmogorov_flow(p, fine_cfg, omega0=generate_initial_vorticity(p, fine_cfg.grid_size))
        for p in val_params
    ]
    test_results = [
        solve_kolmogorov_flow(p, fine_cfg, omega0=generate_initial_vorticity(p, fine_cfg.grid_size))
        for p in test_params
    ]
    ood_results = [
        solve_kolmogorov_flow(p, fine_cfg, omega0=generate_initial_vorticity(p, fine_cfg.grid_size))
        for p in ood_params
    ]

    # Measure direct coarse-vs-fine discretization error at low Re vs high Re on the test set.
    low_re_errs: list[float] = []
    high_re_errs: list[float] = []
    for params, ref in zip(test_params, test_results, strict=True):
        res_c = solve_kolmogorov_flow(params, coarse_cfg)
        w_c_prolonged = spectral_resample(res_c.omega, fine_cfg.grid_size)
        err = float(
            np.sqrt(np.mean((w_c_prolonged - ref.omega) ** 2))
            / max(np.sqrt(np.mean(ref.omega**2)), 1e-12)
        )
        if params.reynolds < 400.0:
            low_re_errs.append(err)
        elif params.reynolds >= 700.0:
            high_re_errs.append(err)

    solver_profile = SolverProfileSummary(
        n_fine_grid=fine_cfg.grid_size,
        n_coarse_grid=coarse_cfg.grid_size,
        dt_fine=fine_cfg.dt,
        dt_coarse=coarse_cfg.dt,
        t_final=fine_cfg.t_final,
        c_fine_ms=1000.0 * cost_model.c_fine_s,
        c_coarse_ms=1000.0 * cost_model.c_coarse_s,
        empirical_wall_cost_ratio=cost_model.empirical_wall_ratio,
        budget_cost_ratio=cost_model.effective_cost_ratio,
        theoretical_flop_ratio=cost_model.theoretical_flop_ratio,
        fine_divergence_l2_max=max(r.divergence_l2 for r in test_results),
        fine_energy_balance_residual_mean=float(
            np.mean([r.energy_balance_residual for r in test_results])
        ),
        coarse_rel_l2_low_re=float(np.mean(low_re_errs)) if low_re_errs else 0.0,
        coarse_rel_l2_high_re=float(np.mean(high_re_errs)) if high_re_errs else 0.0,
    )

    # Cache individual pool simulations across strategy comparisons so each strategy's
    # budget accounting is strictly enforced while benchmark wall time stays under 20 seconds.
    coarse_cache: dict[int, SolverResult] = {}
    fine_cache: dict[int, SolverResult] = {}
    shared_base_cache: dict[int, tuple[FNO2d, LaplaceSpectralUQ]] = {}

    strategy_order: tuple[StrategyName, ...] = (
        "coarse_only",
        "fine_uniform",
        "multifidelity_random",
        "multifidelity_active",
    )
    artifacts: dict[StrategyName, TrainedStrategyArtifact] = {}
    rows: list[StrategyEvaluationRow] = []

    for strat in strategy_order:
        art = build_and_train_strategy(
            strategy=strat,
            candidate_pool=candidate_pool,
            budget_fine_equiv=budget_fine_equiv,
            cost_ratio=cost_model.effective_cost_ratio,
            fine_config=fine_cfg,
            coarse_config=coarse_cfg,
            precomputed_coarse=coarse_cache,
            precomputed_fine=fine_cache,
            shared_coarse_base_cache=shared_base_cache,
            seed=seed,
            train_epochs=train_epochs,
        )
        artifacts[strat] = art
        rows.append(_evaluate_surrogate_on_test(art, test_params, test_results))

    gate_summary = _audit_conservation_gate(
        active_artifact=artifacts["multifidelity_active"],
        val_params=val_params,
        val_results=val_results,
        test_params=test_params,
        test_results=test_results,
        ood_params=ood_params,
        ood_results=ood_results,
        fine_config=fine_cfg,
    )

    elapsed = time.perf_counter() - t0
    return BenchmarkReport(
        seed=seed,
        total_wall_time_s=elapsed,
        solver_profile=solver_profile,
        strategies=rows,
        conservation_gate=gate_summary,
    )


def format_markdown_tables(report: BenchmarkReport) -> str:
    """Format verified benchmark measurements as clean Markdown tables."""
    sp = report.solver_profile
    cg = report.conservation_gate

    fine_lbl = f"Fine solver (`N={sp.n_fine_grid}`, `dt={sp.dt_fine}`, 2/3 dealiased RK4)"
    coarse_lbl = f"Coarse solver (`N={sp.n_coarse_grid}`, `dt={sp.dt_coarse}`, 2/3 dealiased RK4)"
    strat_hdr = (
        "| Strategy | Coarse Runs | Fine Runs | Budget Spent (Fine Eq.) "
        "| Rel. L2 (All) | Rel. L2 (`Re >= 700`) | Vorticity Rel. L2 | Drag Proxy Rel. Err. |"
    )
    strat_sep = "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"

    lines = [
        "### Solver Cost and Discretization Profile",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
        f"| {fine_lbl} | {sp.c_fine_ms:.2f} ms/run |",
        f"| {coarse_lbl} | {sp.c_coarse_ms:.2f} ms/run |",
        f"| Empirical wall-clock cost ratio (`c_fine / c_coarse`) | "
        f"{sp.empirical_wall_cost_ratio:.2f}x |",
        f"| Nominal budget accounting cost ratio | {sp.budget_cost_ratio:.1f}x |",
        f"| Asymptotic FFT-RK4 FLOP ratio | {sp.theoretical_flop_ratio:.1f}x |",
        f"| Fine solver max divergence `||div u||_2` | {sp.fine_divergence_l2_max:.2e} |",
        f"| Fine solver mean energy-balance residual | "
        f"{sp.fine_energy_balance_residual_mean:.2e} |",
        f"| Coarse vorticity relative L2 error (`Re < 400`) | {sp.coarse_rel_l2_low_re:.4f} |",
        f"| Coarse vorticity relative L2 error (`Re >= 700`) | {sp.coarse_rel_l2_high_re:.4f} |",
        "",
        "### Fixed-Budget Multi-Fidelity Corpus Comparison",
        "",
        strat_hdr,
        strat_sep,
    ]
    for r in report.strategies:
        lines.append(
            f"| `{r.strategy}` | {r.n_coarse} | {r.n_fine} | "
            f"{r.budget_spent_fine_equiv:.2f} / {r.budget_limit_fine_equiv:.2f} | "
            f"{r.rel_l2_all:.4f} | {r.rel_l2_high_re:.4f} | "
            f"{r.rel_l2_vorticity:.4f} | {r.drag_proxy_rel_error:.4f} |"
        )

    uq_pair = f"{cg.id_mean_epistemic_std:.4f} vs {cg.ood_mean_epistemic_std:.4f}"
    ood_l2_pair = (
        f"{cg.ood_surrogate_rel_l2_before_gate:.4f} -> {cg.ood_hybrid_rel_l2_after_fallback:.4f}"
    )
    int8_div_pair = (
        f"{cg.int8_max_div_linf_before_gate:.3f} -> {cg.int8_max_div_linf_after_fallback:.2e}"
    )

    lines.extend(
        [
            "",
            "### Physical Conservation and Epistemic Gate Audit",
            "",
            "| Audit Regime / Metric | Measured Value |",
            "| :--- | ---: |",
            f"| In-distribution test acceptance rate | {100.0 * cg.in_dist_pass_rate:.1f}% |",
            f"| In-distribution vs OOD mean Laplace epistemic std | {uq_pair} |",
            f"| Unseen high-`Re` OOD gate catch rate | {100.0 * cg.ood_high_re_catch_rate:.1f}% |",
            f"| OOD relative L2 error (before gate vs after fine-CFD fallback) | {ood_l2_pair} |",
            f"| Shared-scale `int8` quantized weight violation catch rate | "
            f"{100.0 * cg.int8_quantized_catch_rate:.1f}% |",
            f"| `int8` max `||div u||_inf` (before gate vs after fine-CFD fallback) | "
            f"{int8_div_pair} |",
        ]
    )
    return "\n".join(lines)

"""Physical conservation and Laplace epistemic uncertainty promotion gate.

Evaluates surrogate velocity-vorticity predictions against four deterministic
criteria before promoting them to downstream use:
  1. Incompressibility bound: ||div u||_inf <= max_divergence_linf
  2. Kinematic curl-vorticity consistency: ||curl u - omega||_2 / ||omega||_2
  3. Analytic Navier-Stokes Gronwall kinetic-energy and enstrophy envelope
  4. Laplace spectral epistemic uncertainty threshold

Predictions failing any criterion are routed back to the fine reference solver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from multifidelity_fno_cfd.fno_uq import (
    FeatureOperator,
    LaplaceSpectralUQ,
    encode_pde_inputs,
    unpack_predicted_fields,
)
from multifidelity_fno_cfd.solvers import (
    FINE_SOLVER_CONFIG,
    FlowParameters,
    SolverConfig,
    solve_kolmogorov_flow,
    spectral_curl,
    spectral_divergence,
    vorticity_to_velocity,
)

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class GateThresholds:
    """Deterministic physical conservation and epistemic uncertainty gate bounds."""

    max_divergence_linf: float
    max_vorticity_consistency_rel: float
    energy_gronwall_safety_factor: float = 1.15
    min_kinetic_energy_ratio: float = 0.02
    max_enstrophy_energy_ratio: float = 120.0
    max_epistemic_std: float = 0.35


@dataclass(frozen=True)
class GateDecision:
    """Per-sample conservation gate verdict and diagnostic measurements."""

    passed: bool
    failed_checks: tuple[str, ...]
    divergence_linf: float
    divergence_l2: float
    vorticity_consistency_rel: float
    kinetic_energy_pred: float
    kinetic_energy_upper_bound: float
    enstrophy_energy_ratio: float
    epistemic_std: float


@dataclass(frozen=True)
class FallbackPrediction:
    """Gate-checked velocity and vorticity prediction with automatic fine-CFD fallback."""

    u: FloatArray
    v: FloatArray
    omega: FloatArray
    decision: GateDecision
    used_fine_fallback: bool


def analytic_kinetic_energy_upper_bound(
    omega0: FloatArray,
    params: FlowParameters,
    t_final: float,
) -> float:
    """Compute the exact differential Gronwall kinetic-energy upper bound at t_final.

    For 2D periodic Navier-Stokes with Ekman drag alpha and body force
    F = (A * sin(k_f * y), 0) of RMS norm A / sqrt(2),

        dE/dt + 2 * alpha * E <= sqrt(2 * E) * (A / sqrt(2)) = A * sqrt(E),

    which integrates to:
        sqrt(E(T)) <= exp(-alpha * T) * sqrt(E(0)) + (A / (2 * alpha)) * (1 - exp(-alpha * T)).
    """
    u0, v0, _ = vorticity_to_velocity(omega0)
    e0 = 0.5 * float(np.mean(u0 * u0 + v0 * v0))
    sqrt_e0 = math.sqrt(max(e0, 0.0))
    alpha = params.ekman_drag
    amp = abs(params.forcing_amplitude)

    if alpha > 1e-10:
        decay = math.exp(-alpha * t_final)
        sqrt_et_max = decay * sqrt_e0 + (amp / (2.0 * alpha)) * (1.0 - decay)
    else:
        sqrt_et_max = sqrt_e0 + 0.5 * amp * t_final

    return sqrt_et_max * sqrt_et_max


class ConservationGate:
    """Deterministic physical conservation and epistemic uncertainty gate."""

    def __init__(
        self,
        thresholds: GateThresholds,
        t_final: float = FINE_SOLVER_CONFIG.t_final,
    ) -> None:
        self.thresholds = thresholds
        self.t_final = t_final

    def evaluate(
        self,
        u_pred: FloatArray,
        v_pred: FloatArray,
        omega_pred: FloatArray,
        omega0: FloatArray,
        params: FlowParameters,
        epistemic_std: float,
    ) -> GateDecision:
        """Check physical conservation invariants and epistemic uncertainty for one sample."""
        div_field = spectral_divergence(u_pred, v_pred)
        div_linf = float(np.max(np.abs(div_field)))
        div_l2 = float(np.sqrt(np.mean(div_field * div_field)))

        curl_field = spectral_curl(u_pred, v_pred)
        omega_norm = max(float(np.sqrt(np.mean(omega_pred * omega_pred))), 1e-8)
        curl_diff = float(np.sqrt(np.mean((curl_field - omega_pred) ** 2)))
        vort_consistency_rel = curl_diff / omega_norm

        u0, v0, _ = vorticity_to_velocity(omega0)
        e0 = max(0.5 * float(np.mean(u0 * u0 + v0 * v0)), 1e-8)
        e_pred = 0.5 * float(np.mean(u_pred * u_pred + v_pred * v_pred))
        z_pred = 0.5 * float(np.mean(omega_pred * omega_pred))

        e_upper = (
            self.thresholds.energy_gronwall_safety_factor
            * analytic_kinetic_energy_upper_bound(omega0, params, self.t_final)
        )
        e_lower = (
            self.thresholds.min_kinetic_energy_ratio
            * e0
            * math.exp(
                -2.0
                * (params.ekman_drag + float(params.k_forcing**2) / params.reynolds)
                * self.t_final
            )
        )
        ze_ratio = z_pred / max(e_pred, 1e-10)

        failed: list[str] = []
        if not np.isfinite(div_linf) or div_linf > self.thresholds.max_divergence_linf:
            failed.append("incompressibility_divergence_linf")
        if (
            not np.isfinite(vort_consistency_rel)
            or vort_consistency_rel > self.thresholds.max_vorticity_consistency_rel
        ):
            failed.append("vorticity_curl_consistency")
        if (
            not np.isfinite(e_pred)
            or e_pred > e_upper
            or e_pred < e_lower
            or ze_ratio > self.thresholds.max_enstrophy_energy_ratio
        ):
            failed.append("kinetic_energy_enstrophy_balance")
        if not np.isfinite(epistemic_std) or epistemic_std > self.thresholds.max_epistemic_std:
            failed.append("laplace_epistemic_uncertainty")

        return GateDecision(
            passed=len(failed) == 0,
            failed_checks=tuple(failed),
            divergence_linf=div_linf,
            divergence_l2=div_l2,
            vorticity_consistency_rel=vort_consistency_rel,
            kinetic_energy_pred=e_pred,
            kinetic_energy_upper_bound=e_upper,
            enstrophy_energy_ratio=ze_ratio,
            epistemic_std=epistemic_std,
        )

    def predict_with_fallback(
        self,
        model: FeatureOperator,
        uq: LaplaceSpectralUQ,
        omega0: FloatArray,
        params: FlowParameters,
        fine_config: SolverConfig = FINE_SOLVER_CONFIG,
    ) -> FallbackPrediction:
        """Run surrogate + gate; route rejected predictions to the fine reference solver."""
        x = encode_pde_inputs(
            omega0[None, :, :],
            np.array([params.reynolds], dtype=np.float64),
            np.array([float(params.k_forcing)], dtype=np.float64),
        )
        model.eval()
        pred = model(x)
        u_arr, v_arr, w_arr = unpack_predicted_fields(pred)
        std_val = float(uq.predictive_std(model, x)[0])

        decision = self.evaluate(
            u_pred=u_arr[0],
            v_pred=v_arr[0],
            omega_pred=w_arr[0],
            omega0=omega0,
            params=params,
            epistemic_std=std_val,
        )
        if decision.passed:
            return FallbackPrediction(
                u=u_arr[0],
                v=v_arr[0],
                omega=w_arr[0],
                decision=decision,
                used_fine_fallback=False,
            )

        fine_res = solve_kolmogorov_flow(params, fine_config, omega0=omega0)
        return FallbackPrediction(
            u=fine_res.u,
            v=fine_res.v,
            omega=fine_res.omega,
            decision=decision,
            used_fine_fallback=True,
        )


def calibrate_conservation_gate(
    model: FeatureOperator,
    uq: LaplaceSpectralUQ,
    val_omega0: FloatArray,
    val_params: list[FlowParameters],
    t_final: float = FINE_SOLVER_CONFIG.t_final,
    divergence_margin: float = 1.60,
    consistency_margin: float = 1.60,
    uq_margin: float = 1.65,
) -> ConservationGate:
    """Calibrate physical and epistemic gate bounds from clean in-distribution validation runs."""
    if int(val_omega0.shape[0]) != len(val_params) or not val_params:
        raise ValueError("val_omega0 batch size must match non-empty val_params")

    x_val = encode_pde_inputs(
        val_omega0,
        np.array([p.reynolds for p in val_params], dtype=np.float64),
        np.array([float(p.k_forcing) for p in val_params], dtype=np.float64),
    )
    model.eval()
    pred = model(x_val)
    u_p, v_p, w_p = unpack_predicted_fields(pred)
    stds = uq.predictive_std(model, x_val)

    div_vals: list[float] = []
    curl_vals: list[float] = []
    ze_vals: list[float] = []

    for i in range(len(val_params)):
        d_f = spectral_divergence(u_p[i], v_p[i])
        div_vals.append(float(np.max(np.abs(d_f))))

        c_f = spectral_curl(u_p[i], v_p[i])
        w_norm = max(float(np.sqrt(np.mean(w_p[i] * w_p[i]))), 1e-8)
        curl_vals.append(float(np.sqrt(np.mean((c_f - w_p[i]) ** 2))) / w_norm)

        e_i = max(0.5 * float(np.mean(u_p[i] ** 2 + v_p[i] ** 2)), 1e-10)
        z_i = 0.5 * float(np.mean(w_p[i] ** 2))
        ze_vals.append(z_i / e_i)

    thresholds = GateThresholds(
        max_divergence_linf=divergence_margin * float(np.percentile(div_vals, 95)),
        max_vorticity_consistency_rel=consistency_margin * float(np.percentile(curl_vals, 95)),
        energy_gronwall_safety_factor=1.15,
        min_kinetic_energy_ratio=0.02,
        max_enstrophy_energy_ratio=1.50 * float(np.max(ze_vals)),
        max_epistemic_std=uq_margin * float(np.percentile(stds, 95)),
    )
    return ConservationGate(thresholds=thresholds, t_final=t_final)

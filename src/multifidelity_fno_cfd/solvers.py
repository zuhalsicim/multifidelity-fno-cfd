"""Multi-fidelity 2D pseudo-spectral incompressible Kolmogorov shear-flow solvers.

Solves the 2D vorticity-streamfunction Navier-Stokes equations on the periodic
torus [0, 2*pi)^2 with Kolmogorov shear forcing and linear Ekman drag:

    d_t omega + u * d_x omega + v * d_y omega = (1 / Re) * Lap(omega) - alpha * omega + f(x, y)
    -Lap(psi) = omega,    u = d_y psi,    v = -d_x psi
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
BoolArray = NDArray[np.bool_]


@dataclass(frozen=True)
class FlowParameters:
    """Physical and initial-condition parameters for 2D Kolmogorov shear flow."""

    reynolds: float
    k_forcing: int = 4
    forcing_amplitude: float = 1.0
    ekman_drag: float = 0.1
    shear_amplitude: float = 1.6
    perturbation_amplitude: float = 0.75
    phase_x: float = 0.0
    phase_y: float = 0.0
    secondary_mode: int = 3

    def __post_init__(self) -> None:
        if self.reynolds <= 0.0:
            raise ValueError("reynolds must be strictly positive")
        if self.k_forcing < 1:
            raise ValueError("k_forcing must be >= 1")
        if self.ekman_drag < 0.0:
            raise ValueError("ekman_drag must be non-negative")
        if self.secondary_mode < 1:
            raise ValueError("secondary_mode must be >= 1")


@dataclass(frozen=True)
class SolverConfig:
    """Spatial and temporal discretization settings for the RK4 spectral solver."""

    grid_size: int
    dt: float
    t_final: float = 0.65
    dealias: bool = True

    def __post_init__(self) -> None:
        if self.grid_size < 8 or self.grid_size % 2 != 0:
            raise ValueError("grid_size must be an even integer >= 8")
        if self.dt <= 0.0:
            raise ValueError("dt must be strictly positive")
        if self.t_final <= 0.0:
            raise ValueError("t_final must be strictly positive")


FINE_SOLVER_CONFIG = SolverConfig(grid_size=64, dt=0.015, t_final=0.60, dealias=True)
COARSE_SOLVER_CONFIG = SolverConfig(grid_size=16, dt=0.10, t_final=0.60, dealias=True)


@dataclass(frozen=True)
class SpectralGrid2D:
    """Cached wavenumbers and dealiasing masks on [0, 2*pi)^2 for rfft2/irfft2."""

    grid_size: int
    x: FloatArray
    y: FloatArray
    kx: FloatArray
    ky: FloatArray
    kx_deriv: FloatArray
    ky_deriv: FloatArray
    k_sq: FloatArray
    inv_k_sq: FloatArray
    dealias_mask: BoolArray
    cutoff_shell_mask: BoolArray


@lru_cache(maxsize=16)
def get_spectral_grid(grid_size: int) -> SpectralGrid2D:
    """Construct and cache 2D real-FFT spectral operators for a uniform N x N grid."""
    if grid_size < 4 or grid_size % 2 != 0:
        raise ValueError("grid_size must be an even integer >= 4")

    coords_1d = np.linspace(0.0, 2.0 * math.pi, grid_size, endpoint=False, dtype=np.float64)
    x, y = np.meshgrid(coords_1d, coords_1d, indexing="ij")

    kx_1d = np.fft.fftfreq(grid_size, d=1.0 / float(grid_size)).astype(np.float64)
    ky_1d = np.fft.rfftfreq(grid_size, d=1.0 / float(grid_size)).astype(np.float64)
    kx, ky = np.meshgrid(kx_1d, ky_1d, indexing="ij")

    nyquist = float(grid_size // 2)
    kx_deriv = np.where(np.abs(kx) == nyquist, 0.0, kx)
    ky_deriv = np.where(np.abs(ky) == nyquist, 0.0, ky)

    k_sq = kx * kx + ky * ky
    inv_k_sq = np.where(k_sq > 0.0, 1.0 / np.where(k_sq > 0.0, k_sq, 1.0), 0.0)

    k_cut = grid_size // 3
    dealias_mask = (np.abs(kx) <= float(k_cut)) & (np.abs(ky) <= float(k_cut))

    k_shell_low = max(2.0, math.floor(0.65 * float(k_cut)))
    max_abs_k = np.maximum(np.abs(kx), np.abs(ky))
    cutoff_shell_mask = (max_abs_k >= k_shell_low) & (max_abs_k <= float(k_cut))

    return SpectralGrid2D(
        grid_size=grid_size,
        x=x,
        y=y,
        kx=kx,
        ky=ky,
        kx_deriv=kx_deriv,
        ky_deriv=ky_deriv,
        k_sq=k_sq,
        inv_k_sq=inv_k_sq,
        dealias_mask=dealias_mask,
        cutoff_shell_mask=cutoff_shell_mask,
    )


def spectral_gradient(field: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Compute exact periodic spectral partial derivatives (d_x f, d_y f)."""
    n = int(field.shape[0])
    if field.ndim != 2 or int(field.shape[1]) != n:
        raise ValueError("field must be a square 2D array")
    grid = get_spectral_grid(n)
    f_hat = np.fft.rfft2(field)
    df_dx = np.fft.irfft2(1j * grid.kx_deriv * f_hat, s=(n, n))
    df_dy = np.fft.irfft2(1j * grid.ky_deriv * f_hat, s=(n, n))
    return df_dx.astype(np.float64), df_dy.astype(np.float64)


def spectral_divergence(u: FloatArray, v: FloatArray) -> FloatArray:
    """Compute spectral velocity divergence d_x u + d_y v on [0, 2*pi)^2."""
    if u.shape != v.shape or u.ndim != 2 or int(u.shape[0]) != int(u.shape[1]):
        raise ValueError("u and v must have identical square 2D shapes")
    n = int(u.shape[0])
    grid = get_spectral_grid(n)
    u_hat = np.fft.rfft2(u)
    v_hat = np.fft.rfft2(v)
    div_hat = 1j * grid.kx_deriv * u_hat + 1j * grid.ky_deriv * v_hat
    return np.fft.irfft2(div_hat, s=(n, n)).astype(np.float64)


def spectral_curl(u: FloatArray, v: FloatArray) -> FloatArray:
    """Compute scalar 2D vorticity omega = d_x v - d_y u spectrally."""
    if u.shape != v.shape or u.ndim != 2 or int(u.shape[0]) != int(u.shape[1]):
        raise ValueError("u and v must have identical square 2D shapes")
    n = int(u.shape[0])
    grid = get_spectral_grid(n)
    u_hat = np.fft.rfft2(u)
    v_hat = np.fft.rfft2(v)
    curl_hat = 1j * grid.kx_deriv * v_hat - 1j * grid.ky_deriv * u_hat
    return np.fft.irfft2(curl_hat, s=(n, n)).astype(np.float64)


def vorticity_to_velocity(omega: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Solve -Lap(psi) = omega with zero mean and return (u, v, psi)."""
    n = int(omega.shape[0])
    if omega.ndim != 2 or int(omega.shape[1]) != n:
        raise ValueError("omega must be a square 2D array")
    grid = get_spectral_grid(n)
    omega_hat = np.fft.rfft2(omega)
    psi_hat = omega_hat * grid.inv_k_sq
    u_hat = 1j * grid.ky_deriv * psi_hat
    v_hat = -1j * grid.kx_deriv * psi_hat
    u = np.fft.irfft2(u_hat, s=(n, n)).astype(np.float64)
    v = np.fft.irfft2(v_hat, s=(n, n)).astype(np.float64)
    psi = np.fft.irfft2(psi_hat, s=(n, n)).astype(np.float64)
    return u, v, psi


def spectral_resample(field: FloatArray, target_size: int) -> FloatArray:
    """Exact trigonometric Fourier prolongation or restriction between square grids."""
    src_size = int(field.shape[0])
    if field.ndim != 2 or int(field.shape[1]) != src_size:
        raise ValueError("field must be a square 2D array")
    if target_size < 4 or target_size % 2 != 0:
        raise ValueError("target_size must be an even integer >= 4")
    if src_size == target_size:
        return field.astype(np.float64, copy=True)

    src_hat = np.fft.fft2(field)
    dst_hat: ComplexArray = np.zeros((target_size, target_size), dtype=np.complex128)
    half = min(src_size, target_size) // 2
    # Copy strictly interior modes (-half + 1 .. half - 1) to preserve conjugate symmetry.
    pos_count = half
    neg_count = half - 1

    dst_hat[:pos_count, :pos_count] = src_hat[:pos_count, :pos_count]
    if neg_count > 0:
        dst_hat[-neg_count:, :pos_count] = src_hat[-neg_count:, :pos_count]
        dst_hat[:pos_count, -neg_count:] = src_hat[:pos_count, -neg_count:]
        dst_hat[-neg_count:, -neg_count:] = src_hat[-neg_count:, -neg_count:]

    scale = (float(target_size) / float(src_size)) ** 2
    resampled = np.fft.ifft2(dst_hat * scale).real
    return np.asarray(resampled, dtype=np.float64)


def generate_initial_vorticity(params: FlowParameters, grid_size: int) -> FloatArray:
    """Generate a zero-mean shear-layer initial vorticity with Re-dependent filament thickness."""
    grid = get_spectral_grid(grid_size)
    x = grid.x
    y = grid.y
    kf = float(params.k_forcing)
    m2 = float(min(params.secondary_mode, 7))
    h2 = float(min(2 * params.k_forcing - 1, 7))
    filament_factor = 0.65 * math.exp(-5.0 * (h2 * h2) / params.reynolds)

    omega0 = (
        -params.shear_amplitude
        * kf
        * (np.cos(kf * y + params.phase_y) + filament_factor * np.cos(h2 * y - params.phase_y))
    )
    omega0 = omega0 + params.perturbation_amplitude * (
        np.sin(x + params.phase_x) * np.cos(kf * y - 0.5 * params.phase_y)
        + 0.65 * np.cos(2.0 * x - params.phase_x) * np.sin(m2 * y + params.phase_y)
        + filament_factor * np.sin(2.0 * x + h2 * y + 0.5 * params.phase_x)
    )
    omega0 = omega0 - float(np.mean(omega0))
    return np.asarray(omega0, dtype=np.float64)


@dataclass(frozen=True)
class SolverResult:
    """Terminal state and physical conservation diagnostics of a Kolmogorov CFD run."""

    omega0: FloatArray
    omega: FloatArray
    u: FloatArray
    v: FloatArray
    psi: FloatArray
    grid_size: int
    n_steps: int
    wall_time_s: float
    kinetic_energy_initial: float
    kinetic_energy_final: float
    energy_balance_residual: float
    enstrophy_initial: float
    enstrophy_final: float
    enstrophy_balance_residual: float
    divergence_l2: float
    divergence_linf: float
    drag_proxy: float
    cutoff_shell_ratio: float
    coarse_pde_residual_score: float


def _rhs_fourier(
    omega_hat: ComplexArray,
    grid: SpectralGrid2D,
    inv_re: float,
    ekman_drag: float,
    forcing_hat: ComplexArray,
    dealias: bool,
) -> ComplexArray:
    """Evaluate Fourier-space vorticity tendency with conservative advection."""
    n = grid.grid_size
    active_hat = omega_hat * grid.dealias_mask if dealias else omega_hat

    psi_hat = active_hat * grid.inv_k_sq
    u = np.fft.irfft2(1j * grid.ky_deriv * psi_hat, s=(n, n))
    v = np.fft.irfft2(-1j * grid.kx_deriv * psi_hat, s=(n, n))
    omega_phys = np.fft.irfft2(active_hat, s=(n, n))

    flux_x_hat = np.fft.rfft2(u * omega_phys)
    flux_y_hat = np.fft.rfft2(v * omega_phys)
    adv_hat = 1j * grid.kx_deriv * flux_x_hat + 1j * grid.ky_deriv * flux_y_hat
    if dealias:
        adv_hat = adv_hat * grid.dealias_mask

    linear_decay = inv_re * grid.k_sq + ekman_drag
    rhs = -adv_hat - linear_decay * active_hat + forcing_hat
    if dealias:
        rhs = rhs * grid.dealias_mask
    return np.asarray(rhs, dtype=np.complex128)


def _instantaneous_rates(
    omega_hat: ComplexArray,
    grid: SpectralGrid2D,
    inv_re: float,
    ekman_drag: float,
    fx_phys: FloatArray,
    forcing_vort_phys: FloatArray,
) -> tuple[float, float, float, float]:
    """Return (kinetic_energy, dE_dt_theory, enstrophy, dZ_dt_theory)."""
    n = grid.grid_size
    psi_hat = omega_hat * grid.inv_k_sq
    u = np.fft.irfft2(1j * grid.ky_deriv * psi_hat, s=(n, n))
    v = np.fft.irfft2(-1j * grid.kx_deriv * psi_hat, s=(n, n))
    omega = np.fft.irfft2(omega_hat, s=(n, n))
    domega_dx = np.fft.irfft2(1j * grid.kx_deriv * omega_hat, s=(n, n))
    domega_dy = np.fft.irfft2(1j * grid.ky_deriv * omega_hat, s=(n, n))

    energy = 0.5 * float(np.mean(u * u + v * v))
    enstrophy = 0.5 * float(np.mean(omega * omega))
    palinstrophy = 0.5 * float(np.mean(domega_dx * domega_dx + domega_dy * domega_dy))

    power_in = float(np.mean(u * fx_phys))
    de_dt = power_in - 2.0 * inv_re * enstrophy - 2.0 * ekman_drag * energy

    enstrophy_in = float(np.mean(omega * forcing_vort_phys))
    dz_dt = enstrophy_in - 2.0 * inv_re * palinstrophy - 2.0 * ekman_drag * enstrophy
    return energy, de_dt, enstrophy, dz_dt


def solve_kolmogorov_flow(
    params: FlowParameters,
    config: SolverConfig = FINE_SOLVER_CONFIG,
    omega0: FloatArray | None = None,
) -> SolverResult:
    """Integrate 2D incompressible Kolmogorov shear flow to t_final via pseudo-spectral RK4."""
    n = config.grid_size
    grid = get_spectral_grid(n)

    if omega0 is None:
        init_omega = generate_initial_vorticity(params, n)
    else:
        if omega0.shape != (n, n):
            init_omega = spectral_resample(omega0, n)
        else:
            init_omega = omega0.astype(np.float64, copy=True)

    n_steps = max(1, round(config.t_final / config.dt))
    dt = config.t_final / float(n_steps)
    inv_re = 1.0 / params.reynolds
    kf = float(params.k_forcing)

    # Body force F = (A * sin(k_f * y), 0) => curl(F) = -d_y F_x = -A * k_f * cos(k_f * y).
    fx_phys = (params.forcing_amplitude * np.sin(kf * grid.y)).astype(np.float64)
    forcing_vort_phys = (-params.forcing_amplitude * kf * np.cos(kf * grid.y)).astype(np.float64)
    forcing_hat = np.fft.rfft2(forcing_vort_phys)
    if config.dealias:
        forcing_hat = forcing_hat * grid.dealias_mask

    t_start = time.perf_counter()

    omega_hat = np.fft.rfft2(init_omega)
    if config.dealias:
        omega_hat = omega_hat * grid.dealias_mask

    e0, de_prev, z0, dz_prev = _instantaneous_rates(
        omega_hat, grid, inv_re, params.ekman_drag, fx_phys, forcing_vort_phys
    )
    integrated_de = 0.0
    integrated_dz = 0.0

    rate_stride = 2 if (n_steps > 24 and n_steps % 2 == 0) else 1
    steps_since_rate = 0

    for step_idx in range(n_steps):
        k1 = _rhs_fourier(omega_hat, grid, inv_re, params.ekman_drag, forcing_hat, config.dealias)
        k2 = _rhs_fourier(
            omega_hat + 0.5 * dt * k1,
            grid,
            inv_re,
            params.ekman_drag,
            forcing_hat,
            config.dealias,
        )
        k3 = _rhs_fourier(
            omega_hat + 0.5 * dt * k2,
            grid,
            inv_re,
            params.ekman_drag,
            forcing_hat,
            config.dealias,
        )
        k4 = _rhs_fourier(
            omega_hat + dt * k3,
            grid,
            inv_re,
            params.ekman_drag,
            forcing_hat,
            config.dealias,
        )
        omega_hat = omega_hat + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if config.dealias:
            omega_hat = omega_hat * grid.dealias_mask

        steps_since_rate += 1
        if steps_since_rate == rate_stride or step_idx == n_steps - 1:
            _e_curr, de_curr, _z_curr, dz_curr = _instantaneous_rates(
                omega_hat, grid, inv_re, params.ekman_drag, fx_phys, forcing_vort_phys
            )
            dt_block = float(steps_since_rate) * dt
            integrated_de += 0.5 * dt_block * (de_prev + de_curr)
            integrated_dz += 0.5 * dt_block * (dz_prev + dz_curr)
            de_prev = de_curr
            dz_prev = dz_curr
            steps_since_rate = 0

    omega_final = np.fft.irfft2(omega_hat, s=(n, n)).astype(np.float64)
    u_final, v_final, psi_final = vorticity_to_velocity(omega_final)
    wall_time_s = time.perf_counter() - t_start

    e_final, _, z_final, _ = _instantaneous_rates(
        omega_hat, grid, inv_re, params.ekman_drag, fx_phys, forcing_vort_phys
    )
    div_field = spectral_divergence(u_final, v_final)
    div_l2 = float(np.sqrt(np.mean(div_field * div_field)))
    div_linf = float(np.max(np.abs(div_field)))

    energy_scale = max(e0, e_final, 1e-12)
    energy_balance_residual = abs((e_final - e0) - integrated_de) / energy_scale

    enstrophy_scale = max(z0, z_final, 1e-12)
    enstrophy_balance_residual = abs((z_final - z0) - integrated_dz) / enstrophy_scale

    # Parseval weight on rfft2 array: interior ky modes count twice due to conjugate symmetry.
    rfft_weights = np.full(omega_hat.shape, 2.0, dtype=np.float64)
    rfft_weights[:, 0] = 1.0
    if n % 2 == 0:
        rfft_weights[:, -1] = 1.0
    spectral_power = rfft_weights * (np.abs(omega_hat) ** 2)
    total_spec_power = float(np.sum(spectral_power))
    shell_spec_power = float(np.sum(spectral_power[grid.cutoff_shell_mask]))
    cutoff_shell_ratio = shell_spec_power / max(total_spec_power, 1e-12)

    drag_proxy = 2.0 * inv_re * z_final + 2.0 * params.ekman_drag * e_final
    coarse_pde_residual_score = enstrophy_balance_residual + 0.5 * cutoff_shell_ratio

    return SolverResult(
        omega0=init_omega,
        omega=omega_final,
        u=u_final,
        v=v_final,
        psi=psi_final,
        grid_size=n,
        n_steps=n_steps,
        wall_time_s=wall_time_s,
        kinetic_energy_initial=e0,
        kinetic_energy_final=e_final,
        energy_balance_residual=energy_balance_residual,
        enstrophy_initial=z0,
        enstrophy_final=z_final,
        enstrophy_balance_residual=enstrophy_balance_residual,
        divergence_l2=div_l2,
        divergence_linf=div_linf,
        drag_proxy=drag_proxy,
        cutoff_shell_ratio=cutoff_shell_ratio,
        coarse_pde_residual_score=coarse_pde_residual_score,
    )

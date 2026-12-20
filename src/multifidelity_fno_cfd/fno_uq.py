"""2D Fourier Neural Operator with closed-form last-layer spectral Laplace UQ.

Implements resolution-invariant SpectralConv2d layers, FNO2d, coarse-to-fine
ResidualFNO2d corrections, closed-form last-layer ridge/Laplace covariance
estimation over spectral-spatial embeddings, and deterministic int8 weight
quantization for physical conservation-gate stress testing.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol, cast

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from multifidelity_fno_cfd.solvers import get_spectral_grid, vorticity_to_velocity

FloatArray = NDArray[np.float64]

VORTICITY_SCALE = 6.0
REYNOLDS_REF = 100.0
K_FORCING_SCALE = 6.0


class FeatureOperator(Protocol):
    """Protocol for neural operators exposing penultimate spatial feature maps."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor: ...

    def forward_features(self, x: torch.Tensor) -> torch.Tensor: ...

    def eval(self) -> nn.Module: ...


def encode_pde_inputs(
    omega0_batch: FloatArray,
    reynolds_batch: FloatArray,
    k_forcing_batch: FloatArray,
) -> torch.Tensor:
    """Pack shift-equivariant (u0, v0, omega0/6, 100/Re, -(k_f/6)*cos(k_f*y)) into (B, 5, H, W)."""
    if omega0_batch.ndim != 3:
        raise ValueError("omega0_batch must have shape (B, H, W)")
    bsz, height, width = omega0_batch.shape
    if height != width:
        raise ValueError("omega0_batch spatial dimensions must be square")
    if reynolds_batch.shape != (bsz,) or k_forcing_batch.shape != (bsz,):
        raise ValueError("reynolds_batch and k_forcing_batch must have shape (B,)")

    grid_y = get_spectral_grid(height).y
    u0_list: list[FloatArray] = []
    v0_list: list[FloatArray] = []
    forcing_list: list[FloatArray] = []
    for i in range(bsz):
        u0_i, v0_i, _ = vorticity_to_velocity(omega0_batch[i])
        u0_list.append(u0_i)
        v0_list.append(v0_i)
        kf_i = float(k_forcing_batch[i])
        forcing_list.append(-(kf_i / K_FORCING_SCALE) * np.cos(kf_i * grid_y))

    u0 = np.stack(u0_list, axis=0)
    v0 = np.stack(v0_list, axis=0)
    w0 = omega0_batch / VORTICITY_SCALE
    inv_re = np.broadcast_to((REYNOLDS_REF / reynolds_batch)[:, None, None], (bsz, height, width))
    forcing_ch = np.stack(forcing_list, axis=0)

    stacked = np.stack([u0, v0, w0, inv_re, forcing_ch], axis=1).astype(np.float32)
    return torch.from_numpy(stacked)


def stack_target_fields(
    u_batch: FloatArray,
    v_batch: FloatArray,
    omega_batch: FloatArray,
) -> torch.Tensor:
    """Pack terminal (u, v, omega / VORTICITY_SCALE) into a (B, 3, H, W) float32 tensor."""
    if u_batch.shape != v_batch.shape or u_batch.shape != omega_batch.shape:
        raise ValueError("u_batch, v_batch, and omega_batch must share identical shapes")
    stacked = np.stack([u_batch, v_batch, omega_batch / VORTICITY_SCALE], axis=1).astype(np.float32)
    return torch.from_numpy(stacked)


def unpack_predicted_fields(
    pred: torch.Tensor,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Convert normalized (B, 3, H, W) tensor back to physical (u, v, omega) float64 arrays."""
    arr = pred.detach().cpu().numpy().astype(np.float64)
    u = arr[:, 0, :, :]
    v = arr[:, 1, :, :]
    omega = arr[:, 2, :, :] * VORTICITY_SCALE
    return u, v, omega


class SpectralConv2d(nn.Module):
    """Resolution-invariant 2D Fourier integral layer over truncated low modes."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        modes_x: int,
        modes_y: int,
    ) -> None:
        super().__init__()
        if modes_x < 1 or modes_y < 1:
            raise ValueError("modes_x and modes_y must be >= 1")
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = modes_x
        self.modes_y = modes_y

        scale = 1.0 / math.sqrt(float(in_channels * out_channels))
        shape = (in_channels, out_channels, modes_x, modes_y)
        self.weight_pos_real = nn.Parameter(scale * torch.randn(shape))
        self.weight_pos_imag = nn.Parameter(scale * torch.randn(shape))
        self.weight_neg_real = nn.Parameter(scale * torch.randn(shape))
        self.weight_neg_imag = nn.Parameter(scale * torch.randn(shape))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply normalized 2D spectral convolution preserving spatial resolution."""
        bsz, _, height, width = x.shape
        mx = min(self.modes_x, height // 2)
        my = min(self.modes_y, width // 2 + 1)

        norm_factor = float(height * width)
        x_ft = torch.fft.rfft2(x) / norm_factor

        out_ft = torch.zeros(
            (bsz, self.out_channels, height, width // 2 + 1),
            dtype=torch.complex64,
            device=x.device,
        )
        out_ft[:, :, :mx, :my] = self._complex_mode_mul(
            x_ft[:, :, :mx, :my],
            self.weight_pos_real[:, :, :mx, :my],
            self.weight_pos_imag[:, :, :mx, :my],
        )
        out_ft[:, :, -mx:, :my] = self._complex_mode_mul(
            x_ft[:, :, -mx:, :my],
            self.weight_neg_real[:, :, :mx, :my],
            self.weight_neg_imag[:, :, :mx, :my],
        )

        out: torch.Tensor = torch.fft.irfft2(out_ft * norm_factor, s=(height, width))
        return out

    @staticmethod
    def _complex_mode_mul(
        x_modes: torch.Tensor,
        w_real: torch.Tensor,
        w_imag: torch.Tensor,
    ) -> torch.Tensor:
        """Fast real-valued batched matrix multiply for complex spectral contractions."""
        bsz, in_ch, mx, my = x_modes.shape
        out_ch = int(w_real.shape[1])
        m_total = mx * my

        xr = x_modes.real.reshape(bsz, in_ch, m_total).permute(2, 0, 1)
        xi = x_modes.imag.reshape(bsz, in_ch, m_total).permute(2, 0, 1)
        wr = w_real.reshape(in_ch, out_ch, m_total).permute(2, 0, 1)
        wi = w_imag.reshape(in_ch, out_ch, m_total).permute(2, 0, 1)

        yr = torch.bmm(xr, wr) - torch.bmm(xi, wi)
        yi = torch.bmm(xr, wi) + torch.bmm(xi, wr)
        yr_out = yr.permute(1, 2, 0).reshape(bsz, out_ch, mx, my)
        yi_out = yi.permute(1, 2, 0).reshape(bsz, out_ch, mx, my)
        return torch.complex(yr_out, yi_out)


class FNO2d(nn.Module):
    """Shift-equivariant, resolution-invariant 2D Fourier Neural Operator."""

    def __init__(
        self,
        in_channels: int = 5,
        out_channels: int = 3,
        modes_x: int = 9,
        modes_y: int = 9,
        width: int = 18,
        num_layers: int = 3,
        feature_dim: int = 18,
        skip_initial_state: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes_x = modes_x
        self.modes_y = modes_y
        self.width = width
        self.num_layers = num_layers
        self.feature_dim = feature_dim
        self.skip_initial_state = skip_initial_state and (in_channels >= out_channels)

        self.lift = nn.Conv2d(in_channels, width, kernel_size=1)
        self.spectral_layers = nn.ModuleList(
            [SpectralConv2d(width, width, modes_x, modes_y) for _ in range(num_layers)]
        )
        self.pointwise_layers = nn.ModuleList(
            [nn.Conv2d(width, width, kernel_size=1) for _ in range(num_layers)]
        )
        self.feature_proj = nn.Conv2d(width, feature_dim, kernel_size=1)
        self.head = nn.Conv2d(feature_dim, out_channels, kernel_size=1)
        self.act = nn.GELU()

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute penultimate (B, feature_dim, H, W) operator embeddings."""
        h = cast(torch.Tensor, self.lift(x))
        for spec_conv, pw_conv in zip(self.spectral_layers, self.pointwise_layers, strict=True):
            h_spec = cast(torch.Tensor, spec_conv(h))
            h_pw = cast(torch.Tensor, pw_conv(h))
            h = cast(torch.Tensor, self.act(h_spec + h_pw))
        feat = cast(torch.Tensor, self.act(self.feature_proj(h)))
        return feat

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict normalized output fields (B, out_channels, H, W)."""
        feat = self.forward_features(x)
        delta = cast(torch.Tensor, self.head(feat))
        if self.skip_initial_state:
            return x[:, : self.out_channels, :, :] + delta
        return delta


class ResidualFNO2d(nn.Module):
    """Multi-fidelity residual operator: base_prediction + FNO_correction([x, base])."""

    def __init__(
        self,
        base_model: FNO2d,
        modes_x: int = 8,
        modes_y: int = 8,
        width: int = 12,
        num_layers: int = 2,
        feature_dim: int = 12,
        freeze_base: bool = True,
    ) -> None:
        super().__init__()
        self.base_model = copy.deepcopy(base_model)
        self.freeze_base = freeze_base
        if freeze_base:
            for param in self.base_model.parameters():
                param.requires_grad_(False)

        self.correction_model = FNO2d(
            in_channels=base_model.in_channels + base_model.out_channels,
            out_channels=base_model.out_channels,
            modes_x=modes_x,
            modes_y=modes_y,
            width=width,
            num_layers=num_layers,
            feature_dim=feature_dim,
            skip_initial_state=False,
        )
        # Zero-initialize final readout so zero fine signal preserves the coarse base model.
        nn.init.zeros_(self.correction_model.head.weight)
        if self.correction_model.head.bias is not None:
            nn.init.zeros_(self.correction_model.head.bias)

    def forward_with_coarse(self, x: torch.Tensor, coarse_pred: torch.Tensor) -> torch.Tensor:
        """Apply learned high-fidelity FNO residual correction on top of coarse_pred."""
        corr_input = torch.cat([x, coarse_pred], dim=1)
        delta = cast(torch.Tensor, self.correction_model(corr_input))
        return coarse_pred + delta

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return concatenated base and residual penultimate feature maps."""
        with torch.set_grad_enabled(not self.freeze_base):
            base_feat = self.base_model.forward_features(x)
            base_delta = cast(torch.Tensor, self.base_model.head(base_feat))
            if self.base_model.skip_initial_state:
                base_pred = x[:, : self.base_model.out_channels, :, :] + base_delta
            else:
                base_pred = base_delta
        corr_feat = self.correction_model.forward_features(torch.cat([x, base_pred], dim=1))
        return torch.cat([base_feat, corr_feat], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict fine fields from PDE inputs alone using base FNO + residual FNO."""
        if self.freeze_base:
            with torch.no_grad():
                base_pred = cast(torch.Tensor, self.base_model(x))
        else:
            base_pred = cast(torch.Tensor, self.base_model(x))
        return self.forward_with_coarse(x, base_pred)


@lru_cache(maxsize=16)
def _cached_spectral_ops(size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kx_1d = torch.fft.fftfreq(size, d=1.0 / float(size), dtype=torch.float32)
    ky_1d = torch.fft.rfftfreq(size, d=1.0 / float(size), dtype=torch.float32)
    kx, ky = torch.meshgrid(kx_1d, ky_1d, indexing="ij")
    nyq = float(size // 2)
    kx_d = torch.where(torch.abs(kx) == nyq, torch.zeros_like(kx), kx)
    ky_d = torch.where(torch.abs(ky) == nyq, torch.zeros_like(ky), ky)

    weights = torch.full((size, size // 2 + 1), 2.0, dtype=torch.float32)
    weights[:, 0] = 1.0
    if size % 2 == 0:
        weights[:, -1] = 1.0
    weights = weights / float((size * size) ** 2)
    return kx_d, ky_d, weights


def spectral_physics_penalties(pred: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable Parseval-exact spectral divergence and curl residuals."""
    _, _, height, width = pred.shape
    if height != width:
        raise ValueError("pred spatial dimensions must be square")

    kx_c, ky_c, w_c = _cached_spectral_ops(height)
    kx_d = kx_c.to(device=pred.device, dtype=pred.dtype)
    ky_d = ky_c.to(device=pred.device, dtype=pred.dtype)
    parseval_w = w_c.to(device=pred.device, dtype=pred.dtype)

    spec_hat = torch.fft.rfft2(pred)
    u_hat = spec_hat[:, 0, :, :]
    v_hat = spec_hat[:, 1, :, :]
    omega_hat = spec_hat[:, 2, :, :] * VORTICITY_SCALE

    div_hat = 1j * kx_d * u_hat + 1j * ky_d * v_hat
    curl_err_hat = (1j * kx_d * v_hat - 1j * ky_d * u_hat) - omega_hat

    div_mse = torch.mean(torch.sum(parseval_w * (div_hat.real**2 + div_hat.imag**2), dim=(1, 2)))
    curl_mse = torch.mean(
        torch.sum(parseval_w * (curl_err_hat.real**2 + curl_err_hat.imag**2), dim=(1, 2))
    ) / (VORTICITY_SCALE**2)
    return div_mse, curl_mse


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for deterministic FNO and ResidualFNO training."""

    epochs: int = 65
    batch_size: int = 16
    learning_rate: float = 5.0e-3
    weight_decay: float = 1e-4
    div_weight: float = 0.35
    curl_weight: float = 0.25
    seed: int = 42


def train_fno_surrogate(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    config: TrainingConfig = TrainingConfig(),
    modes: int = 8,
    width: int = 14,
    num_layers: int = 2,
) -> FNO2d:
    """Train a standalone FNO2d surrogate with soft spectral physics regularization."""
    torch.manual_seed(config.seed)
    model = FNO2d(
        in_channels=int(x_train.shape[1]),
        out_channels=int(y_train.shape[1]),
        modes_x=modes,
        modes_y=modes,
        width=width,
        num_layers=num_layers,
        feature_dim=width,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))

    n_samples = int(x_train.shape[0])
    gen = torch.Generator().manual_seed(config.seed)

    model.train()
    for _ in range(config.epochs):
        perm = torch.randperm(n_samples, generator=gen)
        for start in range(0, n_samples, config.batch_size):
            idx = perm[start : start + config.batch_size]
            xb = x_train[idx]
            yb = y_train[idx]

            optimizer.zero_grad(set_to_none=True)
            pred = cast(torch.Tensor, model(xb))
            data_loss = torch.mean((pred - yb) ** 2)
            div_loss, curl_loss = spectral_physics_penalties(pred)
            loss = data_loss + config.div_weight * div_loss + config.curl_weight * curl_loss
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
        scheduler.step()

    model.eval()
    return model


def train_residual_fno_surrogate(
    base_model: FNO2d,
    x_fine: torch.Tensor,
    y_fine: torch.Tensor,
    config: TrainingConfig = TrainingConfig(
        epochs=50,
        batch_size=8,
        learning_rate=3.2e-3,
        weight_decay=2.5e-3,
    ),
    coarse_fields: torch.Tensor | None = None,
    modes: int = 8,
    width: int = 12,
) -> ResidualFNO2d:
    """Train a regularized coarse-to-fine ResidualFNO2d correction on fine pairs."""
    torch.manual_seed(config.seed + 17)
    res_model = ResidualFNO2d(
        base_model=base_model,
        modes_x=modes,
        modes_y=modes,
        width=width,
        num_layers=2,
        feature_dim=width,
        freeze_base=True,
    )
    trainable_params = [p for p in res_model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, config.epochs))

    n_samples = int(x_fine.shape[0])
    gen = torch.Generator().manual_seed(config.seed + 17)

    res_model.base_model.eval()
    if coarse_fields is not None:
        base_fields = coarse_fields
    else:
        with torch.no_grad():
            base_fields = cast(torch.Tensor, res_model.base_model(x_fine))

    res_model.train()
    res_model.base_model.eval()
    for _ in range(config.epochs):
        perm = torch.randperm(n_samples, generator=gen)
        for start in range(0, n_samples, config.batch_size):
            idx = perm[start : start + config.batch_size]
            xb = x_fine[idx]
            yb = y_fine[idx]
            cb = base_fields[idx]

            optimizer.zero_grad(set_to_none=True)
            pred = res_model.forward_with_coarse(xb, cb)
            data_loss = torch.mean((pred - yb) ** 2)
            div_loss, curl_loss = spectral_physics_penalties(pred)
            loss = data_loss + config.div_weight * div_loss + config.curl_weight * curl_loss
            loss.backward()  # type: ignore[no-untyped-call]
            optimizer.step()
        scheduler.step()

    res_model.eval()
    return res_model


class LaplaceSpectralUQ:
    """Closed-form last-layer ridge/Laplace precision matrix over spectral FNO embeddings.

    Maps each query through standardized PDE conditioning statistics and pooled
    penultimate FNO spectral-spatial features into a shift-invariant Random Fourier
    Feature layer psi(x), then forms:

        Sigma = (beta * Psi^T Psi + lambda_prior * I)^{-1}

    so epistemic variance sigma^2(x) = scale * psi(x)^T Sigma psi(x) decreases in
    well-sampled regions and rises smoothly toward the prior ceiling on OOD inputs.
    """

    def __init__(
        self,
        rff_dim: int = 96,
        prior_precision: float = 0.25,
        noise_precision: float = 12.0,
        lengthscale: float = 1.65,
        seed: int = 42,
    ) -> None:
        if rff_dim < 16 or rff_dim % 2 != 0:
            raise ValueError("rff_dim must be an even integer >= 16")
        if prior_precision <= 0.0 or noise_precision <= 0.0 or lengthscale <= 0.0:
            raise ValueError("prior_precision, noise_precision, and lengthscale must be > 0")

        self.rff_dim = rff_dim
        self.prior_precision = prior_precision
        self.noise_precision = noise_precision
        self.lengthscale = lengthscale
        self.seed = seed

        self._mean: FloatArray | None = None
        self._std: FloatArray | None = None
        self._omega_proj: FloatArray | None = None
        self._phase_proj: FloatArray | None = None
        self._precision_matrix: FloatArray | None = None
        self._covariance_matrix: FloatArray | None = None
        self._variance_scale: float = 1.0

    @staticmethod
    def _raw_summary_descriptors(model: FeatureOperator, x: torch.Tensor) -> FloatArray:
        """Extract deterministic PDE parameter + penultimate FNO spectral descriptors."""
        model.eval()
        with torch.no_grad():
            feat = model.forward_features(x)

        x_np = x.detach().cpu().numpy().astype(np.float64)
        feat_np = feat.detach().cpu().numpy().astype(np.float64)

        if int(x_np.shape[1]) >= 5:
            omega0_norm = x_np[:, 2, :, :]
            inv_re_norm = np.mean(x_np[:, 3, :, :], axis=(1, 2))
            kf_norm = np.sqrt(2.0 * np.mean(x_np[:, 4, :, :] ** 2, axis=(1, 2)))
        else:
            omega0_norm = x_np[:, 0, :, :]
            inv_re_norm = np.mean(x_np[:, 1, :, :], axis=(1, 2))
            kf_norm = np.mean(x_np[:, 2, :, :], axis=(1, 2))
        log_re_norm = -np.log(np.clip(inv_re_norm, 1e-4, 10.0))
        omega0_rms = np.sqrt(np.mean(omega0_norm * omega0_norm, axis=(1, 2)))

        # Spectral gradient energy of initial vorticity to detect sharp unseen wavenumbers.
        n = int(omega0_norm.shape[1])
        kx = np.fft.fftfreq(n, d=1.0 / float(n))[:, None]
        ky = np.fft.rfftfreq(n, d=1.0 / float(n))[None, :]
        k_sq = kx * kx + ky * ky
        o_hat = np.fft.rfft2(omega0_norm) / float(n * n)
        grad_energy = np.sqrt(np.sum(k_sq[None, :, :] * (np.abs(o_hat) ** 2), axis=(1, 2)))

        # Pooled spatial and low-mode spectral statistics of penultimate FNO activations.
        feat_mean = np.mean(feat_np, axis=(2, 3))
        feat_std = np.std(feat_np, axis=(2, 3))
        n_keep = min(8, feat_mean.shape[1])

        feat_fft = np.abs(np.fft.rfft2(feat_np[:, :n_keep, :, :])) / float(
            feat_np.shape[2] * feat_np.shape[3]
        )
        low_mode_amp = np.mean(feat_fft[:, :, :3, :3], axis=(2, 3))

        # Weight direct physical regime coordinates twice so OOD parameter shifts dominate noise.
        phys_block = np.column_stack(
            [
                2.0 * inv_re_norm,
                2.0 * log_re_norm,
                2.0 * kf_norm,
                1.5 * omega0_rms,
                1.5 * grad_energy,
            ]
        )
        summary = np.concatenate(
            [
                phys_block,
                0.35 * feat_mean[:, :n_keep],
                0.35 * feat_std[:, :n_keep],
                0.35 * low_mode_amp,
            ],
            axis=1,
        )
        return np.asarray(summary, dtype=np.float64)

    def embed(self, model: FeatureOperator, x: torch.Tensor) -> FloatArray:
        """Project input batch to normalized Random Fourier Features psi(x) in R^{rff_dim}."""
        if (
            self._mean is None
            or self._std is None
            or self._omega_proj is None
            or self._phase_proj is None
        ):
            raise RuntimeError("LaplaceSpectralUQ must be fitted before calling embed")

        raw = self._raw_summary_descriptors(model, x)
        z = (raw - self._mean) / self._std
        proj = z @ self._omega_proj + self._phase_proj
        psi = math.sqrt(2.0 / float(self.rff_dim)) * np.cos(proj)
        return np.asarray(psi, dtype=np.float64)

    def fit(
        self,
        model: FeatureOperator,
        x_train: torch.Tensor,
        calibration_rel_errors: FloatArray | None = None,
    ) -> LaplaceSpectralUQ:
        """Fit closed-form precision P = H + lambda*I and covariance Sigma = P^{-1}."""
        raw = self._raw_summary_descriptors(model, x_train)
        self._mean = np.mean(raw, axis=0, keepdims=True)
        raw_std = np.std(raw, axis=0, keepdims=True)
        self._std = np.where(raw_std > 1e-6, raw_std, 1.0)

        in_dim = int(raw.shape[1])
        rng = np.random.default_rng(self.seed)
        # Three-scale spectral mixture (local, medium, broad) for monotonic OOD variance growth.
        d1 = self.rff_dim // 3
        d2 = self.rff_dim // 3
        d3 = self.rff_dim - d1 - d2
        w_local = rng.normal(0.0, 1.0 / self.lengthscale, size=(in_dim, d1))
        w_med = rng.normal(0.0, 0.35 / self.lengthscale, size=(in_dim, d2))
        w_broad = rng.normal(0.0, 0.10 / self.lengthscale, size=(in_dim, d3))
        self._omega_proj = np.concatenate([w_local, w_med, w_broad], axis=1).astype(np.float64)
        self._phase_proj = rng.uniform(0.0, 2.0 * math.pi, size=(1, self.rff_dim)).astype(
            np.float64
        )

        psi_train = self.embed(model, x_train)
        hessian = self.noise_precision * (psi_train.T @ psi_train)
        precision = np.asarray(
            hessian + self.prior_precision * np.eye(self.rff_dim, dtype=np.float64),
            dtype=np.float64,
        )
        covariance = np.asarray(np.linalg.inv(precision), dtype=np.float64)

        self._precision_matrix = precision
        self._covariance_matrix = covariance

        if calibration_rel_errors is not None and calibration_rel_errors.size == psi_train.shape[0]:
            quad = np.einsum("bi,ij,bj->b", psi_train, covariance, psi_train)
            mean_quad = max(float(np.mean(quad)), 1e-12)
            target_mse = max(float(np.mean(calibration_rel_errors**2)), 1e-6)
            self._variance_scale = target_mse / mean_quad
        else:
            self._variance_scale = 1.0
        return self

    @property
    def precision_matrix(self) -> FloatArray:
        """Return fitted posterior precision matrix H + lambda*I."""
        if self._precision_matrix is None:
            raise RuntimeError("LaplaceSpectralUQ is not fitted")
        return self._precision_matrix.copy()

    @property
    def covariance_matrix(self) -> FloatArray:
        """Return fitted posterior covariance matrix Sigma = (H + lambda*I)^{-1}."""
        if self._covariance_matrix is None:
            raise RuntimeError("LaplaceSpectralUQ is not fitted")
        return self._covariance_matrix.copy()

    def predictive_variance_from_features(
        self,
        psi: FloatArray,
        covariance: FloatArray | None = None,
    ) -> FloatArray:
        """Evaluate scaled quadratic form psi(x)^T Sigma psi(x) for precomputed features."""
        cov = self._covariance_matrix if covariance is None else covariance
        if cov is None:
            raise RuntimeError("LaplaceSpectralUQ is not fitted")
        raw_var = np.einsum("bi,ij,bj->b", psi, cov, psi)
        return np.asarray(np.maximum(self._variance_scale * raw_var, 1e-12), dtype=np.float64)

    def predictive_variance(self, model: FeatureOperator, x: torch.Tensor) -> FloatArray:
        """Compute calibrated per-sample epistemic variance without model ensembles."""
        psi = self.embed(model, x)
        return self.predictive_variance_from_features(psi)

    def predictive_std(self, model: FeatureOperator, x: torch.Tensor) -> FloatArray:
        """Compute calibrated per-sample epistemic standard deviation."""
        return np.sqrt(self.predictive_variance(model, x)).astype(np.float64)


def _symmetric_fake_quant_tensor(tensor: torch.Tensor, qmax: float) -> torch.Tensor:
    abs_max = float(torch.max(torch.abs(tensor)).item())
    scale = max(abs_max / qmax, 1e-12)
    return torch.clamp(torch.round(tensor / scale), -qmax, qmax) * scale


def quantize_model_int8(
    model: nn.Module,
    num_bits: int = 8,
    shared_global_scale: bool = True,
    quantize_activations: bool = True,
) -> nn.Module:
    """Return a deep copy with symmetric signed int8 weight and activation quantization.

    Simulates static W8A8 integer deployment on [-127, 127]. Spatial activation
    quantization introduces grid-scale staircase rounding errors whose aggregate L2
    norm remains small, while spectral differentiation amplifies high-wavenumber steps
    into measurable velocity divergence and curl-vorticity conservation violations.
    """
    if num_bits < 2 or num_bits > 8:
        raise ValueError("num_bits must lie in [2, 8]")

    quantized = copy.deepcopy(model)
    qmax = float((1 << (num_bits - 1)) - 1)

    with torch.no_grad():
        params = [p for p in quantized.parameters() if p.numel() > 0]
        if not params:
            return quantized

        if shared_global_scale:
            global_abs_max = max(float(torch.max(torch.abs(p)).item()) for p in params)
            scale = max(global_abs_max / qmax, 1e-12)
            for p in params:
                q = torch.clamp(torch.round(p / scale), -qmax, qmax)
                p.copy_(q * scale)
        else:
            for p in params:
                p.copy_(_symmetric_fake_quant_tensor(p, qmax))

    if quantize_activations:

        def _act_hook(
            _module: nn.Module,
            _inputs: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> torch.Tensor:
            return _symmetric_fake_quant_tensor(output, qmax)

        for submodule in quantized.modules():
            if isinstance(submodule, nn.Conv2d):
                submodule.register_forward_hook(_act_hook)
        quantized.register_forward_hook(_act_hook)

    quantized.eval()
    return quantized

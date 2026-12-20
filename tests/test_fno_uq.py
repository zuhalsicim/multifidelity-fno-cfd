"""Unit tests for FNO2d, ResidualFNO2d, LaplaceSpectralUQ, and int8 quantization."""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from multifidelity_fno_cfd.fno_uq import (
    FNO2d,
    LaplaceSpectralUQ,
    ResidualFNO2d,
    TrainingConfig,
    encode_pde_inputs,
    quantize_model_int8,
    spectral_physics_penalties,
    stack_target_fields,
    train_residual_fno_surrogate,
    unpack_predicted_fields,
)
from multifidelity_fno_cfd.solvers import (
    FlowParameters,
    generate_initial_vorticity,
    get_spectral_grid,
    vorticity_to_velocity,
)


def test_encode_and_unpack_roundtrip_shapes() -> None:
    omega0 = np.random.default_rng(7).normal(size=(4, 32, 32)).astype(np.float64)
    re = np.array([150.0, 300.0, 600.0, 950.0], dtype=np.float64)
    kf = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64)

    x = encode_pde_inputs(omega0, re, kf)
    assert x.shape == (4, 5, 32, 32)
    assert x.dtype == torch.float32

    u = np.ones((4, 32, 32), dtype=np.float64) * 0.5
    v = -np.ones((4, 32, 32), dtype=np.float64) * 0.25
    y = stack_target_fields(u, v, omega0)
    u_r, v_r, w_r = unpack_predicted_fields(y)

    assert np.allclose(u_r, u, atol=1e-6)
    assert np.allclose(v_r, v, atol=1e-6)
    assert np.allclose(w_r, omega0, atol=1e-5)


def test_fno2d_forward_and_backward_gradients() -> None:
    torch.manual_seed(11)
    model = FNO2d(in_channels=3, out_channels=3, modes_x=6, modes_y=6, width=12, num_layers=2)
    x = torch.randn(3, 3, 32, 32)
    out = model(x)
    assert out.shape == (3, 3, 32, 32)

    loss = torch.mean(out**2)
    loss.backward()  # type: ignore[no-untyped-call]
    grad_norms = [float(p.grad.norm().item()) for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) == len(list(model.parameters()))
    assert all(math.isfinite(g) and g > 0.0 for g in grad_norms)


def test_fno2d_resolution_invariance() -> None:
    torch.manual_seed(19)
    model = FNO2d(in_channels=5, out_channels=3, modes_x=4, modes_y=4, width=12, num_layers=2)
    model.eval()

    g32 = get_spectral_grid(32)
    g64 = get_spectral_grid(64)
    w32 = (np.sin(g32.x) * np.cos(2.0 * g32.y))[None, :, :].astype(np.float64)
    w64 = (np.sin(g64.x) * np.cos(2.0 * g64.y))[None, :, :].astype(np.float64)

    re = np.array([400.0], dtype=np.float64)
    kf = np.array([3.0], dtype=np.float64)

    with torch.no_grad():
        out32 = model(encode_pde_inputs(w32, re, kf))
        out64 = model(encode_pde_inputs(w64, re, kf))

    subsampled64 = out64[:, :, ::2, ::2]
    rel_diff = float(torch.linalg.norm(subsampled64 - out32) / torch.linalg.norm(out32))
    assert rel_diff < 1e-5


def test_residual_fno2d_zero_init_preserves_base_and_freezes_trunk() -> None:
    torch.manual_seed(23)
    base = FNO2d(in_channels=5, out_channels=3, modes_x=4, modes_y=4, width=10, num_layers=2)
    res_fno = ResidualFNO2d(base_model=base, modes_x=4, modes_y=4, width=8, num_layers=2)
    res_fno.eval()

    x = torch.randn(4, 5, 16, 16)
    with torch.no_grad():
        y_base = base(x)
        y_res = res_fno(x)
    assert float(torch.max(torch.abs(y_base - y_res)).item()) < 1e-6

    base_weights_before = [p.detach().clone() for p in res_fno.base_model.parameters()]
    y_target = y_base + 0.25 * torch.randn_like(y_base)
    trained_res = train_residual_fno_surrogate(
        base_model=base,
        x_fine=x,
        y_fine=y_target,
        config=TrainingConfig(epochs=10, batch_size=2, div_weight=0.0, curl_weight=0.0, seed=5),
        modes=4,
        width=8,
    )
    for p_before, p_after in zip(
        base_weights_before, trained_res.base_model.parameters(), strict=True
    ):
        assert torch.allclose(p_before, p_after)
    with torch.no_grad():
        y_after = trained_res(x)
    assert float(torch.mean((y_after - y_target) ** 2).item()) < float(
        torch.mean((y_base - y_target) ** 2).item()
    )


def test_spectral_physics_penalties_exact_vs_compressible() -> None:
    params = FlowParameters(reynolds=350.0, k_forcing=3)
    omega = generate_initial_vorticity(params, 32)
    u, v, _ = vorticity_to_velocity(omega)

    exact_tensor = stack_target_fields(u[None, :, :], v[None, :, :], omega[None, :, :])
    div_mse, curl_mse = spectral_physics_penalties(exact_tensor)
    assert float(div_mse.item()) < 1e-11
    assert float(curl_mse.item()) < 1e-11

    g = get_spectral_grid(32)
    u_bad = u + 0.5 * np.sin(2.0 * g.x + g.y)
    bad_tensor = stack_target_fields(u_bad[None, :, :], v[None, :, :], omega[None, :, :])
    div_bad, curl_bad = spectral_physics_penalties(bad_tensor)
    assert float(div_bad.item()) > 0.1
    assert float(curl_bad.item()) > 1e-3


def test_laplace_uq_precision_inverse_and_positive_definiteness() -> None:
    torch.manual_seed(31)
    model = FNO2d(modes_x=4, modes_y=4, width=10, num_layers=2)
    rng = np.random.default_rng(31)
    w0 = rng.normal(size=(12, 16, 16)).astype(np.float64)
    re = rng.uniform(150.0, 900.0, size=12).astype(np.float64)
    kf = rng.choice([2.0, 3.0, 4.0], size=12).astype(np.float64)
    x_tr = encode_pde_inputs(w0, re, kf)

    uq = LaplaceSpectralUQ(rff_dim=48, seed=31).fit(model, x_tr)
    prec = uq.precision_matrix
    cov = uq.covariance_matrix

    ident = prec @ cov
    assert np.allclose(ident, np.eye(48), atol=1e-10)
    eigvals = np.linalg.eigvalsh(cov)
    assert float(np.min(eigvals)) > 0.0


def test_laplace_uq_monotonicity_training_vs_ood() -> None:
    torch.manual_seed(37)
    model = FNO2d(modes_x=4, modes_y=4, width=10, num_layers=2)

    train_params = [
        FlowParameters(reynolds=200.0 + 35.0 * i, k_forcing=2 + (i % 3)) for i in range(20)
    ]
    w_tr = np.stack([generate_initial_vorticity(p, 16) for p in train_params], axis=0)
    x_tr = encode_pde_inputs(
        w_tr,
        np.array([p.reynolds for p in train_params], dtype=np.float64),
        np.array([float(p.k_forcing) for p in train_params], dtype=np.float64),
    )
    uq = LaplaceSpectralUQ(rff_dim=64, lengthscale=1.5, seed=37).fit(model, x_tr)

    near_ood = [FlowParameters(reynolds=1450.0, k_forcing=5, shear_amplitude=2.1) for _ in range(4)]
    far_ood = [FlowParameters(reynolds=3200.0, k_forcing=7, shear_amplitude=2.9) for _ in range(4)]

    x_near = encode_pde_inputs(
        np.stack([generate_initial_vorticity(p, 16) for p in near_ood], axis=0),
        np.array([p.reynolds for p in near_ood], dtype=np.float64),
        np.array([float(p.k_forcing) for p in near_ood], dtype=np.float64),
    )
    x_far = encode_pde_inputs(
        np.stack([generate_initial_vorticity(p, 16) for p in far_ood], axis=0),
        np.array([p.reynolds for p in far_ood], dtype=np.float64),
        np.array([float(p.k_forcing) for p in far_ood], dtype=np.float64),
    )

    var_tr = float(np.mean(uq.predictive_variance(model, x_tr)))
    var_near = float(np.mean(uq.predictive_variance(model, x_near)))
    var_far = float(np.mean(uq.predictive_variance(model, x_far)))

    assert var_near > var_tr
    assert var_far > var_near


def test_laplace_uq_unfitted_raises_runtime_error() -> None:
    model = FNO2d(modes_x=4, modes_y=4, width=8, num_layers=1)
    uq = LaplaceSpectralUQ()
    x = torch.randn(2, 5, 16, 16)
    with pytest.raises(RuntimeError, match="fitted"):
        _ = uq.embed(model, x)
    with pytest.raises(RuntimeError, match="fitted"):
        _ = uq.precision_matrix


def test_quantize_model_int8_discrete_levels_and_immutability() -> None:
    torch.manual_seed(41)
    model = FNO2d(modes_x=4, modes_y=4, width=10, num_layers=2)
    orig_first = next(model.parameters()).detach().clone()

    q_model = quantize_model_int8(model, num_bits=8, shared_global_scale=True)
    assert torch.allclose(next(model.parameters()), orig_first)

    all_q_vals = torch.cat([p.detach().flatten() for p in q_model.parameters()])
    unique_levels = torch.unique(torch.round(all_q_vals * 1e6))
    assert int(unique_levels.numel()) <= 255
    assert not torch.allclose(next(q_model.parameters()), orig_first)

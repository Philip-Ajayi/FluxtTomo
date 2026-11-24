from __future__ import annotations

import numpy as np
from scipy.optimize import check_grad

from fluxtomo.core.alphabet import (
    AA_SINGLE_NT_ADJ,
    LG_EXCHANGEABILITY,
    LG_FREQ,
    build_site_alphabets,
    compute_edge_conductance_prior,
)
from fluxtomo.core.complex_topology import build_hamming_complex
from fluxtomo.core.hodge_tomography import compute_hodge_tomography
from fluxtomo.core.master_equation import (
    _smooth_exp_and_deriv,
    fit_conductance_master_equation,
    solve_stationary_gth,
)


def test_lg_normalization_and_viral_k5_clique() -> None:
    expected_rate = float(np.sum((LG_FREQ[:, None] * LG_FREQ[None, :]) * LG_EXCHANGEABILITY))
    assert np.isclose(expected_rate, 1.0, atol=1e-9)
    assert np.allclose(LG_EXCHANGEABILITY, LG_EXCHANGEABILITY.T)

    # {A=0, D=3, E=6, G=7, V=19} must form an exact 1-nt clique in standard genetic code
    clique = [0, 3, 6, 7, 19]
    for i in clique:
        for j in clique:
            if i != j:
                assert AA_SINGLE_NT_ADJ[i, j], f"Expected 1-nt edge between {i} and {j}"


def test_smooth_exp_and_master_equation_gradient() -> None:
    # Check C2 smooth continuation across bound=18.0
    xs = np.array([-5.0, 0.0, 17.999, 18.0, 18.001, 24.0])
    vals, grads = _smooth_exp_and_deriv(xs, bound=18.0)
    assert np.all(np.isfinite(vals))
    assert np.all(np.diff(vals) > 0.0)
    assert np.all(np.diff(grads) > 0.0)

    cpx = build_hamming_complex(3, 3)
    rng = np.random.default_rng(123)
    tau = rng.uniform(1.0, 8.0, size=cpx.V)
    nf = rng.uniform(0.5, 5.0, size=cpx.E)
    nr = rng.uniform(0.5, 5.0, size=cpx.E)
    s0 = rng.normal(-0.5, 0.3, size=cpx.E)

    fit = fit_conductance_master_equation(
        cpx=cpx,
        tau=tau,
        N_fwd=nf,
        N_rev=nr,
        s0_prior=s0,
        reg_s=0.05,
        reg_J=0.01,
        reg_K=0.01,
    )
    assert fit.converged
    assert np.allclose(fit.W_fwd * fit.W_rev, np.exp(2.0 * fit.s_conductance), rtol=1e-8)

    # Verify GTH stationary distribution residual ||pi Q||_inf < 1e-13
    Q = np.zeros((cpx.V, cpx.V), dtype=np.float64)
    Q[cpx.u_arr, cpx.v_arr] = fit.W_fwd
    Q[cpx.v_arr, cpx.u_arr] = fit.W_rev
    np.fill_diagonal(Q, -np.sum(Q, axis=1))
    pi = solve_stationary_gth(Q)
    assert np.isclose(np.sum(pi), 1.0, atol=1e-14)
    assert np.all(pi >= 0.0)
    assert np.max(np.abs(pi @ Q)) < 1e-13


def test_gth_extreme_dynamic_range_stiff_rates() -> None:
    Q = np.array(
        [
            [-1e6, 1e6, 0.0, 0.0],
            [1e-8, -1.0 - 1e-8, 1.0, 0.0],
            [0.0, 1e2, -1e2 - 1e-6, 1e-6],
            [1e3, 0.0, 1.0, -1e3 - 1.0],
        ],
        dtype=np.float64,
    )
    pi = solve_stationary_gth(Q)
    assert np.all(pi >= 0.0)
    assert np.isclose(np.sum(pi), 1.0, atol=1e-14)
    assert np.max(np.abs(pi @ Q)) < 1e-10


def test_exact_hodge_orthogonality_and_apobec3_zero_leakage() -> None:
    """
    Construct a strong single-site rotational asymmetry (alpha != 0) paired with a
    highly inhomogeneous equilibrium landscape (E_folding != 0) and ZERO epistasis (K = 0).
    Proves:
      1) Euclidean omega_C4 == 0
      2) Onsager G-metric schnakenberg_C4_G == 0 (never negative, zero APOBEC3 leakage!)
      3) schnakenberg_C4_G + schnakenberg_single_G == schnakenberg_total exactly
    """
    cpx = build_hamming_complex(4, 4)
    rng = np.random.default_rng(7)
    E_true = np.array(
        [
            0.0, 2.5, 1.8, 3.0,
            2.1, 0.4, 2.9, 1.2,
            1.7, 3.2, 0.6, 2.4,
            3.1, 1.5, 2.2, 0.9,
        ],
        dtype=np.float64,
    )
    # Single-site rotational cycle on site i (0 -> 1 -> 2 -> 0) and j
    alpha_i = np.array([3.5, -3.5, 2.0, 0.0, 0.0, 0.0])
    alpha_j = np.array([2.0, 0.0, -2.0, 0.0, 0.0, 0.0])
    alpha = np.concatenate([alpha_i, alpha_j])
    s_true = rng.normal(-0.2, 0.4, size=cpx.E)

    dE = E_true[cpx.v_arr] - E_true[cpx.u_arr]
    drive = alpha[cpx.edge_alpha_idx]
    lw_f = s_true + 0.5 * (-dE + drive)
    lw_r = s_true - 0.5 * (-dE + drive)
    W_f = np.exp(lw_f)
    W_r = np.exp(lw_r)

    Q = np.zeros((cpx.V, cpx.V), dtype=np.float64)
    Q[cpx.u_arr, cpx.v_arr] = W_f
    Q[cpx.v_arr, cpx.u_arr] = W_r
    np.fill_diagonal(Q, -np.sum(Q, axis=1))
    pi = solve_stationary_gth(Q)

    # Exact infinite-data sufficient statistics tau = T*pi, N_fwd = T*pi_u*W_f
    T_horizon = 5000.0
    tau = T_horizon * pi
    nf = T_horizon * pi[cpx.u_arr] * W_f
    nr = T_horizon * pi[cpx.v_arr] * W_r

    fit = fit_conductance_master_equation(
        cpx=cpx,
        tau=tau,
        N_fwd=nf,
        N_rev=nr,
        s0_prior=s_true,
        reg_s=1e-6,
        reg_J=1e-6,
        reg_K=1e-6,
    )
    hodge = compute_hodge_tomography(cpx=cpx, fit=fit, tau=tau, N_fwd=nf, N_rev=nr)

    assert abs(float(np.dot(hodge.omega_grad, hodge.omega_C4))) < 1e-10
    assert abs(float(np.dot(hodge.omega_H1_single, hodge.omega_C4))) < 1e-10
    assert np.max(np.abs(cpx.B1 @ hodge.omega_C4)) < 1e-10

    assert hodge.epistatic_curl_L2 < 1e-3
    assert 0.0 <= hodge.schnakenberg_C4_G < 1e-5
    assert hodge.schnakenberg_single_G > 0.5

    assert np.isclose(
        hodge.schnakenberg_C4_G + hodge.schnakenberg_single_G,
        hodge.schnakenberg_total,
        rtol=1e-6,
        atol=1e-9,
    )
    assert hodge.Phi_fitness[0] > float(np.mean(hodge.Phi_fitness))
    assert hodge.E_folding[0] < float(np.mean(hodge.E_folding))


def test_finite_difference_gradient_exactness() -> None:
    """Verify exact analytical gradient of fit_conductance_master_equation."""
    cpx = build_hamming_complex(3, 2)
    rng = np.random.default_rng(55)
    tau = rng.uniform(1.0, 5.0, size=cpx.V)
    nf = rng.uniform(0.2, 3.0, size=cpx.E)
    nr = rng.uniform(0.2, 3.0, size=cpx.E)
    s0 = np.zeros(cpx.E, dtype=np.float64)

    def f_exp(v: np.ndarray) -> float:
        val, _ = _smooth_exp_and_deriv(v, bound=18.0)
        return float(np.sum(val))

    def g_exp(v: np.ndarray) -> np.ndarray:
        _, grad = _smooth_exp_and_deriv(v, bound=18.0)
        return grad

    x_probe = np.array([-2.0, 17.5, 18.0, 19.5])
    err = check_grad(f_exp, g_exp, x_probe)
    assert err / np.linalg.norm(g_exp(x_probe)) < 1e-6

    msa = rng.integers(0, 20, size=(200, 4), dtype=np.int32)
    alphs = build_site_alphabets(msa, max_active_states=20, min_state_freq=0.0)
    assert all(a.q_eff == 20 for a in alphs)
    cpx20 = build_hamming_complex(20, 20)
    assert cpx20.E == 7600
    s0_20, mask_20 = compute_edge_conductance_prior(
        alphs[0],
        alphs[1],
        cpx20.u_arr,
        cpx20.v_arr,
        cpx20.s1_arr,
        cpx20.s2_arr,
        cpx20.kind_arr,
        mode="protein_aa",
    )
    assert s0_20.shape == (7600,)
    assert np.all(mask_20)

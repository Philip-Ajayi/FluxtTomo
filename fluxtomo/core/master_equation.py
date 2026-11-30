from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

from fluxtomo.core.complex_topology import HammingComplex


@dataclass(frozen=True)
class MasterEquationFit:
    """Result of inverting the conductance-parameterized Hamming-1 CTMC."""

    s_conductance: np.ndarray
    pot_energy: np.ndarray
    alpha_site: np.ndarray
    K_epistatic: np.ndarray
    W_fwd: np.ndarray
    W_rev: np.ndarray
    omega: np.ndarray
    stationary_pi: np.ndarray
    nll: float
    converged: bool
    n_iter: int


def _smooth_exp_and_deriv(
    x: np.ndarray,
    bound: float = 18.0,
) -> tuple[np.ndarray, np.ndarray]:
    """C2-smooth, strictly convex continuation of exp(x) above the bound."""
    value = np.empty_like(x, dtype=np.float64)
    gradient = np.empty_like(x, dtype=np.float64)
    low = x <= bound
    if np.any(low):
        clipped = np.maximum(x[low], -700.0)
        exponential = np.exp(clipped)
        value[low] = exponential
        gradient[low] = exponential
    high = ~low
    if np.any(high):
        exp_bound = float(np.exp(bound))
        delta = x[high] - bound
        value[high] = exp_bound * (1.0 + delta + 0.5 * delta * delta)
        gradient[high] = exp_bound * (1.0 + delta)
    return value, gradient


def solve_stationary_gth(Q: np.ndarray) -> np.ndarray:
    """Grassmann-Taksar-Heyman elimination for a CTMC stationary distribution."""
    n_states = Q.shape[0]
    A = np.maximum(Q.astype(np.float64, copy=True), 0.0)
    np.fill_diagonal(A, 0.0)

    for n in range(n_states - 1, 0, -1):
        subtotal = float(np.sum(A[n, :n]))
        if subtotal > 0.0:
            A[:n, :n] += np.outer(A[:n, n], A[n, :n]) / subtotal
        else:
            damped = Q.copy()
            damped += 1e-12 * (1.0 / n_states - np.eye(n_states))
            matrix = damped.T.copy()
            matrix[-1, :] = 1.0
            rhs = np.zeros(n_states, dtype=np.float64)
            rhs[-1] = 1.0
            fallback = np.maximum(np.linalg.solve(matrix, rhs), 0.0)
            total = float(np.sum(fallback))
            return (
                fallback / total
                if total > 0.0
                else np.full(n_states, 1.0 / n_states)
            )

    stationary = np.zeros(n_states, dtype=np.float64)
    stationary[0] = 1.0
    for n in range(1, n_states):
        subtotal = float(np.sum(A[n, :n]))
        if subtotal <= 0.0:
            stationary[n] = 0.0
        else:
            stationary[n] = float(np.dot(stationary[:n], A[:n, n])) / subtotal
        maximum = float(np.max(stationary[: n + 1]))
        if maximum > 0.0:
            stationary[: n + 1] /= maximum

    total = float(np.sum(stationary))
    if total <= 0.0 or not np.isfinite(total):
        return np.full(n_states, 1.0 / n_states, dtype=np.float64)
    return stationary / total


def fit_conductance_master_equation(
    cpx: HammingComplex,
    tau: np.ndarray,
    N_fwd: np.ndarray,
    N_rev: np.ndarray,
    s0_prior: np.ndarray,
    edge_active_mask: np.ndarray | None = None,
    reg_s: float = 0.05,
    reg_J: float = 0.01,
    reg_K: float = 0.015,
    reg_K_l1: float = 0.0,
    exp_smooth_bound: float = 18.0,
    maxiter: int = 800,
    init_fit: MasterEquationFit | None = None,
) -> MasterEquationFit:
    """Fit the globally convex conductance-parameterized Hamming-1 CTMC."""
    V, E, n_alpha = cpx.V, cpx.E, cpx.n_alpha
    u_arr, v_arr = cpx.u_arr, cpx.v_arr
    edge_alpha_idx, alpha_masks = cpx.edge_alpha_idx, cpx.alpha_masks

    tau = np.asarray(tau, dtype=np.float64)
    N_fwd = np.asarray(N_fwd, dtype=np.float64)
    N_rev = np.asarray(N_rev, dtype=np.float64)
    s0_prior = np.asarray(s0_prior, dtype=np.float64)
    if (
        tau.shape != (V,)
        or N_fwd.shape != (E,)
        or N_rev.shape != (E,)
        or s0_prior.shape != (E,)
    ):
        raise ValueError("Input array dimensions do not match HammingComplex (V, E).")

    reg_s_vec = (
        np.full(E, reg_s, dtype=np.float64)
        if edge_active_mask is None
        else np.where(edge_active_mask, reg_s, reg_s * 100.0)
    )
    reg_alpha = min(reg_K, 0.02)
    edge_l1_vec = reg_K_l1 * np.sqrt(np.maximum(N_fwd + N_rev, 0.0) + 1.0)
    tau_u, tau_v = tau[u_arr], tau[v_arr]

    off_pot = E
    off_alpha = E + V
    off_K = E + V + n_alpha
    dim = off_K + E

    def unpack(theta: np.ndarray):
        conductance = theta[:off_pot]
        potential = theta[off_pot:off_alpha]
        alpha = theta[off_alpha:off_K]
        epistatic = theta[off_K:].copy()
        for mask in alpha_masks:
            epistatic[mask] -= epistatic[mask].mean()
        delta_energy = potential[v_arr] - potential[u_arr]
        drive = alpha[edge_alpha_idx] + epistatic
        half_force = 0.5 * (-delta_energy + drive)
        log_forward = conductance + half_force
        log_reverse = conductance - half_force
        return (
            conductance,
            potential,
            alpha,
            epistatic,
            log_forward,
            log_reverse,
        )

    def objective_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        conductance, potential, alpha, epistatic, log_f, log_r = unpack(theta)
        rate_f, deriv_f = _smooth_exp_and_deriv(log_f, exp_smooth_bound)
        rate_r, deriv_r = _smooth_exp_and_deriv(log_r, exp_smooth_bound)

        nll = float(
            np.sum(tau_u * rate_f + tau_v * rate_r - N_fwd * log_f - N_rev * log_r)
        )
        diff_s = conductance - s0_prior
        eps_k = 0.05
        if reg_K_l1 > 0.0:
            abs_k = np.abs(epistatic)
            hub_k = np.where(
                abs_k <= eps_k,
                0.5 * (epistatic * epistatic) / eps_k,
                abs_k - 0.5 * eps_k,
            )
            dhub_k = np.where(
                abs_k <= eps_k,
                epistatic / eps_k,
                np.sign(epistatic),
            )
            reg_k_l1_val = float(np.sum(edge_l1_vec * hub_k))
            grad_k_l1 = edge_l1_vec * dhub_k
        else:
            reg_k_l1_val = 0.0
            grad_k_l1 = 0.0

        regularization = (
            0.5 * float(np.sum(reg_s_vec * diff_s * diff_s))
            + 0.5 * reg_J * float(np.sum(potential * potential))
            + 0.5
            * (reg_alpha * float(np.sum(alpha * alpha)) + reg_K * float(np.sum(epistatic * epistatic)))
            + reg_k_l1_val
        )

        d_log_f = tau_u * deriv_f - N_fwd
        d_log_r = tau_v * deriv_r - N_rev
        grad_s = d_log_f + d_log_r + reg_s_vec * diff_s
        d_half_force = 0.5 * (d_log_f - d_log_r)

        grad_potential = np.zeros(V, dtype=np.float64)
        np.add.at(grad_potential, v_arr, -d_half_force)
        np.add.at(grad_potential, u_arr, d_half_force)
        grad_potential += reg_J * potential

        grad_alpha = np.zeros(n_alpha, dtype=np.float64)
        np.add.at(grad_alpha, edge_alpha_idx, d_half_force)
        grad_alpha += reg_alpha * alpha

        grad_epistatic = d_half_force + reg_K * epistatic + grad_k_l1
        for mask in alpha_masks:
            grad_epistatic[mask] -= grad_epistatic[mask].mean()

        return nll + regularization, np.concatenate(
            [grad_s, grad_potential, grad_alpha, grad_epistatic]
        )

    if init_fit is not None:
        initial = np.concatenate(
            [
                init_fit.s_conductance,
                init_fit.pot_energy,
                init_fit.alpha_site,
                init_fit.K_epistatic,
            ]
        ).astype(np.float64, copy=True)
    else:
        initial = np.zeros(dim, dtype=np.float64)
        initial[:off_pot] = s0_prior
        total_tau = float(np.sum(tau))
        if total_tau > 0.0:
            empirical_pi = (tau + 1e-3 * (total_tau / V)) / (
                total_tau + 1e-3 * total_tau
            )
            initial_potential = -np.log(empirical_pi)
            initial_potential -= float(np.mean(initial_potential))
            initial[off_pot:off_alpha] = initial_potential

    result = minimize(
        objective_and_grad,
        initial,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": maxiter, "ftol": 1e-14, "gtol": 1e-7},
    )
    conductance, potential, alpha, epistatic, log_f, log_r = unpack(result.x)
    potential = potential - float(np.mean(potential))
    forward = np.exp(np.clip(log_f, -45.0, 45.0))
    reverse = np.exp(np.clip(log_r, -45.0, 45.0))
    omega = log_f - log_r

    generator = np.zeros((V, V), dtype=np.float64)
    generator[u_arr, v_arr] = forward
    generator[v_arr, u_arr] = reverse
    np.fill_diagonal(generator, -np.sum(generator, axis=1))
    stationary = solve_stationary_gth(generator)

    return MasterEquationFit(
        s_conductance=conductance,
        pot_energy=potential,
        alpha_site=alpha,
        K_epistatic=epistatic,
        W_fwd=forward,
        W_rev=reverse,
        omega=omega,
        stationary_pi=stationary,
        nll=float(result.fun),
        converged=bool(result.success),
        n_iter=int(result.nit),
    )

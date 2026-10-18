from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.linalg import eigsh

from fluxtomo.core.complex_topology import HammingComplex
from fluxtomo.core.master_equation import MasterEquationFit


@dataclass(frozen=True)
class HodgeTomographyResult:
    """Orthogonal and Onsager G-weighted Hodge tomography of a fitted master equation."""

    Phi_fitness: np.ndarray
    E_folding: np.ndarray
    omega_grad: np.ndarray
    omega_H1_single: np.ndarray
    omega_C4: np.ndarray
    c4_circulations: np.ndarray
    J_ness: np.ndarray
    G_conductance: np.ndarray
    schnakenberg_total: float
    schnakenberg_C4_G: float
    schnakenberg_single_G: float
    epistatic_curl_L2: float
    single_site_curl_L2: float
    valley_bottleneck_score: float
    viable_betti_1: int
    flux_directionality: float


def _closed_form_laplacian_pinv(
    cpx: HammingComplex,
    r_vec: np.ndarray,
) -> np.ndarray:
    """Apply the exact product-graph Laplacian pseudoinverse in O(V)."""
    qi, qj = cpx.q_i, cpx.q_j
    residual = r_vec.reshape(qi, qj)
    row_mean = residual.mean(axis=1, keepdims=True)
    col_mean = residual.mean(axis=0, keepdims=True)
    denominator = float(qi + qj)
    potential = (
        residual / denominator
        + (1.0 / qi - 1.0 / denominator) * row_mean
        + (1.0 / qj - 1.0 / denominator) * col_mean
    )
    potential -= float(np.mean(potential))
    return potential.ravel()


def _log_mean_flux_conductance(
    flux_forward: np.ndarray,
    flux_reverse: np.ndarray,
) -> np.ndarray:
    """Compute the logarithmic mean conductance with a stable near-equilibrium limit."""
    forward = np.maximum(flux_forward, 1e-300)
    reverse = np.maximum(flux_reverse, 1e-300)
    difference = forward - reverse
    ratio = forward / reverse
    near_equilibrium = np.abs(ratio - 1.0) < 1e-6
    conductance = np.empty_like(difference, dtype=np.float64)
    if np.any(near_equilibrium):
        average = 0.5 * (forward[near_equilibrium] + reverse[near_equilibrium])
        conductance[near_equilibrium] = np.maximum(average, 1e-300)
    far_from_equilibrium = ~near_equilibrium
    if np.any(far_from_equilibrium):
        log_ratio = np.log(ratio[far_from_equilibrium])
        conductance[far_from_equilibrium] = np.maximum(
            difference[far_from_equilibrium] / log_ratio,
            1e-300,
        )
    return conductance


def _compute_valley_bottleneck_and_betti1(
    cpx: HammingComplex,
    tau: np.ndarray,
    N_fwd: np.ndarray,
    N_rev: np.ndarray,
    pi: np.ndarray,
    W_fwd: np.ndarray,
    W_rev: np.ndarray,
    tau_viable_min: float,
    min_edge_count: float,
) -> tuple[float, int]:
    """Estimate pathway bottlenecks and the first Betti number of the viable subcomplex."""
    V, E = cpx.V, cpx.E
    qj = cpx.q_j
    u_arr, v_arr = cpx.u_arr, cpx.v_arr

    total_tau = max(float(tau.sum()), 1e-12)
    activity = np.sqrt(np.maximum(pi, 0.0) * np.maximum(tau / total_tau, 0.0))
    top_nodes = np.argsort(-activity)[: min(V, 8)]

    edge_capacity = np.sqrt(
        np.maximum(pi[u_arr] * W_fwd, 0.0)
        * np.maximum(pi[v_arr] * W_rev, 0.0)
    )
    capacity = np.zeros((V, V), dtype=np.float64)
    capacity[u_arr, v_arr] = edge_capacity
    capacity[v_arr, u_arr] = edge_capacity

    max_bottleneck = 0.0
    for index_1, node_1 in enumerate(top_nodes):
        a1, c1 = divmod(int(node_1), qj)
        for node_2 in top_nodes[index_1 + 1:]:
            a2, c2 = divmod(int(node_2), qj)
            if a1 == a2 or c1 == c2:
                continue
            bridge_1 = a2 * qj + c1
            bridge_2 = a1 * qj + c2
            path_1 = min(capacity[node_1, bridge_1], capacity[bridge_1, node_2])
            path_2 = min(capacity[node_1, bridge_2], capacity[bridge_2, node_2])
            best_bridge = max(path_1, path_2)
            reference = min(
                float(np.max(capacity[node_1])),
                float(np.max(capacity[node_2])),
            )
            if reference > 1e-12 and activity[node_1] > 0.02 and activity[node_2] > 0.02:
                score = max(0.0, min(1.0, 1.0 - best_bridge / reference))
                max_bottleneck = max(max_bottleneck, score)

    active_vertices = tau > tau_viable_min
    edge_observations = N_fwd + N_rev
    viable_edges = np.where(
        active_vertices[u_arr]
        & active_vertices[v_arr]
        & (edge_observations >= min_edge_count)
    )[0]
    if viable_edges.size < 4:
        return float(max_bottleneck), 0

    edge_map = np.full(E, -1, dtype=np.int32)
    edge_map[viable_edges] = np.arange(viable_edges.size, dtype=np.int32)
    incidence = cpx.B1[:, viable_edges].toarray()
    boundary_columns: list[np.ndarray] = []

    if cpx.c3_edges.shape[0]:
        mapped_triangles = edge_map[cpx.c3_edges]
        keep = np.all(mapped_triangles >= 0, axis=1)
        for row in mapped_triangles[keep]:
            column = np.zeros(viable_edges.size, dtype=np.float64)
            column[row[0]] = 1.0
            column[row[1]] = 1.0
            column[row[2]] = -1.0
            boundary_columns.append(column)

    if cpx.c4_edges.shape[0]:
        mapped_squares = edge_map[cpx.c4_edges]
        keep = np.all(mapped_squares >= 0, axis=1)
        for row, signs in zip(mapped_squares[keep], cpx.c4_signs[keep]):
            column = np.zeros(viable_edges.size, dtype=np.float64)
            for index in range(4):
                column[row[index]] = signs[index]
            boundary_columns.append(column)

    hodge_laplacian = incidence.T @ incidence
    if boundary_columns:
        boundary = np.column_stack(boundary_columns)
        hodge_laplacian += boundary @ boundary.T

    n_edges = viable_edges.size
    if n_edges <= 320:
        eigenvalues = np.linalg.eigvalsh(hodge_laplacian)
        betti_1 = int(np.sum(eigenvalues < 1e-8))
    else:
        requested = min(32, n_edges - 2)
        eigenvalues = eigsh(
            hodge_laplacian,
            k=requested,
            sigma=-1e-6,
            which="LM",
            return_eigenvectors=False,
        )
        betti_1 = int(np.sum(np.abs(eigenvalues) < 1e-7))
    return float(max_bottleneck), betti_1


def compute_hodge_tomography(
    cpx: HammingComplex,
    fit: MasterEquationFit,
    tau: np.ndarray,
    N_fwd: np.ndarray,
    N_rev: np.ndarray,
    tau_viable_min: float = 1e-3,
    min_edge_count: float = 0.5,
) -> HodgeTomographyResult:
    """Compute Euclidean and Onsager-weighted Hodge decompositions and topology metrics."""
    omega = fit.omega
    pi = fit.stationary_pi
    forward = fit.W_fwd
    reverse = fit.W_rev

    residual = cpx.B1 @ omega
    fitness = _closed_form_laplacian_pinv(cpx, residual)
    folding_energy = -fitness
    gradient_force = cpx.B1.T @ fitness
    cyclic_force = omega - gradient_force

    single_site_force = np.empty_like(omega)
    block_i = cyclic_force[:cpx.n_edges_i].reshape(cpx.q_j, cpx.n_pairs_i)
    mean_i = np.mean(block_i, axis=0, keepdims=True)
    single_site_force[:cpx.n_edges_i] = np.broadcast_to(mean_i, block_i.shape).ravel()

    block_j = cyclic_force[cpx.n_edges_i:].reshape(cpx.q_i, cpx.n_pairs_j)
    mean_j = np.mean(block_j, axis=0, keepdims=True)
    single_site_force[cpx.n_edges_i:] = np.broadcast_to(mean_j, block_j.shape).ravel()
    c4_force = cyclic_force - single_site_force

    circulations = np.sum(omega[cpx.c4_edges] * cpx.c4_signs, axis=1)

    flux_forward = pi[cpx.u_arr] * forward
    flux_reverse = pi[cpx.v_arr] * reverse
    net_flux = flux_forward - flux_reverse
    conductance = _log_mean_flux_conductance(flux_forward, flux_reverse)
    log_pi = np.log(np.maximum(pi, 1e-300))
    thermodynamic_force = omega - cpx.B1.T @ log_pi
    sigma_total = float(np.sum(conductance * thermodynamic_force * thermodynamic_force))

    single_basis = cpx.B_single
    weighted_basis = single_basis.multiply(conductance[:, None])
    metric = (single_basis.T @ weighted_basis).toarray()
    diagonal_scale = max(float(np.mean(np.diag(metric))), 1e-12)
    metric[np.diag_indices_from(metric)] += 1e-12 * diagonal_scale
    rhs = single_basis.T @ (conductance * thermodynamic_force)
    coefficients = np.linalg.solve(metric, rhs)
    thermodynamic_single = single_basis @ coefficients
    thermodynamic_c4 = thermodynamic_force - thermodynamic_single

    sigma_single = max(
        0.0,
        float(np.sum(conductance * thermodynamic_single * thermodynamic_single)),
    )
    sigma_c4 = max(
        0.0,
        float(np.sum(conductance * thermodynamic_c4 * thermodynamic_c4)),
    )

    valley_score, betti_1 = _compute_valley_bottleneck_and_betti1(
        cpx=cpx,
        tau=tau,
        N_fwd=N_fwd,
        N_rev=N_rev,
        pi=pi,
        W_fwd=forward,
        W_rev=reverse,
        tau_viable_min=tau_viable_min,
        min_edge_count=min_edge_count,
    )
    gross_flux = float(np.sum(flux_forward + flux_reverse))
    directionality = (
        float(np.sum(np.abs(net_flux))) / gross_flux
        if gross_flux > 1e-30
        else 0.0
    )

    return HodgeTomographyResult(
        Phi_fitness=fitness,
        E_folding=folding_energy,
        omega_grad=gradient_force,
        omega_H1_single=single_site_force,
        omega_C4=c4_force,
        c4_circulations=circulations,
        J_ness=net_flux,
        G_conductance=conductance,
        schnakenberg_total=sigma_total,
        schnakenberg_C4_G=sigma_c4,
        schnakenberg_single_G=sigma_single,
        epistatic_curl_L2=float(np.linalg.norm(c4_force)),
        single_site_curl_L2=float(np.linalg.norm(single_site_force)),
        valley_bottleneck_score=valley_score,
        viable_betti_1=betti_1,
        flux_directionality=directionality,
    )

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import csc_matrix, diags, eye
from scipy.sparse.linalg import eigsh

from fluxtomo.core.complex_topology import HammingComplex
from fluxtomo.core.master_equation import MasterEquationFit


@dataclass(frozen=True)
class HodgeTomographyResult:
    """
    Exact orthogonal & Onsager G-weighted Hodge tomography of a fitted pairwise master equation.

    Sign convention:
      - E_folding = -Phi_fitness (higher E_folding = destabilized/lethal; higher Phi_fitness = fit/stable)
      - omega_C4 is strictly orthogonal to both B1^T (potentials) and single-site asymmetries alpha
      - schnakenberg_C4_G >= 0 and schnakenberg_single_G >= 0 sum EXACTLY to schnakenberg_total
    """

    Phi_fitness: np.ndarray          # (V,) zero-mean equilibrium fitness potential (higher = fitter)
    E_folding: np.ndarray            # (V,) zero-mean equilibrium energy -Phi_fitness (lower = stable)
    omega_grad: np.ndarray           # (E,) conservative gradient force B1^T Phi_fitness
    omega_H1_single: np.ndarray      # (E,) harmonic single-site rotational force (APOBEC3/mutational)
    omega_C4: np.ndarray             # (E,) pure epistatic C4 curl force (orthogonal to grad + H1)
    c4_circulations: np.ndarray      # (F_C4,) gauge-invariant local curl (B2_C4^T omega)_f per square
    J_ness: np.ndarray               # (E,) steady-state probability flux pi_u W_uv - pi_v W_vu
    G_conductance: np.ndarray        # (E,) logarithmic mean Onsager flux conductance > 0
    schnakenberg_total: float        # >= 0 exact total entropy production rate
    schnakenberg_C4_G: float         # >= 0 strictly non-negative G-orthogonal epistatic EPR
    schnakenberg_single_G: float     # >= 0 strictly non-negative G-orthogonal single-site EPR
    epistatic_curl_L2: float         # ||omega_C4||_2
    single_site_curl_L2: float       # ||omega_H1_single||_2
    valley_bottleneck_score: float   # 1 - max_min_path_flux / endpoint_flux in [0, 1]
    viable_betti_1: int              # 1st Betti number of active viable subcomplex (sparse eigsh)
    flux_directionality: float       # ||J_ness||_1 / sum(pi_u W_uv + pi_v W_vu) in [0, 1]


def _closed_form_laplacian_pinv(cpx: HammingComplex, r_vec: np.ndarray) -> np.ndarray:
    """
    Exact O(V) pseudoinverse of the Cartesian-product graph Laplacian L(K_qi [] K_qj)
    applied to r_vec = B1 @ omega.
    """
    qi, qj = cpx.q_i, cpx.q_j
    R = r_vec.reshape(qi, qj)
    row_mean = R.mean(axis=1, keepdims=True)
    col_mean = R.mean(axis=0, keepdims=True)
    denom = float(qi + qj)
    F = R / denom + (1.0 / qi - 1.0 / denom) * row_mean + (1.0 / qj - 1.0 / denom) * col_mean
    F -= float(np.mean(F))
    return F.ravel()


def _log_mean_flux_conductance(f_fwd: np.ndarray, f_rev: np.ndarray) -> np.ndarray:
    """
    Exact logarithmic mean conductance G_e = (f_fwd - f_rev) / ln(f_fwd / f_rev) > 0,
    with Taylor expansion near equilibrium so J_ness = G * tilde_omega identically.
    """
    f1 = np.maximum(f_fwd, 1e-300)
    f2 = np.maximum(f_rev, 1e-300)
    diff = f1 - f2
    ratio = f1 / f2
    near_eq = np.abs(ratio - 1.0) < 1e-6
    G = np.empty_like(diff, dtype=np.float64)
    if np.any(near_eq):
        avg = 0.5 * (f1[near_eq] + f2[near_eq])
        G[near_eq] = np.maximum(avg, 1e-300)
    far = ~near_eq
    if np.any(far):
        log_r = np.log(ratio[far])
        G[far] = np.maximum(diff[far] / log_r, 1e-300)
    return G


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
    """
    1) Valley bottleneck score: detects epistatic fitness valleys between active non-adjacent
       genotypes (a,c) and (b,d) by comparing minimax intermediate bridge capacity against
       endpoint stationary edge turnover.
    2) Viable subcomplex Betti-1 via strictly sparse B1_v, B2_v, and Delta1_v (< 6 MB even at q=20).
    """
    V = cpx.V
    E = cpx.E
    qi, qj = cpx.q_i, cpx.q_j
    u_arr, v_arr = cpx.u_arr, cpx.v_arr

    activity = np.sqrt(np.maximum(pi, 0.0) * np.maximum(tau / max(float(tau.sum()), 1e-12), 0.0))
    top_k = min(V, 8)
    top_nodes = np.argsort(-activity)[:top_k]

    edge_cap = np.sqrt(np.maximum(pi[u_arr] * W_fwd, 0.0) * np.maximum(pi[v_arr] * W_rev, 0.0))
    cap_mat = np.zeros((V, V), dtype=np.float64)
    cap_mat[u_arr, v_arr] = edge_cap
    cap_mat[v_arr, u_arr] = edge_cap

    max_bottleneck = 0.0
    for idx1 in range(len(top_nodes)):
        n1 = int(top_nodes[idx1])
        a1, c1 = divmod(n1, qj)
        for idx2 in range(idx1 + 1, len(top_nodes)):
            n2 = int(top_nodes[idx2])
            a2, c2 = divmod(n2, qj)
            if a1 == a2 or c1 == c2:
                continue
            inter1 = a2 * qj + c1
            inter2 = a1 * qj + c2
            path1 = min(cap_mat[n1, inter1], cap_mat[inter1, n2])
            path2 = min(cap_mat[n1, inter2], cap_mat[inter2, n2])
            best_bridge = max(path1, path2)
            ref = min(float(np.max(cap_mat[n1])), float(np.max(cap_mat[n2])))
            if ref > 1e-12 and activity[n1] > 0.02 and activity[n2] > 0.02:
                score = max(0.0, min(1.0, 1.0 - best_bridge / ref))
                if score > max_bottleneck:
                    max_bottleneck = score

    # Strictly sparse viable subcomplex Betti-1
    active_v = tau > tau_viable_min
    edge_obs = N_fwd + N_rev
    viable_mask = active_v[u_arr] & active_v[v_arr] & (edge_obs >= min_edge_count)
    viable_e = np.where(viable_mask)[0]
    m = int(viable_e.size)
    if m < 4:
        return float(max_bottleneck), 0

    e_map = np.full(E, -1, dtype=np.int32)
    e_map[viable_e] = np.arange(m, dtype=np.int32)

    B1_v = cpx.B1[:, viable_e].tocsc()

    # Build sparse B2_v directly using COO triplets
    rows_list: list[np.ndarray] = []
    cols_list: list[np.ndarray] = []
    vals_list: list[np.ndarray] = []
    col_offset = 0

    if cpx.c3_edges.shape[0] > 0:
        c3_mapped = e_map[cpx.c3_edges]
        keep_c3 = np.all(c3_mapped >= 0, axis=1)
        valid_c3 = c3_mapped[keep_c3]
        n3 = valid_c3.shape[0]
        if n3 > 0:
            rows_list.append(valid_c3.ravel())
            cols_list.append(np.repeat(np.arange(n3, dtype=np.int32), 3))
            vals_list.append(np.tile(np.array([1.0, 1.0, -1.0]), n3))
            col_offset += n3

    if cpx.c4_edges.shape[0] > 0:
        c4_mapped = e_map[cpx.c4_edges]
        keep_c4 = np.all(c4_mapped >= 0, axis=1)
        valid_c4 = c4_mapped[keep_c4]
        valid_s4 = cpx.c4_signs[keep_c4]
        n4 = valid_c4.shape[0]
        if n4 > 0:
            rows_list.append(valid_c4.ravel())
            cols_list.append(np.repeat(np.arange(col_offset, col_offset + n4, dtype=np.int32), 4))
            vals_list.append(valid_s4.ravel())
            col_offset += n4

    Delta1_v = (B1_v.T @ B1_v).tocsc()
    if col_offset > 0:
        all_r = np.concatenate(rows_list)
        all_c = np.concatenate(cols_list)
        all_v = np.concatenate(vals_list)
        B2_v = csc_matrix((all_v, (all_r, all_c)), shape=(m, col_offset), dtype=np.float64)
        Delta1_v = (Delta1_v + (B2_v @ B2_v.T)).tocsc()

    if m <= 250:
        evals = np.linalg.eigvalsh(Delta1_v.toarray())
        betti_1 = int(np.sum(evals < 1e-8))
    else:
        # Sparse shift-invert spectral check around 0 without dense materialization
        k_req = min(24, m - 2)
        shifted = (Delta1_v + 1e-6 * eye(m, format="csc")).tocsc()
        try:
            evals = eigsh(Delta1_v, k=k_req, sigma=-1e-6, which="LM", return_eigenvectors=False)
            betti_1 = int(np.sum(np.abs(evals) < 1e-7))
        except Exception:
            # Fallback to rank estimation via sparse LU / smallest eigenvalues
            evals = eigsh(shifted, k=k_req, which="SM", return_eigenvectors=False)
            betti_1 = int(np.sum(np.abs(evals) < 2e-6))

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
    """
    Perform:
      1. Closed-form O(E) Euclidean Hodge decomposition:
           omega = omega_grad + omega_H1_single + omega_C4
      2. Exact Onsager G-metric Hodge decomposition of thermodynamic force tilde_omega:
           J_ness = G * tilde_omega,  tilde_omega = omega - B1^T ln(pi)
         giving strictly non-negative epistatic entropy production schnakenberg_C4_G >= 0.
      3. Gauge-invariant local C4 circulations, path-bottleneck valley score, and sparse Betti-1.
    """
    omega = fit.omega
    pi = fit.stationary_pi
    W_f = fit.W_fwd
    W_r = fit.W_rev

    r_vec = cpx.B1 @ omega
    Phi_fitness = _closed_form_laplacian_pinv(cpx, r_vec)
    E_folding = -Phi_fitness
    omega_grad = cpx.B1.T @ Phi_fitness

    omega_cyc = omega - omega_grad
    omega_H1_single = np.empty_like(omega)

    block_i = omega_cyc[: cpx.n_edges_i].reshape(cpx.q_j, cpx.n_pairs_i)
    mean_i = np.mean(block_i, axis=0, keepdims=True)
    omega_H1_single[: cpx.n_edges_i] = np.broadcast_to(mean_i, block_i.shape).ravel()

    block_j = omega_cyc[cpx.n_edges_i :].reshape(cpx.q_i, cpx.n_pairs_j)
    mean_j = np.mean(block_j, axis=0, keepdims=True)
    omega_H1_single[cpx.n_edges_i :] = np.broadcast_to(mean_j, block_j.shape).ravel()

    omega_C4 = omega_cyc - omega_H1_single
    c4_circulations = np.sum(omega[cpx.c4_edges] * cpx.c4_signs, axis=1)

    f_fwd = pi[cpx.u_arr] * W_f
    f_rev = pi[cpx.v_arr] * W_r
    J_ness = f_fwd - f_rev
    G = _log_mean_flux_conductance(f_fwd, f_rev)

    log_pi = np.log(np.maximum(pi, 1e-300))
    tilde_omega = omega - cpx.B1.T @ log_pi
    sigma_total = float(np.sum(G * tilde_omega * tilde_omega))

    B_s = cpx.B_single
    GB_s = diags(G, format="csc") @ B_s
    M_spd = (B_s.T @ GB_s).toarray()
    diag_scale = max(float(np.mean(np.diag(M_spd))), 1e-12)
    M_spd[np.diag_indices_from(M_spd)] += 1e-12 * diag_scale
    rhs_g = B_s.T @ (G * tilde_omega)
    coef_single = np.linalg.solve(M_spd, rhs_g)

    tilde_single = B_s @ coef_single
    tilde_C4 = tilde_omega - tilde_single

    sigma_single_G = max(0.0, float(np.sum(G * tilde_single * tilde_single)))
    sigma_C4_G = max(0.0, float(np.sum(G * tilde_C4 * tilde_C4)))

    valley_score, betti_1 = _compute_valley_bottleneck_and_betti1(
        cpx=cpx,
        tau=tau,
        N_fwd=N_fwd,
        N_rev=N_rev,
        pi=pi,
        W_fwd=W_f,
        W_rev=W_r,
        tau_viable_min=tau_viable_min,
        min_edge_count=min_edge_count,
    )

    gross_flux = float(np.sum(f_fwd + f_rev))
    flux_dir = float(np.sum(np.abs(J_ness))) / gross_flux if gross_flux > 1e-30 else 0.0

    return HodgeTomographyResult(
        Phi_fitness=Phi_fitness,
        E_folding=E_folding,
        omega_grad=omega_grad,
        omega_H1_single=omega_H1_single,
        omega_C4=omega_C4,
        c4_circulations=c4_circulations,
        J_ness=J_ness,
        G_conductance=G,
        schnakenberg_total=sigma_total,
        schnakenberg_C4_G=sigma_C4_G,
        schnakenberg_single_G=sigma_single_G,
        epistatic_curl_L2=float(np.linalg.norm(omega_C4)),
        single_site_curl_L2=float(np.linalg.norm(omega_H1_single)),
        valley_bottleneck_score=valley_score,
        viable_betti_1=betti_1,
        flux_directionality=flux_dir,
    )

from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from fluxtomo.core.alphabet import SiteAlphabet
from fluxtomo.core.rao_teh_numba import BinaryTreeArrays, CoupledBranchPaths


@dataclass
class GlobalKineticPLMResult:
    """
    Global L-site kinetic pseudolikelihood model eliminating transitive 1-2-3 confounding.
    Provides:
      - site_neighbors, coupling_pot_list, coupling_kin_list for coupled Rao-Teh Gibbs
      - direct_score_matrix (L x L) APC-corrected direct kinetic + potential coupling strength
      - pair_direct_scores (n_pairs,) directness score per screened pair
    """

    site_neighbors: list[np.ndarray]
    coupling_pot_list: list[np.ndarray]
    coupling_kin_list: list[np.ndarray]
    direct_score_matrix: np.ndarray
    pair_direct_scores: np.ndarray
    eff_base_Q_list: list[np.ndarray]


@nb.njit(cache=True)
def _extract_site_context_stats_njit(
    site: int,
    q: int,
    neighbors: np.ndarray,
    neigh_q: np.ndarray,
    neigh_q_offsets: np.ndarray,
    total_neigh_dim: int,
    n_nodes: int,
    root: int,
    L: int,
    parent: np.ndarray,
    branch_len: np.ndarray,
    node_states: np.ndarray,
    jump_offsets: np.ndarray,
    jump_times: np.ndarray,
    jump_to_state: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Walk the tree and collect exact piecewise-constant interval sufficient stats for site i
    paired with its active neighbor states {x_j(t)}:
      - ctx_neigh_states: (n_seg, n_neigh) local states of neighbors
      - ctx_site_state:   (n_seg,) local state of site i
      - ctx_dt:           (n_seg,) duration in continuous time
      - ctx_jump_to:      (n_seg,) -1 if interval ended without site i jumping, else new state
    """
    # Estimate max segments across all branches
    max_seg = n_nodes * 2 + jump_times.shape[0] + 512
    seg_neigh = np.empty((max_seg, neighbors.shape[0]), dtype=np.int16)
    seg_state = np.empty(max_seg, dtype=np.int16)
    seg_dt = np.empty(max_seg, dtype=np.float64)
    seg_jump = np.empty(max_seg, dtype=np.int16)

    n_neigh = neighbors.shape[0]
    ev_times = np.empty(1024, dtype=np.float64)
    ev_who = np.empty(1024, dtype=np.int32)  # -1 = self site, >=0 = neighbor index k
    ev_state = np.empty(1024, dtype=np.int16)
    cur_neigh = np.empty(n_neigh, dtype=np.int16)

    seg_cnt = 0
    for b in range(n_nodes):
        if b == root:
            continue
        p = parent[b]
        blen = branch_len[b]
        if blen <= 0.0:
            continue

        cur_s = node_states[p, site]
        n_ev = 0

        bs_self = b * L + site
        for ptr in range(jump_offsets[bs_self], jump_offsets[bs_self + 1]):
            if n_ev < 1024:
                ev_times[n_ev] = jump_times[ptr]
                ev_who[n_ev] = -1
                ev_state[n_ev] = jump_to_state[ptr]
                n_ev += 1

        for k in range(n_neigh):
            nb_site = neighbors[k]
            cur_neigh[k] = node_states[p, nb_site]
            bs_nb = b * L + nb_site
            for ptr in range(jump_offsets[bs_nb], jump_offsets[bs_nb + 1]):
                if n_ev < 1024:
                    ev_times[n_ev] = jump_times[ptr]
                    ev_who[n_ev] = k
                    ev_state[n_ev] = jump_to_state[ptr]
                    n_ev += 1

        for idx in range(1, n_ev):
            kt = ev_times[idx]
            kw = ev_who[idx]
            ks = ev_state[idx]
            j = idx - 1
            while j >= 0 and ev_times[j] > kt:
                ev_times[j + 1] = ev_times[j]
                ev_who[j + 1] = ev_who[j]
                ev_state[j + 1] = ev_state[j]
                j -= 1
            ev_times[j + 1] = kt
            ev_who[j + 1] = kw
            ev_state[j + 1] = ks

        t_prev = 0.0
        for e_ptr in range(n_ev + 1):
            t_cur = ev_times[e_ptr] if e_ptr < n_ev else blen
            dt = t_cur - t_prev
            is_self_jump = (e_ptr < n_ev) and (ev_who[e_ptr] == -1)

            if (dt > 1e-12 or is_self_jump) and seg_cnt < max_seg:
                for k in range(n_neigh):
                    seg_neigh[seg_cnt, k] = cur_neigh[k]
                seg_state[seg_cnt] = cur_s
                seg_dt[seg_cnt] = dt
                seg_jump[seg_cnt] = ev_state[e_ptr] if is_self_jump else -1
                seg_cnt += 1

            if e_ptr < n_ev:
                if ev_who[e_ptr] == -1:
                    cur_s = ev_state[e_ptr]
                else:
                    cur_neigh[ev_who[e_ptr]] = ev_state[e_ptr]
            t_prev = t_cur

    return (
        seg_neigh[:seg_cnt],
        seg_state[:seg_cnt],
        seg_dt[:seg_cnt],
        seg_jump[:seg_cnt],
    )


def fit_global_kinetic_plm(
    tree: BinaryTreeArrays,
    paths: CoupledBranchPaths | list[CoupledBranchPaths],
    alphabets: list[SiteAlphabet],
    base_Q_list: list[np.ndarray],
    screened_pairs: np.ndarray,
    screen_scores: np.ndarray,
    max_neighbors: int = 24,
    l1_reg: float = 0.025,
    l2_reg: float = 0.01,
) -> GlobalKineticPLMResult:
    """
    Fit sparse L-site conditional kinetic pseudolikelihood across all sites i = 0..L-1:
      ln Q_i(a -> b | x_{N(i)}) = ln base_Q_i(a->b)
                                  + 0.5 * (h_b - h_a) + alpha_{ab}
                                  + sum_{j in N(i)} [0.5*(J_{ij}(b, x_j) - J_{ij}(a, x_j))
                                                     + A_{ij}(a->b, x_j)]
    with smooth Huber-L1 + L2 regularization so indirect chains 1-2-3 are shrunk to zero.
    """
    path_list = paths if isinstance(paths, list) else [paths]
    inv_n_paths = 1.0 / float(max(len(path_list), 1))
    L = len(alphabets)
    # Build per-site top-max_neighbors adjacency list from screened pairs
    adj_lists: list[list[tuple[float, int]]] = [[] for _ in range(L)]
    for idx in range(screened_pairs.shape[0]):
        i = int(screened_pairs[idx, 0])
        j = int(screened_pairs[idx, 1])
        sc = float(screen_scores[idx])
        adj_lists[i].append((sc, j))
        adj_lists[j].append((sc, i))

    site_neighbors: list[np.ndarray] = []
    for i in range(L):
        adj_lists[i].sort(key=lambda x: -x[0])
        top_nb = [nb for _, nb in adj_lists[i][:max_neighbors]]
        site_neighbors.append(np.array(sorted(top_nb), dtype=np.int32))

    coupling_pot_list: list[np.ndarray] = []
    coupling_kin_list: list[np.ndarray] = []
    eff_base_Q_list: list[np.ndarray] = []
    raw_dir_strength = np.zeros((L, L), dtype=np.float64)

    for site in range(L):
        q = alphabets[site].q_eff
        neigh = site_neighbors[site]
        base_Q = base_Q_list[site]
        n_neigh = neigh.size
        if n_neigh == 0:
            coupling_pot_list.append(np.zeros((q, 0), dtype=np.float64))
            coupling_kin_list.append(np.zeros((q * q, 0), dtype=np.float64))
            eff_base_Q_list.append(base_Q.copy())
            continue

        neigh_q = np.array([alphabets[int(j)].q_eff for j in neigh], dtype=np.int32)
        neigh_q_offsets = np.zeros(n_neigh + 1, dtype=np.int32)
        np.cumsum(neigh_q, out=neigh_q_offsets[1:])
        tot_nq = int(neigh_q_offsets[-1])

        ctx_map: dict[bytes, int] = {}
        ctx_states_l: list[int] = []
        ctx_neigh_l: list[np.ndarray] = []
        ctx_dt_l: list[float] = []
        ctx_jumps_l: list[np.ndarray] = []

        for p_item in path_list:
            seg_neigh, seg_state, seg_dt, seg_jump = _extract_site_context_stats_njit(
                site=site,
                q=q,
                neighbors=neigh,
                neigh_q=neigh_q,
                neigh_q_offsets=neigh_q_offsets[:-1],
                total_neigh_dim=tot_nq,
                n_nodes=tree.n_nodes,
                root=tree.root,
                L=L,
                parent=tree.parent,
                branch_len=tree.branch_len,
                node_states=p_item.node_states,
                jump_offsets=p_item.jump_offsets,
                jump_times=p_item.jump_times,
                jump_to_state=p_item.jump_to_state,
            )
            for r_idx in range(seg_state.size):
                st = int(seg_state[r_idx])
                nb_row = seg_neigh[r_idx]
                key = bytes([st]) + nb_row.tobytes()
                cid = ctx_map.get(key)
                if cid is None:
                    cid = len(ctx_states_l)
                    ctx_map[key] = cid
                    ctx_states_l.append(st)
                    ctx_neigh_l.append(nb_row.copy())
                    ctx_dt_l.append(0.0)
                    ctx_jumps_l.append(np.zeros(q, dtype=np.float64))
                ctx_dt_l[cid] += float(seg_dt[r_idx]) * inv_n_paths
                jt = int(seg_jump[r_idx])
                if 0 <= jt < q and jt != st:
                    ctx_jumps_l[cid][jt] += inv_n_paths

        if not ctx_states_l:
            coupling_pot_list.append(np.zeros((q, tot_nq), dtype=np.float64))
            coupling_kin_list.append(np.zeros((q * q, tot_nq), dtype=np.float64))
            eff_base_Q_list.append(base_Q.copy())
            continue

        n_ctx = len(ctx_states_l)
        ctx_state = np.array(ctx_states_l, dtype=np.int32)
        ctx_neigh = np.vstack(ctx_neigh_l)  # (n_ctx, n_neigh)
        ctx_dt = np.array(ctx_dt_l, dtype=np.float64)  # (n_ctx,)
        ctx_jumps = np.vstack(ctx_jumps_l)  # (n_ctx, q)

        # Precompute offset index matrix (n_ctx, n_neigh) into 0..tot_nq-1
        ctx_col_idx = ctx_neigh.astype(np.int32) + neigh_q_offsets[:-1][None, :]
        # Base log rates: (q, q) off-diagonal
        log_base = np.log(np.maximum(base_Q, 1e-12))

        # Parameter vector: [h, single-site antisymmetric alpha, J, A]
        sz_h = q
        sz_alpha = q * (q - 1) // 2
        sz_J = q * tot_nq
        sz_A = sz_alpha * tot_nq
        dim = sz_h + sz_alpha + sz_J + sz_A

        pair_idx_map = {
            (u, v): idx
            for idx, (u, v) in enumerate((x, y) for x in range(q) for y in range(x + 1, q))
        }
        state_ctx_indices = [np.where(ctx_state == a)[0] for a in range(q)]
        state_ctx_data = []
        for a in range(q):
            c_idx = state_ctx_indices[a]
            if c_idx.size == 0:
                continue
            b_list = [b for b in range(q) if b != a]
            col_c = ctx_col_idx[c_idx]
            m = c_idx.size
            row_idx = np.repeat(np.arange(m, dtype=np.int32), n_neigh)
            S_a = csr_matrix(
                (np.ones(m * n_neigh, dtype=np.float64), (row_idx, col_c.ravel())),
                shape=(m, tot_nq),
            )
            b_arr = np.array(b_list, dtype=np.int32)
            alpha_idx_a = np.array(
                [pair_idx_map[(a, b)] if a < b else pair_idx_map[(b, a)] for b in b_list],
                dtype=np.int32,
            )
            alpha_sgn_a = np.array(
                [1.0 if a < b else -1.0 for b in b_list],
                dtype=np.float64,
            )
            dt_c = ctx_dt[c_idx]
            jmp_c = ctx_jumps[c_idx][:, b_arr]
            state_ctx_data.append((a, b_arr, alpha_idx_a, alpha_sgn_a, S_a, dt_c, jmp_c))

        eps_huber = 0.02
        off_J = sz_h + sz_alpha
        off_A = off_J + sz_J

        def plm_obj(theta: np.ndarray) -> tuple[float, np.ndarray]:
            h = theta[:sz_h]
            alpha_v = theta[sz_h:off_J]
            J = theta[off_J:off_A].reshape(q, tot_nq)
            A = theta[off_A:].reshape(sz_alpha, tot_nq)

            J_c = J.copy()
            A_c = A.copy()
            for k in range(n_neigh):
                s0, s1 = int(neigh_q_offsets[k]), int(neigh_q_offsets[k + 1])
                J_c[:, s0:s1] -= J_c[:, s0:s1].mean(axis=1, keepdims=True)
                A_c[:, s0:s1] -= A_c[:, s0:s1].mean(axis=1, keepdims=True)

            nll = 0.0
            g_h = np.zeros(q, dtype=np.float64)
            g_alpha = np.zeros(sz_alpha, dtype=np.float64)
            g_J = np.zeros((q, tot_nq), dtype=np.float64)
            g_A = np.zeros((sz_alpha, tot_nq), dtype=np.float64)

            for a, b_arr, alpha_idx_a, alpha_sgn_a, S_a, dt_c, jmp_c in state_ctx_data:
                J_sum_a = S_a @ J_c[a]
                J_b = S_a @ J_c[b_arr].T
                A_ab = (S_a @ A_c[alpha_idx_a].T) * alpha_sgn_a[None, :]

                lw = (
                    log_base[a, b_arr][None, :]
                    + 0.5 * (h[b_arr][None, :] - h[a])
                    + (alpha_sgn_a * alpha_v[alpha_idx_a])[None, :]
                    + 0.5 * (J_b - J_sum_a[:, None])
                    + A_ab
                )
                lw_safe = np.minimum(lw, 14.0)
                rates = np.exp(lw_safe)
                over = lw > 14.0
                if np.any(over):
                    dx = lw[over] - 14.0
                    e14 = np.exp(14.0)
                    rates[over] = e14 * (1.0 + dx + 0.5 * dx * dx)
                    d_rates = rates.copy()
                    d_rates[over] = e14 * (1.0 + dx)
                else:
                    d_rates = rates

                nll += float(np.sum(dt_c[:, None] * rates - jmp_c * lw))
                d_lw = dt_c[:, None] * d_rates - jmp_c

                d_lw_sum_b = np.sum(d_lw, axis=0)
                g_h[b_arr] += 0.5 * d_lw_sum_b
                g_h[a] -= 0.5 * float(np.sum(d_lw_sum_b))
                np.add.at(g_alpha, alpha_idx_a, alpha_sgn_a * d_lw_sum_b)

                d_J_sum_a = -0.5 * np.sum(d_lw, axis=1)
                g_J[a] += S_a.T @ d_J_sum_a
                g_J[b_arr] += 0.5 * (S_a.T @ d_lw).T
                g_A[alpha_idx_a] += (S_a.T @ (d_lw * alpha_sgn_a[None, :])).T

            abs_J = np.abs(J_c)
            hub_J = np.where(
                abs_J <= eps_huber,
                0.5 * (J_c * J_c) / eps_huber,
                abs_J - 0.5 * eps_huber,
            )
            dhub_J = np.where(
                abs_J <= eps_huber,
                J_c / eps_huber,
                np.sign(J_c),
            )

            abs_A = np.abs(A_c)
            hub_A = np.where(
                abs_A <= eps_huber,
                0.5 * (A_c * A_c) / eps_huber,
                abs_A - 0.5 * eps_huber,
            )
            dhub_A = np.where(
                abs_A <= eps_huber,
                A_c / eps_huber,
                np.sign(A_c),
            )

            reg = (
                0.5
                * l2_reg
                * float(
                    np.sum(h * h)
                    + np.sum(alpha_v * alpha_v)
                    + np.sum(J_c * J_c)
                    + np.sum(A_c * A_c)
                )
                + l1_reg * float(np.sum(hub_J) + 2.0 * np.sum(hub_A))
            )
            g_h += l2_reg * h
            g_alpha += l2_reg * alpha_v
            g_J += l2_reg * J_c + l1_reg * dhub_J
            g_A += l2_reg * A_c + 2.0 * l1_reg * dhub_A

            for k in range(n_neigh):
                s0, s1 = int(neigh_q_offsets[k]), int(neigh_q_offsets[k + 1])
                g_J[:, s0:s1] -= g_J[:, s0:s1].mean(axis=1, keepdims=True)
                g_A[:, s0:s1] -= g_A[:, s0:s1].mean(axis=1, keepdims=True)

            grad = np.concatenate([g_h, g_alpha, g_J.ravel(), g_A.ravel()])
            return nll + reg, grad

        res = minimize(
            plm_obj,
            np.zeros(dim, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 180, "ftol": 1e-8, "gtol": 1e-5},
        )
        J_fit = res.x[off_J:off_A].reshape(q, tot_nq)
        A_fit = res.x[off_A:].reshape(sz_alpha, tot_nq)
        for k in range(n_neigh):
            s0, s1 = int(neigh_q_offsets[k]), int(neigh_q_offsets[k + 1])
            J_fit[:, s0:s1] -= J_fit[:, s0:s1].mean(axis=1, keepdims=True)
            A_fit[:, s0:s1] -= A_fit[:, s0:s1].mean(axis=1, keepdims=True)

            nb_site = int(neigh[k])
            fn_j = float(np.linalg.norm(J_fit[:, s0:s1]))
            fn_a = float(np.linalg.norm(A_fit[:, s0:s1]))
            raw_dir_strength[site, nb_site] = np.sqrt(fn_j * fn_j + 2.0 * fn_a * fn_a)

        A_full = np.zeros((q * q, tot_nq), dtype=np.float64)
        for (u, v), p_id in pair_idx_map.items():
            A_full[u * q + v] = A_fit[p_id]
            A_full[v * q + u] = -A_fit[p_id]

        h_fit = res.x[:sz_h]
        alpha_fit = res.x[sz_h:off_J]
        eff_Q = np.zeros((q, q), dtype=np.float64)
        for a_i in range(q):
            for b_i in range(q):
                if a_i == b_i:
                    continue
                a_val = (
                    alpha_fit[pair_idx_map[(a_i, b_i)]]
                    if a_i < b_i
                    else -alpha_fit[pair_idx_map[(b_i, a_i)]]
                )
                l_shift = max(
                    -10.0,
                    min(10.0, 0.5 * float(h_fit[b_i] - h_fit[a_i]) + float(a_val)),
                )
                eff_Q[a_i, b_i] = float(base_Q[a_i, b_i]) * float(np.exp(l_shift))
        np.fill_diagonal(eff_Q, -np.sum(eff_Q, axis=1))
        eff_base_Q_list.append(eff_Q)

        coupling_pot_list.append(J_fit)
        coupling_kin_list.append(A_full)

    # Symmetrize & apply Average Product Correction (APC) to suppress hub/entropy bias
    sym_mat = 0.5 * (raw_dir_strength + raw_dir_strength.T)
    np.fill_diagonal(sym_mat, 0.0)
    row_mean = sym_mat.mean(axis=1, keepdims=True)
    global_mean = float(sym_mat.mean())
    if global_mean > 1e-12:
        apc_mat = sym_mat - (row_mean @ row_mean.T) / global_mean
    else:
        apc_mat = sym_mat.copy()
    np.fill_diagonal(apc_mat, 0.0)
    apc_mat = np.maximum(apc_mat, 0.0)

    pair_direct_scores = np.array(
        [float(apc_mat[int(i), int(j)]) for i, j in screened_pairs],
        dtype=np.float64,
    )

    return GlobalKineticPLMResult(
        site_neighbors=site_neighbors,
        coupling_pot_list=coupling_pot_list,
        coupling_kin_list=coupling_kin_list,
        direct_score_matrix=apc_mat,
        pair_direct_scores=pair_direct_scores,
        eff_base_Q_list=eff_base_Q_list,
    )

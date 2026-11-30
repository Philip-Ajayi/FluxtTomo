from __future__ import annotations

from dataclasses import dataclass

import numba as nb
import numpy as np

from fluxtomo.config import ModelMode
from fluxtomo.core.alphabet import (
    AA_SINGLE_NT_ADJ,
    LG_EXCHANGEABILITY,
    SiteAlphabet,
    build_viral_aa_conductance_matrix,
)


@dataclass
class BinaryTreeArrays:
    """
    Post-order indexed rooted binary tree (nodes 0..n_nodes-1; root is n_nodes-1).
    Any input polytomy is resolved via deterministic zero-length (1e-7) internal nodes.
    """

    n_tips: int
    n_nodes: int
    root: int
    left: np.ndarray          # (n_nodes,) -1 for tips
    right: np.ndarray         # (n_nodes,) -1 for tips
    parent: np.ndarray        # (n_nodes,) -1 for root
    branch_len: np.ndarray    # (n_nodes,) 0.0 at root
    is_leaf: np.ndarray       # (n_nodes,) bool
    leaf_seq_idx: np.ndarray  # (n_nodes,) row index into msa_local, -1 for internal
    heavy_child: np.ndarray   # (n_nodes,) larger subtree child
    light_child: np.ndarray   # (n_nodes,) smaller subtree child
    max_depth: int
    node_names: list[str]


@dataclass
class CoupledBranchPaths:
    """
    Compact CSR storage of piecewise-constant continuous-time jump trajectories across
    all tree branches and sites: bs_id = b * L + site -> jump_offsets[bs_id : bs_id+1].
    """

    node_states: np.ndarray    # (n_nodes, L) int16
    jump_offsets: np.ndarray   # (n_nodes * L + 1,) int32
    jump_times: np.ndarray     # (n_jumps,) float64 in (0, branch_len)
    jump_to_state: np.ndarray  # (n_jumps,) int16


@dataclass
class PairwiseSufficientStats:
    """Sufficient statistics accumulated across the phylogenetic tree for screened pairs."""

    pairs: np.ndarray          # (n_pairs, 2) int32 with i < j
    screen_scores: np.ndarray  # (n_pairs,) float64 screening score (static MI + directional MI)
    tau_joint: list[np.ndarray]
    N_fwd_list: list[np.ndarray]
    N_rev_list: list[np.ndarray]
    site_dwell: list[np.ndarray]
    site_jumps: list[np.ndarray]


@nb.njit(cache=True)
def _expm_ctmc_njit(Q: np.ndarray, dt: float) -> np.ndarray:
    """
    Exact non-negative matrix exponential P = exp(Q * dt) via scaling-and-squaring
    combined with uniformization series P = exp(-omega*h) * sum_{k=0}^K (omega*h)^k/k! * R^k
    where h = dt / 2^s satisfies omega * h <= 2.0.
    Guarantees P >= 0 and exact row sums = 1.0 without Padé negative overshoot.
    """
    q = Q.shape[0]
    P = np.eye(q, dtype=np.float64)
    if dt <= 0.0:
        return P

    omega = 0.0
    for i in range(q):
        diag_neg = -Q[i, i]
        if diag_neg > omega:
            omega = diag_neg
    if omega <= 1e-14:
        return P

    lam_tot = omega * dt
    s = 0
    h_lam = lam_tot
    while h_lam > 2.0 and s < 40:
        h_lam *= 0.5
        s += 1

    inv_omega = 1.0 / omega
    R = np.empty((q, q), dtype=np.float64)
    for i in range(q):
        for j in range(q):
            R[i, j] = Q[i, j] * inv_omega
        R[i, i] += 1.0
        if R[i, i] < 0.0:
            R[i, i] = 0.0

    exp_neg = np.exp(-h_lam)
    weight = exp_neg
    acc = np.zeros((q, q), dtype=np.float64)
    R_pow = np.eye(q, dtype=np.float64)
    R_next = np.empty((q, q), dtype=np.float64)

    for k in range(28):
        for i in range(q):
            for j in range(q):
                acc[i, j] += weight * R_pow[i, j]
        if weight < 1e-16 and k > 4:
            break
        weight = weight * h_lam / float(k + 1)
        for i in range(q):
            for j in range(q):
                tmp = 0.0
                for m in range(q):
                    tmp += R_pow[i, m] * R[m, j]
                R_next[i, j] = tmp
        for i in range(q):
            for j in range(q):
                R_pow[i, j] = R_next[i, j]

    for i in range(q):
        rs = 0.0
        for j in range(q):
            rs += acc[i, j]
        if rs > 0.0:
            inv_rs = 1.0 / rs
            for j in range(q):
                acc[i, j] *= inv_rs

    tmp_sq = np.empty((q, q), dtype=np.float64)
    for _ in range(s):
        for i in range(q):
            for j in range(q):
                val = 0.0
                for m in range(q):
                    val += acc[i, m] * acc[m, j]
                tmp_sq[i, j] = val
        for i in range(q):
            for j in range(q):
                acc[i, j] = tmp_sq[i, j]

    return acc


@nb.njit(cache=True)
def _seed_numba_rng_njit(seed: int) -> None:
    np.random.seed(seed)


@nb.njit(cache=True)
def _sample_categorical_njit(probs: np.ndarray) -> int:
    tot = 0.0
    for i in range(probs.shape[0]):
        if probs[i] > 0.0:
            tot += probs[i]
    if tot <= 0.0:
        return 0
    u = np.random.random() * tot
    cdf = 0.0
    for i in range(probs.shape[0]):
        if probs[i] > 0.0:
            cdf += probs[i]
            if u <= cdf:
                return i
    return probs.shape[0] - 1


@nb.njit(cache=True)
def _felsenstein_post_pre_single_site_njit(
    root: int,
    q: int,
    left: np.ndarray,
    right: np.ndarray,
    is_leaf: np.ndarray,
    leaf_obs: np.ndarray,
    root_prior: np.ndarray,
    P_mats: np.ndarray,
    node_lik: np.ndarray,
    out_states: np.ndarray,
) -> None:
    """
    Strictly O(N * q^2) linear-time Felsenstein post-order pruning + pre-order backward
    sampling using a single reusable (n_nodes, q) buffer (2.5 MB even at N=8000, q=20).
    Immune to O(N^2) slowdown on ladder/comb viral phylogenies.
    """
    n_nodes = left.shape[0]
    # Nodes are post-ordered (children strictly < parent, root == n_nodes - 1)
    for u in range(n_nodes):
        if is_leaf[u]:
            obs = leaf_obs[u]
            for a in range(q):
                node_lik[u, a] = 1.0 if (obs < 0 or obs == a) else 0.0
        else:
            lc = left[u]
            rc = right[u]
            max_v = 0.0
            for a in range(q):
                sl = 0.0
                sr = 0.0
                for b in range(q):
                    sl += P_mats[lc, a, b] * node_lik[lc, b]
                    sr += P_mats[rc, a, b] * node_lik[rc, b]
                val = sl * sr
                node_lik[u, a] = val
                if val > max_v:
                    max_v = val
            if max_v > 0.0:
                inv_m = 1.0 / max_v
                for a in range(q):
                    node_lik[u, a] *= inv_m

    post = np.empty(q, dtype=np.float64)
    for a in range(q):
        post[a] = root_prior[a] * node_lik[root, a]
    out_states[root] = _sample_categorical_njit(post)

    # Pre-order reverse sweep
    for u in range(n_nodes - 1, -1, -1):
        if is_leaf[u]:
            continue
        p_state = out_states[u]
        lc = left[u]
        rc = right[u]
        if is_leaf[lc] and leaf_obs[lc] >= 0:
            out_states[lc] = leaf_obs[lc]
        else:
            for b in range(q):
                post[b] = P_mats[lc, p_state, b] * node_lik[lc, b]
            out_states[lc] = _sample_categorical_njit(post)

        if is_leaf[rc] and leaf_obs[rc] >= 0:
            out_states[rc] = leaf_obs[rc]
        else:
            for b in range(q):
                post[b] = P_mats[rc, p_state, b] * node_lik[rc, b]
            out_states[rc] = _sample_categorical_njit(post)


@nb.njit(cache=True)
def _sample_branch_rao_teh_constant_njit(
    Q: np.ndarray,
    dt: float,
    s0: int,
    s1: int,
    t_offset: float,
    out_times: np.ndarray,
    out_states: np.ndarray,
    write_pos: int,
) -> int:
    """
    Exact endpoint-conditioned Rao-Teh trajectory on [t_offset, t_offset + dt].
    Returns updated write_pos (can exceed out_times.shape[0] to signal caller resize).
    """
    q = Q.shape[0]
    if dt <= 1e-12:
        return write_pos

    omega = 0.0
    for i in range(q):
        d = -Q[i, i]
        if d > omega:
            omega = d
    if omega <= 1e-14:
        return write_pos

    n_sub = int(np.ceil((omega * dt) / 6.0))
    if n_sub < 1:
        n_sub = 1
    sub_dt = dt / float(n_sub)
    lam = omega * sub_dt

    inv_omega = 1.0 / omega
    R = np.empty((q, q), dtype=np.float64)
    for i in range(q):
        for j in range(q):
            R[i, j] = Q[i, j] * inv_omega
        R[i, i] += 1.0
        if R[i, i] < 0.0:
            R[i, i] = 0.0

    K_max = 36
    R_pows = np.zeros((K_max + 1, q, q), dtype=np.float64)
    for i in range(q):
        R_pows[0, i, i] = 1.0
    for k in range(1, K_max + 1):
        for i in range(q):
            for j in range(q):
                acc = 0.0
                for m in range(q):
                    acc += R_pows[k - 1, i, m] * R[m, j]
                R_pows[k, i, j] = acc

    sub_end_states = np.empty(n_sub + 1, dtype=np.int32)
    sub_end_states[0] = s0
    sub_end_states[n_sub] = s1

    if n_sub > 1:
        sub_P = _expm_ctmc_njit(Q, sub_dt)
        back = np.empty((n_sub + 1, q), dtype=np.float64)
        for a in range(q):
            back[n_sub, a] = 1.0 if a == s1 else 0.0
        for step in range(n_sub - 1, 0, -1):
            for a in range(q):
                acc = 0.0
                for b in range(q):
                    acc += sub_P[a, b] * back[step + 1, b]
                back[step, a] = acc
        probs_mid = np.empty(q, dtype=np.float64)
        for step in range(1, n_sub):
            prev_s = sub_end_states[step - 1]
            for a in range(q):
                probs_mid[a] = sub_P[prev_s, a] * back[step, a]
            sub_end_states[step] = _sample_categorical_njit(probs_mid)

    k_weights = np.empty(K_max + 1, dtype=np.float64)
    path_probs = np.empty(q, dtype=np.float64)
    seg_times = np.empty(K_max, dtype=np.float64)

    for sub_idx in range(n_sub):
        a0 = sub_end_states[sub_idx]
        a1 = sub_end_states[sub_idx + 1]
        seg_t0 = t_offset + float(sub_idx) * sub_dt

        pois_w = np.exp(-lam)
        for k in range(K_max + 1):
            k_weights[k] = pois_w * R_pows[k, a0, a1]
            pois_w = pois_w * lam / float(k + 1)

        K = _sample_categorical_njit(k_weights)
        if K == 0:
            if a0 != a1:
                if write_pos < out_times.shape[0]:
                    out_times[write_pos] = seg_t0 + 0.5 * sub_dt
                    out_states[write_pos] = a1
                write_pos += 1
            continue

        for t_idx in range(K):
            seg_times[t_idx] = seg_t0 + np.random.random() * sub_dt
        for i in range(1, K):
            key = seg_times[i]
            j = i - 1
            while j >= 0 and seg_times[j] > key:
                seg_times[j + 1] = seg_times[j]
                j -= 1
            seg_times[j + 1] = key

        curr = a0
        for step in range(1, K + 1):
            rem = K - step
            if rem == 0:
                nxt = a1
            else:
                for y in range(q):
                    path_probs[y] = R[curr, y] * R_pows[rem, y, a1]
                nxt = _sample_categorical_njit(path_probs)
            if nxt != curr:
                if write_pos < out_times.shape[0]:
                    out_times[write_pos] = seg_times[step - 1]
                    out_states[write_pos] = nxt
                write_pos += 1
                curr = nxt

    return write_pos


@nb.njit(cache=True)
def R_pow_val(R_pows: np.ndarray, k: int, i: int, m: int) -> float:
    return R_pows[k, i, m]


@nb.njit(cache=True)
def _sample_independent_site_paths_njit(
    Q: np.ndarray,
    root_prior: np.ndarray,
    root: int,
    left: np.ndarray,
    right: np.ndarray,
    parent: np.ndarray,
    is_leaf: np.ndarray,
    leaf_obs: np.ndarray,
    branch_len: np.ndarray,
    node_lik: np.ndarray,
    out_node_states: np.ndarray,
    out_branch_times: np.ndarray,
    out_branch_states: np.ndarray,
    out_branch_counts: np.ndarray,
) -> int:
    n_nodes = left.shape[0]
    q = Q.shape[0]
    P_mats = np.empty((n_nodes, q, q), dtype=np.float64)
    for b in range(n_nodes):
        if b != root:
            P_mats[b] = _expm_ctmc_njit(Q, branch_len[b])
        else:
            P_mats[b] = np.eye(q, dtype=np.float64)

    _felsenstein_post_pre_single_site_njit(
        root,
        q,
        left,
        right,
        is_leaf,
        leaf_obs,
        root_prior,
        P_mats,
        node_lik,
        out_node_states,
    )

    write_pos = 0
    for b in range(n_nodes):
        if b == root:
            out_branch_counts[b] = 0
            continue
        p = parent[b]
        s0 = out_node_states[p]
        s1 = out_node_states[b]
        new_pos = _sample_branch_rao_teh_constant_njit(
            Q, branch_len[b], s0, s1, 0.0, out_branch_times, out_branch_states, write_pos
        )
        out_branch_counts[b] = new_pos - write_pos
        write_pos = new_pos
    return write_pos


@nb.njit(cache=True)
def _accumulate_branch_stats_exact_njit(
    n_nodes: int,
    root: int,
    L: int,
    q_arr: np.ndarray,
    branch_len: np.ndarray,
    parent: np.ndarray,
    node_states: np.ndarray,
    jump_offsets: np.ndarray,
    jump_times: np.ndarray,
    jump_to_state: np.ndarray,
    pairs: np.ndarray,
    pair_offsets: np.ndarray,
    pair_edge_off: np.ndarray,
    pair_lu_off: np.ndarray,
    pair_lu_flat: np.ndarray,
    tau_flat: np.ndarray,
    nfwd_flat: np.ndarray,
    nrev_flat: np.ndarray,
    site_dwell_flat: np.ndarray,
    site_dwell_off: np.ndarray,
    site_jump_flat: np.ndarray,
    site_jump_off: np.ndarray,
) -> None:
    n_pairs = pairs.shape[0]
    for b in range(n_nodes):
        if b == root:
            continue
        p = parent[b]
        blen = branch_len[b]
        if blen <= 0.0:
            continue

        for site in range(L):
            bs_id = b * L + site
            j0 = jump_offsets[bs_id]
            j1 = jump_offsets[bs_id + 1]
            curr_s = node_states[p, site]
            prev_t = 0.0
            sd_base = site_dwell_off[site]
            sj_base = site_jump_off[site]
            qs = q_arr[site]
            for ptr in range(j0, j1):
                jt = jump_times[ptr]
                ns = jump_to_state[ptr]
                dt = jt - prev_t
                if dt > 0.0:
                    site_dwell_flat[sd_base + curr_s] += dt
                site_jump_flat[sj_base + curr_s * qs + ns] += 1.0
                curr_s = ns
                prev_t = jt
            dt_end = blen - prev_t
            if dt_end > 0.0:
                site_dwell_flat[sd_base + curr_s] += dt_end

        for p_idx in range(n_pairs):
            si = pairs[p_idx, 0]
            sj = pairs[p_idx, 1]
            qj = q_arr[sj]
            V_pair = q_arr[si] * qj

            bs_i = b * L + si
            bs_j = b * L + sj
            pi0, pi1 = jump_offsets[bs_i], jump_offsets[bs_i + 1]
            pj0, pj1 = jump_offsets[bs_j], jump_offsets[bs_j + 1]

            ci = node_states[p, si]
            cj = node_states[p, sj]
            t_prev = 0.0

            t_base = pair_offsets[p_idx]
            e_base = pair_edge_off[p_idx]
            lu_base = pair_lu_off[p_idx]

            ptr_i = pi0
            ptr_j = pj0
            while ptr_i < pi1 or ptr_j < pj1:
                next_ti = jump_times[ptr_i] if ptr_i < pi1 else 1e30
                next_tj = jump_times[ptr_j] if ptr_j < pj1 else 1e30

                if next_ti <= next_tj:
                    t_cur = next_ti
                    dt = t_cur - t_prev
                    if dt > 0.0:
                        tau_flat[t_base + ci * qj + cj] += dt
                    ni = jump_to_state[ptr_i]
                    if ni != ci:
                        u_st = ci * qj + cj
                        v_st = ni * qj + cj
                        if u_st < v_st:
                            e_id = pair_lu_flat[lu_base + u_st * V_pair + v_st]
                            if e_id >= 0:
                                nfwd_flat[e_base + e_id] += 1.0
                        else:
                            e_id = pair_lu_flat[lu_base + v_st * V_pair + u_st]
                            if e_id >= 0:
                                nrev_flat[e_base + e_id] += 1.0
                    ci = ni
                    t_prev = t_cur
                    ptr_i += 1
                else:
                    t_cur = next_tj
                    dt = t_cur - t_prev
                    if dt > 0.0:
                        tau_flat[t_base + ci * qj + cj] += dt
                    nj = jump_to_state[ptr_j]
                    if nj != cj:
                        u_st = ci * qj + cj
                        v_st = ci * qj + nj
                        if u_st < v_st:
                            e_id = pair_lu_flat[lu_base + u_st * V_pair + v_st]
                            if e_id >= 0:
                                nfwd_flat[e_base + e_id] += 1.0
                        else:
                            e_id = pair_lu_flat[lu_base + v_st * V_pair + u_st]
                            if e_id >= 0:
                                nrev_flat[e_base + e_id] += 1.0
                    cj = nj
                    t_prev = t_cur
                    ptr_j += 1

            dt_end = blen - t_prev
            if dt_end > 0.0:
                tau_flat[t_base + ci * qj + cj] += dt_end


@nb.njit(cache=True)
def _sample_coupled_site_on_tree_njit(
    site: int,
    q: int,
    root_prior: np.ndarray,
    neighbors: np.ndarray,
    neigh_q_offsets: np.ndarray,
    base_Q: np.ndarray,
    coupling_pot: np.ndarray,
    coupling_kin: np.ndarray,
    root: int,
    L: int,
    left: np.ndarray,
    right: np.ndarray,
    parent: np.ndarray,
    is_leaf: np.ndarray,
    leaf_obs: np.ndarray,
    branch_len: np.ndarray,
    node_states: np.ndarray,
    jump_offsets: np.ndarray,
    jump_times: np.ndarray,
    jump_to_state: np.ndarray,
    node_lik: np.ndarray,
    out_node_states: np.ndarray,
    out_branch_times: np.ndarray,
    out_branch_states: np.ndarray,
    out_branch_counts: np.ndarray,
) -> int:
    """
    Exact piecewise-constant coupled Rao-Teh Gibbs update for site i conditioned on
    current trajectories {x_j(t)} of all screened neighbors j in N(i).
    """
    n_nodes = left.shape[0]
    n_neigh = neighbors.shape[0]
    P_mats = np.empty((n_nodes, q, q), dtype=np.float64)
    P_mats[root] = np.eye(q, dtype=np.float64)

    max_ev = 512
    ev_times = np.empty(max_ev, dtype=np.float64)
    ev_neigh_idx = np.empty(max_ev, dtype=np.int32)
    ev_new_state = np.empty(max_ev, dtype=np.int16)
    neigh_state = np.empty(n_neigh, dtype=np.int32)
    Q_seg = np.empty((q, q), dtype=np.float64)
    P_acc = np.empty((q, q), dtype=np.float64)
    P_tmp = np.empty((q, q), dtype=np.float64)

    for b in range(n_nodes):
        if b == root:
            continue
        p = parent[b]
        blen = branch_len[b]

        n_ev = 0
        for k in range(n_neigh):
            nb_site = neighbors[k]
            neigh_state[k] = node_states[p, nb_site]
            bs = b * L + nb_site
            j0 = jump_offsets[bs]
            j1 = jump_offsets[bs + 1]
            for ptr in range(j0, j1):
                if n_ev < max_ev:
                    ev_times[n_ev] = jump_times[ptr]
                    ev_neigh_idx[n_ev] = k
                    ev_new_state[n_ev] = jump_to_state[ptr]
                    n_ev += 1

        for idx in range(1, n_ev):
            kt = ev_times[idx]
            kn = ev_neigh_idx[idx]
            ks = ev_new_state[idx]
            j = idx - 1
            while j >= 0 and ev_times[j] > kt:
                ev_times[j + 1] = ev_times[j]
                ev_neigh_idx[j + 1] = ev_neigh_idx[j]
                ev_new_state[j + 1] = ev_new_state[j]
                j -= 1
            ev_times[j + 1] = kt
            ev_neigh_idx[j + 1] = kn
            ev_new_state[j + 1] = ks

        for a in range(q):
            for c in range(q):
                P_acc[a, c] = 1.0 if a == c else 0.0

        t_prev = 0.0
        for e_ptr in range(n_ev + 1):
            t_cur = ev_times[e_ptr] if e_ptr < n_ev else blen
            dt = t_cur - t_prev
            if dt > 1e-12:
                for a in range(q):
                    row_sum = 0.0
                    for c in range(q):
                        if a == c:
                            Q_seg[a, c] = 0.0
                            continue
                        log_mod = 0.0
                        for k in range(n_neigh):
                            off_j = neigh_q_offsets[k] + neigh_state[k]
                            log_mod += 0.5 * (
                                coupling_pot[c, off_j] - coupling_pot[a, off_j]
                            ) + coupling_kin[a * q + c, off_j]
                        if log_mod > 10.0:
                            log_mod = 10.0
                        elif log_mod < -10.0:
                            log_mod = -10.0
                        rate = base_Q[a, c] * np.exp(log_mod)
                        Q_seg[a, c] = rate
                        row_sum += rate
                    Q_seg[a, a] = -row_sum
                P_seg = _expm_ctmc_njit(Q_seg, dt)
                for a in range(q):
                    for c in range(q):
                        tmp = 0.0
                        for m in range(q):
                            tmp += P_acc[a, m] * P_seg[m, c]
                        P_tmp[a, c] = tmp
                for a in range(q):
                    for c in range(q):
                        P_acc[a, c] = P_tmp[a, c]

            if e_ptr < n_ev:
                neigh_state[ev_neigh_idx[e_ptr]] = ev_new_state[e_ptr]
            t_prev = t_cur

        for a in range(q):
            for c in range(q):
                P_mats[b, a, c] = P_acc[a, c]

    _felsenstein_post_pre_single_site_njit(
        root,
        q,
        left,
        right,
        is_leaf,
        leaf_obs,
        root_prior,
        P_mats,
        node_lik,
        out_node_states,
    )

    write_pos = 0
    for b in range(n_nodes):
        if b == root:
            out_branch_counts[b] = 0
            continue
        p = parent[b]
        blen = branch_len[b]
        s0 = out_node_states[p]
        s1 = out_node_states[b]

        n_ev = 0
        for k in range(n_neigh):
            nb_site = neighbors[k]
            neigh_state[k] = node_states[p, nb_site]
            bs = b * L + nb_site
            j0 = jump_offsets[bs]
            j1 = jump_offsets[bs + 1]
            for ptr in range(j0, j1):
                if n_ev < max_ev:
                    ev_times[n_ev] = jump_times[ptr]
                    ev_neigh_idx[n_ev] = k
                    ev_new_state[n_ev] = jump_to_state[ptr]
                    n_ev += 1

        for idx in range(1, n_ev):
            kt = ev_times[idx]
            kn = ev_neigh_idx[idx]
            ks = ev_new_state[idx]
            j = idx - 1
            while j >= 0 and ev_times[j] > kt:
                ev_times[j + 1] = ev_times[j]
                ev_neigh_idx[j + 1] = ev_neigh_idx[j]
                ev_new_state[j + 1] = ev_new_state[j]
                j -= 1
            ev_times[j + 1] = kt
            ev_neigh_idx[j + 1] = kn
            ev_new_state[j + 1] = ks

        n_int = n_ev + 1
        seg_P = np.empty((n_int, q, q), dtype=np.float64)
        seg_Q = np.empty((n_int, q, q), dtype=np.float64)
        seg_t0 = np.empty(n_int, dtype=np.float64)
        seg_dt = np.empty(n_int, dtype=np.float64)

        t_prev = 0.0
        for e_ptr in range(n_int):
            t_cur = ev_times[e_ptr] if e_ptr < n_ev else blen
            dt = t_cur - t_prev
            seg_t0[e_ptr] = t_prev
            seg_dt[e_ptr] = dt
            for a in range(q):
                row_sum = 0.0
                for c in range(q):
                    if a == c:
                        Q_seg[a, c] = 0.0
                        continue
                    log_mod = 0.0
                    for k in range(n_neigh):
                        off_j = neigh_q_offsets[k] + neigh_state[k]
                        log_mod += 0.5 * (
                            coupling_pot[c, off_j] - coupling_pot[a, off_j]
                        ) + coupling_kin[a * q + c, off_j]
                    if log_mod > 10.0:
                        log_mod = 10.0
                    elif log_mod < -10.0:
                        log_mod = -10.0
                    rate = base_Q[a, c] * np.exp(log_mod)
                    Q_seg[a, c] = rate
                    row_sum += rate
                Q_seg[a, a] = -row_sum
                for c in range(q):
                    seg_Q[e_ptr, a, c] = Q_seg[a, c]
            seg_P[e_ptr] = _expm_ctmc_njit(Q_seg, dt)
            if e_ptr < n_ev:
                neigh_state[ev_neigh_idx[e_ptr]] = ev_new_state[e_ptr]
            t_prev = t_cur

        boundary_s = np.empty(n_int + 1, dtype=np.int32)
        boundary_s[0] = s0
        boundary_s[n_int] = s1
        if n_int > 1:
            back = np.empty((n_int + 1, q), dtype=np.float64)
            for a in range(q):
                back[n_int, a] = 1.0 if a == s1 else 0.0
            for step in range(n_int - 1, 0, -1):
                for a in range(q):
                    acc = 0.0
                    for c in range(q):
                        acc += seg_P[step, a, c] * back[step + 1, c]
                    back[step, a] = acc
            probs_mid = np.empty(q, dtype=np.float64)
            for step in range(1, n_int):
                prev_s = boundary_s[step - 1]
                for a in range(q):
                    probs_mid[a] = seg_P[step - 1, prev_s, a] * back[step, a]
                boundary_s[step] = _sample_categorical_njit(probs_mid)

        start_pos = write_pos
        for e_ptr in range(n_int):
            write_pos = _sample_branch_rao_teh_constant_njit(
                seg_Q[e_ptr],
                seg_dt[e_ptr],
                boundary_s[e_ptr],
                boundary_s[e_ptr + 1],
                seg_t0[e_ptr],
                out_branch_times,
                out_branch_states,
                write_pos,
            )
        out_branch_counts[b] = write_pos - start_pos

    return write_pos


def resolve_binary_tree(
    node_children: dict[int, list[int]],
    node_branch_len: dict[int, float],
    node_names: dict[int, str],
    root_id: int,
    leaf_to_msa_row: dict[int, int],
) -> BinaryTreeArrays:
    """
    Convert an arbitrary rooted tree (including polytomies) into post-order BinaryTreeArrays.
    """
    next_id = max(node_children.keys(), default=0) + 1
    bin_children: dict[int, list[int]] = {}
    bin_len = dict(node_branch_len)
    bin_names = dict(node_names)
    bin_leaf_row = dict(leaf_to_msa_row)

    for u, kids in node_children.items():
        if len(kids) <= 2:
            bin_children[u] = list(kids)
        else:
            curr = u
            for idx in range(len(kids) - 2):
                new_node = next_id
                next_id += 1
                bin_children[curr] = [kids[idx], new_node]
                bin_len[new_node] = 1e-7
                bin_names[new_node] = f"poly_{new_node}"
                curr = new_node
            bin_children[curr] = [kids[-2], kids[-1]]

    def _contract_unary(u: int) -> int:
        kids = bin_children.get(u, [])
        if len(kids) == 1:
            c = _contract_unary(kids[0])
            bin_len[c] = bin_len.get(c, 0.0) + bin_len.get(u, 0.0)
            return c
        if len(kids) == 2:
            bin_children[u] = [_contract_unary(kids[0]), _contract_unary(kids[1])]
        return u

    root_id = _contract_unary(root_id)

    post_order: list[int] = []
    stack: list[tuple[int, bool]] = [(root_id, False)]
    while stack:
        u, visited = stack.pop()
        if visited or not bin_children.get(u):
            post_order.append(u)
        else:
            stack.append((u, True))
            for c in bin_children[u]:
                stack.append((c, False))

    id_map = {old: idx for idx, old in enumerate(post_order)}
    n_nodes = len(post_order)
    left = np.full(n_nodes, -1, dtype=np.int32)
    right = np.full(n_nodes, -1, dtype=np.int32)
    parent = np.full(n_nodes, -1, dtype=np.int32)
    branch_len = np.zeros(n_nodes, dtype=np.float64)
    is_leaf = np.zeros(n_nodes, dtype=bool)
    leaf_seq_idx = np.full(n_nodes, -1, dtype=np.int32)
    subtree_size = np.ones(n_nodes, dtype=np.int32)
    heavy_child = np.full(n_nodes, -1, dtype=np.int32)
    light_child = np.full(n_nodes, -1, dtype=np.int32)
    ordered_names: list[str] = [""] * n_nodes

    n_tips = 0
    for new_u, old_u in enumerate(post_order):
        ordered_names[new_u] = bin_names.get(old_u, f"node_{new_u}")
        branch_len[new_u] = max(float(bin_len.get(old_u, 0.0)), 1e-7) if old_u != root_id else 0.0
        kids = bin_children.get(old_u, [])
        if not kids:
            is_leaf[new_u] = True
            leaf_seq_idx[new_u] = int(bin_leaf_row.get(old_u, -1))
            n_tips += 1
        else:
            lc = id_map[kids[0]]
            rc = id_map[kids[1]]
            left[new_u] = lc
            right[new_u] = rc
            parent[lc] = new_u
            parent[rc] = new_u
            subtree_size[new_u] = subtree_size[lc] + subtree_size[rc]
            if subtree_size[lc] >= subtree_size[rc]:
                heavy_child[new_u] = lc
                light_child[new_u] = rc
            else:
                heavy_child[new_u] = rc
                light_child[new_u] = lc

    depths = np.zeros(n_nodes, dtype=np.int32)
    for u in range(n_nodes - 2, -1, -1):
        depths[u] = depths[parent[u]] + 1
    max_depth = int(np.max(depths)) if n_nodes > 0 else 0

    return BinaryTreeArrays(
        n_tips=n_tips,
        n_nodes=n_nodes,
        root=n_nodes - 1,
        left=left,
        right=right,
        parent=parent,
        branch_len=branch_len,
        is_leaf=is_leaf,
        leaf_seq_idx=leaf_seq_idx,
        heavy_child=heavy_child,
        light_child=light_child,
        max_depth=max_depth,
        node_names=ordered_names,
    )


def build_independent_site_Q(
    site_alpha: SiteAlphabet,
    mode: ModelMode,
    kappa_ts_tv: float = 3.5,
    apobec_ct_bias: float = 2.0,
) -> np.ndarray:
    """Construct independent baseline rate matrix Q_site (q_eff x q_eff) normalized to rate 1.0."""
    q = site_alpha.q_eff
    Q = np.zeros((q, q), dtype=np.float64)
    pi = site_alpha.empirical_freq

    if mode == "viral_codon_nt":
        S = build_viral_aa_conductance_matrix(kappa_ts_tv=kappa_ts_tv, apobec_ct_bias=apobec_ct_bias)
        adj = AA_SINGLE_NT_ADJ
    else:
        S = LG_EXCHANGEABILITY
        adj = np.ones((20, 20), dtype=bool)

    for a in range(q):
        aa_a = int(site_alpha.active_aa20[a])
        for b in range(q):
            if a == b:
                continue
            aa_b = int(site_alpha.active_aa20[b])
            rate = float(S[aa_a, aa_b]) * float(pi[b])
            if mode == "viral_codon_nt" and not adj[aa_a, aa_b]:
                rate *= 1e-4
            Q[a, b] = max(rate, 1e-7)

    np.fill_diagonal(Q, -np.sum(Q, axis=1))
    mean_rate = -float(np.sum(pi * np.diag(Q)))
    if mean_rate > 1e-12:
        Q /= mean_rate
    return Q


def sample_round1_independent_paths(
    tree: BinaryTreeArrays,
    msa_local: np.ndarray,
    alphabets: list[SiteAlphabet],
    mode: ModelMode,
    kappa_ts_tv: float = 3.5,
    apobec_ct_bias: float = 2.0,
    seed: int = 42,
) -> tuple[CoupledBranchPaths, list[np.ndarray]]:
    """
    Round 1 linear-time O(N * q) per-site Rao-Teh traversal across all L sites.
    """
    np.random.seed(seed)
    _seed_numba_rng_njit(int(seed) & 0x7FFFFFFF)
    n_nodes = tree.n_nodes
    L = msa_local.shape[1]
    node_states = np.zeros((n_nodes, L), dtype=np.int16)

    leaf_mask = tree.is_leaf
    leaf_rows = tree.leaf_seq_idx[leaf_mask]
    valid_rows = leaf_rows >= 0
    leaf_nodes = np.where(leaf_mask)[0][valid_rows]

    total_len = float(np.sum(tree.branch_len))
    buf_cap = max(8192, int(total_len * 10.0) + n_nodes * 4)
    scratch_times = np.empty(buf_cap, dtype=np.float64)
    scratch_states = np.empty(buf_cap, dtype=np.int32)
    branch_counts = np.empty(n_nodes, dtype=np.int32)

    q_list: list[np.ndarray] = []
    per_site_branch_times: list[list[np.ndarray]] = [[] for _ in range(L)]
    per_site_branch_states: list[list[np.ndarray]] = [[] for _ in range(L)]

    max_q = max(a.q_eff for a in alphabets) if alphabets else 2
    node_lik_buf = np.empty((n_nodes, max_q), dtype=np.float64)

    for site in range(L):
        salph = alphabets[site]
        q = salph.q_eff
        Q = build_independent_site_Q(
            salph, mode=mode, kappa_ts_tv=kappa_ts_tv, apobec_ct_bias=apobec_ct_bias
        )
        q_list.append(Q)

        leaf_obs = np.full(n_nodes, -1, dtype=np.int32)
        leaf_obs[leaf_nodes] = msa_local[leaf_rows[valid_rows], site]
        out_ns = np.empty(n_nodes, dtype=np.int32)

        while True:
            n_j = _sample_independent_site_paths_njit(
                Q,
                salph.empirical_freq,
                tree.root,
                tree.left,
                tree.right,
                tree.parent,
                tree.is_leaf,
                leaf_obs,
                tree.branch_len,
                node_lik_buf[:, :q],
                out_ns,
                scratch_times,
                scratch_states,
                branch_counts,
            )
            if n_j <= scratch_times.shape[0]:
                break
            buf_cap = max(n_j + 4096, buf_cap * 2)
            scratch_times = np.empty(buf_cap, dtype=np.float64)
            scratch_states = np.empty(buf_cap, dtype=np.int32)

        node_states[:, site] = out_ns.astype(np.int16)

        cursor = 0
        for b in range(n_nodes):
            c = int(branch_counts[b])
            if c > 0:
                per_site_branch_times[site].append(scratch_times[cursor : cursor + c].copy())
                per_site_branch_states[site].append(
                    scratch_states[cursor : cursor + c].astype(np.int16)
                )
            else:
                per_site_branch_times[site].append(np.empty(0, dtype=np.float64))
                per_site_branch_states[site].append(np.empty(0, dtype=np.int16))
            cursor += c

    jump_offsets, jump_times, jump_to_state = _pack_csr_paths(
        n_nodes, L, per_site_branch_times, per_site_branch_states
    )
    return CoupledBranchPaths(
        node_states=node_states,
        jump_offsets=jump_offsets,
        jump_times=jump_times,
        jump_to_state=jump_to_state,
    ), q_list


def screen_informative_and_directional_pairs(
    tree: BinaryTreeArrays,
    paths: CoupledBranchPaths,
    msa_local: np.ndarray,
    alphabets: list[SiteAlphabet],
    max_pairs_per_site: float = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Screen top |E| <= max_pairs_per_site * L site pairs using:
      Score(i, j) = StaticTipMI(i, j) + 1.5 * PhylogeneticCoTransitionMI(i, j) + 0.15 * CoJumpSim
    """
    L = msa_local.shape[1]
    if L < 2:
        return np.zeros((0, 2), dtype=np.int32), np.zeros(0, dtype=np.float64)

    max_pairs = min(L * (L - 1) // 2, max(1, int(np.ceil(max_pairs_per_site * L))))
    n_nodes = tree.n_nodes

    branch_jumped = np.zeros((n_nodes, L), dtype=np.float64)
    for b in range(n_nodes):
        if b == tree.root:
            continue
        base = b * L
        counts = paths.jump_offsets[base + 1 : base + L + 1] - paths.jump_offsets[base : base + L]
        branch_jumped[b] = (counts > 0).astype(np.float64)

    b_rates = branch_jumped.mean(axis=1, keepdims=True)
    b_centered = branch_jumped - b_rates
    b_norm = np.linalg.norm(b_centered, axis=0, keepdims=True) + 1e-9
    b_unit = b_centered / b_norm
    co_jump_sim = np.abs(b_unit.T @ b_unit)

    if L * (L - 1) // 2 <= 40000:
        cand_i, cand_j = np.triu_indices(L, k=1)
    else:
        n_seqs = msa_local.shape[0]
        onehot_sum = np.zeros((n_seqs, L), dtype=np.float64)
        for j in range(L):
            valid = msa_local[:, j] >= 0
            if np.any(valid):
                top_s = int(np.argmax(alphabets[j].empirical_freq))
                onehot_sum[valid, j] = (msa_local[valid, j] == top_s).astype(np.float64)
        onehot_sum -= onehot_sum.mean(axis=0, keepdims=True)
        oh_norm = np.linalg.norm(onehot_sum, axis=0, keepdims=True) + 1e-9
        static_proxy = np.abs((onehot_sum / oh_norm).T @ (onehot_sum / oh_norm))
        combined_proxy = co_jump_sim + static_proxy
        np.fill_diagonal(combined_proxy, -1.0)
        iu, ju = np.triu_indices(L, k=1)
        top_k = min(iu.size, max(max_pairs * 3, 45 * L))
        top_idx = np.argpartition(-combined_proxy[iu, ju], top_k - 1)[:top_k]
        cand_i, cand_j = iu[top_idx], ju[top_idx]

    scores = np.zeros(cand_i.size, dtype=np.float64)
    site_jumps_b: list[list[tuple[int, int, float]]] = [[] for _ in range(L)]
    for b in range(n_nodes):
        if b == tree.root:
            continue
        p = int(tree.parent[b])
        for site in range(L):
            bs = b * L + site
            j0, j1 = int(paths.jump_offsets[bs]), int(paths.jump_offsets[bs + 1])
            if j1 > j0:
                prev_s = int(paths.node_states[p, site])
                for ptr in range(j0, j1):
                    ns = int(paths.jump_to_state[ptr])
                    if ns != prev_s:
                        site_jumps_b[site].append((b, prev_s * 32 + ns, float(paths.jump_times[ptr])))
                        prev_s = ns

    for idx in range(cand_i.size):
        i = int(cand_i[idx])
        j = int(cand_j[idx])
        qi = alphabets[i].q_eff
        qj = alphabets[j].q_eff

        col_i = msa_local[:, i]
        col_j = msa_local[:, j]
        valid = (col_i >= 0) & (col_j >= 0)
        mi_static = 0.0
        n_v = int(np.sum(valid))
        if n_v > 10:
            joint = np.bincount(col_i[valid] * qj + col_j[valid], minlength=qi * qj).reshape(qi, qj)
            pij = (joint + 0.05) / (float(n_v) + 0.05 * qi * qj)
            pi_m = pij.sum(axis=1, keepdims=True)
            pj_m = pij.sum(axis=0, keepdims=True)
            mask = pij > 0.0
            mi_static = float(np.sum(pij[mask] * np.log(pij[mask] / (pi_m * pj_m)[mask])))

        mi_dir = 0.0
        jumps_i = site_jumps_b[i]
        if len(jumps_i) >= 4:
            trans_counts = np.zeros((qi * qi, qj), dtype=np.float64)
            for b, code, jt in jumps_i:
                a_st, b_st = divmod(code, 32)
                cj = int(paths.node_states[int(tree.parent[b]), j])
                bs_j = b * L + j
                for ptr_j in range(int(paths.jump_offsets[bs_j]), int(paths.jump_offsets[bs_j + 1])):
                    if paths.jump_times[ptr_j] <= jt:
                        cj = int(paths.jump_to_state[ptr_j])
                    else:
                        break
                trans_counts[a_st * qi + b_st, cj] += 1.0
            tot_tr = float(np.sum(trans_counts))
            if tot_tr > 0.0:
                row_s = trans_counts.sum(axis=1) > 0
                tc_act = trans_counts[row_s]
                if tc_act.shape[0] >= 2:
                    ptc = (tc_act + 0.05) / (tot_tr + 0.05 * tc_act.size)
                    pa = ptc.sum(axis=1, keepdims=True)
                    pc = ptc.sum(axis=0, keepdims=True)
                    mi_dir = float(np.sum(ptc * np.log(ptc / (pa * pc))))

        scores[idx] = mi_static + 1.5 * mi_dir + 0.15 * float(co_jump_sim[i, j])

    order = np.argsort(-scores, kind="stable")[:max_pairs]
    return np.column_stack([cand_i[order], cand_j[order]]).astype(np.int32), scores[order]


def accumulate_pairwise_stats(
    tree: BinaryTreeArrays,
    paths: CoupledBranchPaths,
    alphabets: list[SiteAlphabet],
    pairs: np.ndarray,
    screen_scores: np.ndarray,
    complex_edge_lookup: dict[tuple[int, int], tuple[np.ndarray, int]],
) -> PairwiseSufficientStats:
    """Accumulate continuous-time joint dwell times and directional jumps across all pairs."""
    L = len(alphabets)
    q_arr = np.array([a.q_eff for a in alphabets], dtype=np.int32)
    n_pairs = pairs.shape[0]

    pair_offsets = np.zeros(n_pairs + 1, dtype=np.int32)
    pair_edge_off = np.zeros(n_pairs + 1, dtype=np.int32)
    pair_V_off = np.zeros(n_pairs + 1, dtype=np.int32)

    lookup_chunks: list[np.ndarray] = []
    tau_off = 0
    edge_off = 0
    lu_off = 0
    for idx in range(n_pairs):
        qi = int(q_arr[pairs[idx, 0]])
        qj = int(q_arr[pairs[idx, 1]])
        V = qi * qj
        lu, E = complex_edge_lookup[(qi, qj)]
        pair_offsets[idx] = tau_off
        pair_edge_off[idx] = edge_off
        pair_V_off[idx] = lu_off
        tau_off += V
        edge_off += E
        lu_off += V * V
        lookup_chunks.append(lu)
    pair_offsets[n_pairs] = tau_off
    pair_edge_off[n_pairs] = edge_off
    pair_V_off[n_pairs] = lu_off

    tau_flat = np.zeros(tau_off, dtype=np.float64)
    nfwd_flat = np.zeros(edge_off, dtype=np.float64)
    nrev_flat = np.zeros(edge_off, dtype=np.float64)

    site_dwell_off = np.zeros(L + 1, dtype=np.int32)
    site_jump_off = np.zeros(L + 1, dtype=np.int32)
    sd = 0
    sj = 0
    for s in range(L):
        qs = int(q_arr[s])
        site_dwell_off[s] = sd
        site_jump_off[s] = sj
        sd += qs
        sj += qs * qs
    site_dwell_off[L] = sd
    site_jump_off[L] = sj

    site_dwell_flat = np.zeros(sd, dtype=np.float64)
    site_jump_flat = np.zeros(sj, dtype=np.float64)
    pair_lu_flat = np.concatenate(lookup_chunks) if lookup_chunks else np.empty(0, dtype=np.int32)

    _accumulate_branch_stats_exact_njit(
        tree.n_nodes,
        tree.root,
        L,
        q_arr,
        tree.branch_len,
        tree.parent,
        paths.node_states,
        paths.jump_offsets,
        paths.jump_times,
        paths.jump_to_state,
        pairs,
        pair_offsets,
        pair_edge_off,
        pair_V_off,
        pair_lu_flat,
        tau_flat,
        nfwd_flat,
        nrev_flat,
        site_dwell_flat,
        site_dwell_off,
        site_jump_flat,
        site_jump_off,
    )

    tau_joint = [tau_flat[pair_offsets[k] : pair_offsets[k + 1]].copy() for k in range(n_pairs)]
    N_fwd_list = [nfwd_flat[pair_edge_off[k] : pair_edge_off[k + 1]].copy() for k in range(n_pairs)]
    N_rev_list = [nrev_flat[pair_edge_off[k] : pair_edge_off[k + 1]].copy() for k in range(n_pairs)]
    site_dwell = [site_dwell_flat[site_dwell_off[s] : site_dwell_off[s + 1]].copy() for s in range(L)]
    site_jumps = [
        site_jump_flat[site_jump_off[s] : site_jump_off[s + 1]].reshape(int(q_arr[s]), int(q_arr[s])).copy()
        for s in range(L)
    ]

    return PairwiseSufficientStats(
        pairs=pairs,
        screen_scores=screen_scores,
        tau_joint=tau_joint,
        N_fwd_list=N_fwd_list,
        N_rev_list=N_rev_list,
        site_dwell=site_dwell,
        site_jumps=site_jumps,
    )


def update_coupled_paths_gibbs_sweep(
    tree: BinaryTreeArrays,
    paths: CoupledBranchPaths,
    msa_local: np.ndarray,
    alphabets: list[SiteAlphabet],
    base_Q_list: list[np.ndarray],
    site_neighbors: list[np.ndarray],
    coupling_pot_list: list[np.ndarray],
    coupling_kin_list: list[np.ndarray],
    seed: int = 42,
) -> CoupledBranchPaths:
    """
    Perform one full coupled EM/Gibbs sweep across all L sites using exact piecewise-constant
    Rao-Teh uniformization conditioned on neighbor trajectories {x_j(t)}.
    """
    np.random.seed(seed)
    _seed_numba_rng_njit(int(seed) & 0x7FFFFFFF)
    n_nodes = tree.n_nodes
    L = msa_local.shape[1]
    leaf_mask = tree.is_leaf
    leaf_rows = tree.leaf_seq_idx[leaf_mask]
    leaf_nodes = np.where(leaf_mask)[0][leaf_rows >= 0]
    valid_rows = leaf_rows[leaf_rows >= 0]

    total_len = float(np.sum(tree.branch_len))
    buf_cap = max(8192, int(total_len * 10.0) + n_nodes * 4)
    scratch_times = np.empty(buf_cap, dtype=np.float64)
    scratch_states = np.empty(buf_cap, dtype=np.int32)
    branch_counts = np.empty(n_nodes, dtype=np.int32)

    max_q = max(a.q_eff for a in alphabets) if alphabets else 2
    node_lik_buf = np.empty((n_nodes, max_q), dtype=np.float64)

    node_states = paths.node_states.copy()
    read_node_states = node_states.copy()
    jump_offsets = paths.jump_offsets.copy()
    jump_times = paths.jump_times.copy()
    jump_to_state = paths.jump_to_state.copy()

    site_order = np.random.permutation(L)
    per_site_times: list[list[np.ndarray] | None] = [None] * L
    per_site_states: list[list[np.ndarray] | None] = [None] * L

    for site in range(L):
        t_list = []
        s_list = []
        for b in range(n_nodes):
            bs = b * L + site
            j0, j1 = int(jump_offsets[bs]), int(jump_offsets[bs + 1])
            t_list.append(jump_times[j0:j1].copy())
            s_list.append(jump_to_state[j0:j1].copy())
        per_site_times[site] = t_list
        per_site_states[site] = s_list

    for loop_idx, site_np in enumerate(site_order):
        site = int(site_np)
        salph = alphabets[site]
        q = salph.q_eff
        neigh = site_neighbors[site]
        if neigh.size == 0:
            continue

        neigh_q = np.array([alphabets[int(j)].q_eff for j in neigh], dtype=np.int32)
        neigh_q_offsets = np.zeros(neigh.size + 1, dtype=np.int32)
        np.cumsum(neigh_q, out=neigh_q_offsets[1:])

        leaf_obs = np.full(n_nodes, -1, dtype=np.int32)
        leaf_obs[leaf_nodes] = msa_local[valid_rows, site]
        out_ns = np.empty(n_nodes, dtype=np.int32)

        while True:
            n_j = _sample_coupled_site_on_tree_njit(
                site=site,
                q=q,
                root_prior=salph.empirical_freq,
                neighbors=neigh.astype(np.int32),
                neigh_q_offsets=neigh_q_offsets[:-1],
                base_Q=base_Q_list[site],
                coupling_pot=coupling_pot_list[site],
                coupling_kin=coupling_kin_list[site],
                root=tree.root,
                L=L,
                left=tree.left,
                right=tree.right,
                parent=tree.parent,
                is_leaf=tree.is_leaf,
                leaf_obs=leaf_obs,
                branch_len=tree.branch_len,
                node_states=read_node_states,
                jump_offsets=jump_offsets,
                jump_times=jump_times,
                jump_to_state=jump_to_state,
                node_lik=node_lik_buf[:, :q],
                out_node_states=out_ns,
                out_branch_times=scratch_times,
                out_branch_states=scratch_states,
                out_branch_counts=branch_counts,
            )
            if n_j <= scratch_times.shape[0]:
                break
            buf_cap = max(n_j + 4096, buf_cap * 2)
            scratch_times = np.empty(buf_cap, dtype=np.float64)
            scratch_states = np.empty(buf_cap, dtype=np.int32)

        node_states[:, site] = out_ns.astype(np.int16)
        t_list_s: list[np.ndarray] = []
        s_list_s: list[np.ndarray] = []
        cursor = 0
        for b in range(n_nodes):
            c = int(branch_counts[b])
            if c > 0:
                t_list_s.append(scratch_times[cursor : cursor + c].copy())
                s_list_s.append(scratch_states[cursor : cursor + c].astype(np.int16))
            else:
                t_list_s.append(np.empty(0, dtype=np.float64))
                s_list_s.append(np.empty(0, dtype=np.int16))
            cursor += c
        per_site_times[site] = t_list_s
        per_site_states[site] = s_list_s

        if L <= 24 or loop_idx % 16 == 15:
            jump_offsets, jump_times, jump_to_state = _pack_csr_paths(
                n_nodes, L, per_site_times, per_site_states
            )
            read_node_states = node_states.copy()

    jump_offsets, jump_times, jump_to_state = _pack_csr_paths(
        n_nodes, L, per_site_times, per_site_states
    )
    return CoupledBranchPaths(
        node_states=node_states,
        jump_offsets=jump_offsets,
        jump_times=jump_times,
        jump_to_state=jump_to_state,
    )


def _pack_csr_paths(
    n_nodes: int,
    L: int,
    per_site_times: list[list[np.ndarray] | None],
    per_site_states: list[list[np.ndarray] | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    jump_offsets = np.zeros(n_nodes * L + 1, dtype=np.int32)
    t_chunks: list[np.ndarray] = []
    s_chunks: list[np.ndarray] = []
    off = 0
    for b in range(n_nodes):
        for site in range(L):
            jump_offsets[b * L + site] = off
            t_arr = per_site_times[site][b]  # type: ignore[index]
            s_arr = per_site_states[site][b]  # type: ignore[index]
            if t_arr.size > 0:
                t_chunks.append(t_arr)
                s_chunks.append(s_arr)
                off += int(t_arr.size)
    jump_offsets[n_nodes * L] = off
    jt = np.concatenate(t_chunks) if t_chunks else np.empty(0, dtype=np.float64)
    js = np.concatenate(s_chunks) if s_chunks else np.empty(0, dtype=np.int16)
    return jump_offsets, jt, js

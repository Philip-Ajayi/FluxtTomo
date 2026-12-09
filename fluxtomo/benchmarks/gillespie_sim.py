from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fluxtomo.bio.fasta_tree import parse_newick_to_binary_tree
from fluxtomo.core.alphabet import AA_ALPHABET
from fluxtomo.core.rao_teh_numba import BinaryTreeArrays


# Complete single-nucleotide clique {A, D, E, G, V} + S in standard genetic code
_VIRAL_CLIQUE_AA20 = np.array([0, 3, 6, 7, 19, 15], dtype=np.int32)


@dataclass
class GillespieLandscape:
    name: str
    L: int
    q: int
    alphabet_aa20: np.ndarray
    h: np.ndarray
    J: np.ndarray
    alpha: np.ndarray
    K_curl: np.ndarray
    base_rate: float
    true_epistatic_pairs: set[tuple[int, int]]
    true_equilibrium_pairs: set[tuple[int, int]]


@dataclass
class SimulatedTreeDataset:
    landscape: GillespieLandscape
    tree: BinaryTreeArrays
    newick_str: str
    seq_ids: list[str]
    msa_aa20: np.ndarray
    fasta_text: str
    tip_dates: dict[str, float]


def generate_coalescent_like_tree(n_tips: int = 180, mean_height: float = 1.4, seed: int = 42) -> str:
    rng = np.random.default_rng(seed)
    nodes = [f"tip_{i:04d}" for i in range(n_tips)]
    tip_ages = rng.uniform(0.0, 0.25 * mean_height, size=n_tips)

    active = list(range(n_tips))
    subtrees = list(nodes)
    cur_h = list(tip_ages)

    while len(active) > 1:
        k = len(active)
        wait = float(rng.exponential(mean_height / max(0.35 * k * (k - 1), 1.0)))
        idx_a, idx_b = rng.choice(k, size=2, replace=False)
        if idx_a > idx_b:
            idx_a, idx_b = idx_b, idx_a
        u = active[idx_a]
        v = active[idx_b]
        new_h = max(cur_h[u], cur_h[v]) + max(wait, 1e-3)
        bl_u = max(new_h - cur_h[u], 1e-4)
        bl_v = max(new_h - cur_h[v], 1e-4)
        new_str = f"({subtrees[u]}:{bl_u:.6f},{subtrees[v]}:{bl_v:.6f})"
        new_id = len(subtrees)
        subtrees.append(new_str)
        cur_h.append(new_h)
        active = [x for pos, x in enumerate(active) if pos not in (idx_a, idx_b)]
        active.append(new_id)

    return subtrees[active[0]] + ";"


def _compute_site_rates(state: np.ndarray, land: GillespieLandscape) -> np.ndarray:
    L, q = land.L, land.q
    rates = np.zeros((L, q), dtype=np.float64)
    for i in range(L):
        a = int(state[i])
        e_a = float(land.h[i, a])
        for j in range(L):
            if j != i:
                e_a += float(land.J[i, j, a, int(state[j])])

        for b in range(q):
            if b == a:
                continue
            e_b = float(land.h[i, b])
            curl_drive = float(land.alpha[i, a, b])
            for j in range(L):
                if j != i:
                    sj = int(state[j])
                    e_b += float(land.J[i, j, b, sj])
                    curl_drive += float(land.K_curl[i, j, a, b, sj])
            dE = e_b - e_a
            lw = max(-15.0, min(15.0, 0.5 * (-dE + curl_drive)))
            rates[i, b] = land.base_rate * np.exp(lw)
    return rates


def simulate_tree_gillespie(
    land: GillespieLandscape,
    n_tips: int = 180,
    mean_height: float = 1.6,
    seed: int = 42,
) -> SimulatedTreeDataset:
    rng = np.random.default_rng(seed)
    seq_ids = [f"tip_{i:04d}" for i in range(n_tips)]
    nwk = generate_coalescent_like_tree(n_tips=n_tips, mean_height=mean_height, seed=seed)
    tree, norm_nwk = parse_newick_to_binary_tree(nwk, seq_ids)

    L, q = land.L, land.q
    node_states = np.zeros((tree.n_nodes, L), dtype=np.int32)
    node_times = np.zeros(tree.n_nodes, dtype=np.float64)

    cur = rng.integers(0, q, size=L, dtype=np.int32)
    t_burn = 0.0
    while t_burn < 4.0:
        rates = _compute_site_rates(cur, land)
        tot_r = float(np.sum(rates))
        if tot_r <= 1e-12:
            break
        dt = float(rng.exponential(1.0 / tot_r))
        t_burn += dt
        if t_burn < 4.0:
            idx = int(rng.choice(L * q, p=rates.ravel() / tot_r))
            site, new_s = divmod(idx, q)
            cur[site] = new_s
    node_states[tree.root] = cur

    for u in range(tree.n_nodes - 2, -1, -1):
        p = int(tree.parent[u])
        blen = float(tree.branch_len[u])
        node_times[u] = node_times[p] + blen
        cur = node_states[p].copy()
        t_el = 0.0
        while t_el < blen:
            rates = _compute_site_rates(cur, land)
            tot_r = float(np.sum(rates))
            if tot_r <= 1e-12:
                break
            dt = float(rng.exponential(1.0 / tot_r))
            if t_el + dt > blen:
                break
            t_el += dt
            idx = int(rng.choice(L * q, p=rates.ravel() / tot_r))
            site, new_s = divmod(idx, q)
            cur[site] = new_s
        node_states[u] = cur

    msa_aa20 = np.full((n_tips, L), -1, dtype=np.int32)
    tip_dates: dict[str, float] = {}
    fasta_lines: list[str] = []

    for u in range(tree.n_nodes):
        if tree.is_leaf[u]:
            row = int(tree.leaf_seq_idx[u])
            if 0 <= row < n_tips:
                aa_idx = land.alphabet_aa20[node_states[u]]
                msa_aa20[row] = aa_idx
                tip_dates[seq_ids[row]] = float(node_times[u])

    for r_idx, sid in enumerate(seq_ids):
        seq_str = "".join(AA_ALPHABET[int(a)] for a in msa_aa20[r_idx])
        fasta_lines.append(f">{sid}\n{seq_str}")

    return SimulatedTreeDataset(
        landscape=land,
        tree=tree,
        newick_str=norm_nwk,
        seq_ids=seq_ids,
        msa_aa20=msa_aa20,
        fasta_text="\n".join(fasta_lines) + "\n",
        tip_dates=tip_dates,
    )


def make_equilibrium_landscape(L: int = 12, q: int = 4, seed: int = 10) -> GillespieLandscape:
    rng = np.random.default_rng(seed)
    aa_sub = _VIRAL_CLIQUE_AA20[:q].copy()
    h = rng.normal(0.0, 0.7, size=(L, q))
    J = np.zeros((L, L, q, q), dtype=np.float64)
    eq_pairs: set[tuple[int, int]] = set()
    for i, j in [(0, 1), (2, 3), (4, 5)]:
        if j < L:
            mat = rng.normal(0.0, 1.1, size=(q, q))
            mat = 0.5 * (mat + mat.T)
            J[i, j] = mat
            J[j, i] = mat.T
            eq_pairs.add((i, j))
    return GillespieLandscape(
        name="Equilibrium_Potts_Control",
        L=L,
        q=q,
        alphabet_aa20=aa_sub,
        h=h,
        J=J,
        alpha=np.zeros((L, q, q), dtype=np.float64),
        K_curl=np.zeros((L, L, q, q, q), dtype=np.float64),
        base_rate=0.45,
        true_epistatic_pairs=set(),
        true_equilibrium_pairs=eq_pairs,
    )


def make_apobec3_control_landscape(L: int = 12, q: int = 4, seed: int = 20) -> GillespieLandscape:
    land = make_equilibrium_landscape(L=L, q=q, seed=seed)
    alpha = np.zeros((L, q, q), dtype=np.float64)
    for site in range(min(6, L)):
        if q >= 3:
            alpha[site, 0, 1] = +2.4
            alpha[site, 1, 0] = -2.4
            alpha[site, 1, 2] = +2.4
            alpha[site, 2, 1] = -2.4
            alpha[site, 2, 0] = +2.4
            alpha[site, 0, 2] = -2.4
    land.name = "APOBEC3_NonEpistatic_Control"
    land.alpha = alpha
    return land


def make_red_queen_chain_landscape(L: int = 12, q: int = 4, seed: int = 30) -> GillespieLandscape:
    rng = np.random.default_rng(seed)
    aa_sub = _VIRAL_CLIQUE_AA20[:q].copy()
    h = rng.normal(0.0, 0.35, size=(L, q))
    J = np.zeros((L, L, q, q), dtype=np.float64)
    alpha = np.zeros((L, q, q), dtype=np.float64)
    K_curl = np.zeros((L, L, q, q, q), dtype=np.float64)

    def _plant_c4(i: int, j: int, strength: float = 2.8) -> None:
        h[i, :2] = 0.0
        h[j, :2] = 0.0
        K_curl[i, j, 0, 1, 0] += strength
        K_curl[i, j, 1, 0, 0] -= strength
        K_curl[i, j, 1, 0, 1] += strength
        K_curl[i, j, 0, 1, 1] -= strength
        K_curl[j, i, 0, 1, 1] += strength
        K_curl[j, i, 1, 0, 1] -= strength
        K_curl[j, i, 1, 0, 0] += strength
        K_curl[j, i, 0, 1, 0] -= strength

    epi_pairs: set[tuple[int, int]] = set()
    for i, j in [(0, 1), (3, 4)]:
        if j < L:
            _plant_c4(i, j, strength=3.0)
            epi_pairs.add((i, j))

    eq_pairs: set[tuple[int, int]] = set()
    if L > 2:
        mat = np.zeros((q, q), dtype=np.float64)
        for x in range(q):
            mat[x, x] = -1.6
        J[1, 2] = mat
        J[2, 1] = mat.T
        eq_pairs.add((1, 2))

    if L > 6 and q >= 3:
        alpha[6, 0, 1] = +2.0
        alpha[6, 1, 0] = -2.0
        alpha[6, 1, 2] = +2.0
        alpha[6, 2, 1] = -2.0
        alpha[6, 2, 0] = +2.0
        alpha[6, 0, 2] = -2.0

    return GillespieLandscape(
        name="RedQueen_C4_Plus_TransitiveChain",
        L=L,
        q=q,
        alphabet_aa20=aa_sub,
        h=h,
        J=J,
        alpha=alpha,
        K_curl=K_curl,
        base_rate=0.55,
        true_epistatic_pairs=epi_pairs,
        true_equilibrium_pairs=eq_pairs,
    )


def shuffle_alignment_columns_preserving_tree(
    msa_aa20: np.ndarray, seed: int = 123
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    shuffled = msa_aa20.copy()
    for col in range(shuffled.shape[1]):
        shuffled[:, col] = shuffled[rng.permutation(shuffled.shape[0]), col]
    return shuffled

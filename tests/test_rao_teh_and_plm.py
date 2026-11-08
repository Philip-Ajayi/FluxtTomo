from __future__ import annotations

import numpy as np
from scipy.linalg import expm

from fluxtomo.bio.fasta_tree import parse_newick_to_binary_tree
from fluxtomo.core.alphabet import build_site_alphabets
from fluxtomo.core.global_kinetic_plm import fit_global_kinetic_plm
from fluxtomo.core.rao_teh_numba import (
    _expm_ctmc_njit,
    accumulate_pairwise_stats,
    sample_round1_independent_paths,
    screen_informative_and_directional_pairs,
    update_coupled_paths_gibbs_sweep,
)


def test_expm_ctmc_njit_matches_scipy_expm() -> None:
    Q = np.array(
        [
            [-3.5, 2.0, 1.0, 0.5],
            [0.8, -2.3, 1.2, 0.3],
            [0.4, 1.9, -4.1, 1.8],
            [1.1, 0.2, 2.7, -4.0],
        ],
        dtype=np.float64,
    )
    for dt in (1e-4, 0.05, 0.8, 6.5):
        P_numba = _expm_ctmc_njit(Q, dt)
        P_scipy = expm(Q * dt)
        assert np.all(P_numba >= 0.0)
        assert np.allclose(P_numba.sum(axis=1), 1.0, atol=1e-12)
        assert np.allclose(P_numba, P_scipy, atol=1e-11)


def test_rao_teh_round1_and_coupled_gibbs_and_plm() -> None:
    n_tips = 24
    tips = [f"t{i}" for i in range(n_tips)]
    nwk = tips[0] + ":0.15"
    for i in range(1, n_tips):
        nwk = f"({nwk},{tips[i]}:0.15):0.08"
    nwk += ";"

    tree, _ = parse_newick_to_binary_tree(nwk, tips)
    rng = np.random.default_rng(101)
    msa = rng.integers(0, 4, size=(n_tips, 5), dtype=np.int32)
    msa[:, 2] = msa[:, 1]

    alphs = build_site_alphabets(msa, max_active_states=4, min_state_freq=0.0)
    msa_local = np.zeros_like(msa)
    for j in range(5):
        msa_local[:, j] = alphs[j].aa20_to_local[msa[:, j]]

    paths, base_Q_list = sample_round1_independent_paths(
        tree=tree,
        msa_local=msa_local,
        alphabets=alphs,
        mode="protein_aa",
        seed=42,
    )
    assert paths.node_states.shape == (tree.n_nodes, 5)

    pairs, scores = screen_informative_and_directional_pairs(
        tree=tree,
        paths=paths,
        msa_local=msa_local,
        alphabets=alphs,
        max_pairs_per_site=5.0,
    )
    assert pairs.shape[0] > 0

    plm = fit_global_kinetic_plm(
        tree=tree,
        paths=paths,
        alphabets=alphs,
        base_Q_list=base_Q_list,
        screened_pairs=pairs,
        screen_scores=scores,
        max_neighbors=4,
    )
    assert plm.direct_score_matrix.shape == (5, 5)

    updated = update_coupled_paths_gibbs_sweep(
        tree=tree,
        paths=paths,
        msa_local=msa_local,
        alphabets=alphs,
        base_Q_list=base_Q_list,
        site_neighbors=plm.site_neighbors,
        coupling_pot_list=plm.coupling_pot_list,
        coupling_kin_list=plm.coupling_kin_list,
        seed=77,
    )
    assert updated.node_states.shape == (tree.n_nodes, 5)

    from fluxtomo.core.pipeline import _build_edge_lookup_table

    lu = _build_edge_lookup_table(alphs, pairs)
    stats = accumulate_pairwise_stats(tree, updated, alphs, pairs, scores, lu)
    tot_tree_len = float(np.sum(tree.branch_len))
    for tau in stats.tau_joint:
        assert np.isclose(float(np.sum(tau)), tot_tree_len, rtol=1e-9)

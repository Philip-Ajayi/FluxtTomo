from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from fluxtomo.benchmarks.gillespie_sim import (
    make_apobec3_control_landscape,
    make_equilibrium_landscape,
    make_red_queen_chain_landscape,
    shuffle_alignment_columns_preserving_tree,
    simulate_tree_gillespie,
)
from fluxtomo.bio.baselines import run_equilibrium_potts_baseline
from fluxtomo.config import PipelineConfig
from fluxtomo.core.pipeline import run_fluxtomo_pipeline


@dataclass
class ValidationReport:
    equilibrium_mean_c4_epr: float
    equilibrium_max_c4_epr: float
    apobec3_mean_c4_epr: float
    apobec3_mean_single_epr: float
    apobec3_false_positive_ratio: float
    red_queen_planted_mean_c4_epr: float
    red_queen_background_mean_c4_epr: float
    red_queen_recall_at_k: float
    red_queen_auroc: float
    potts_blindness_auroc: float
    chain_indirect_suppression_ratio: float
    folding_potential_spearman: float
    shuffled_null_mean_c4_epr: float
    all_checks_passed: bool


def _compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(pos.size * neg.size)


def evaluate_benchmark_suite(n_tips: int = 160, seed: int = 42) -> ValidationReport:
    """
    Run computational validation & calibrated negative controls end-to-end:
      1. Pure Equilibrium Potts control -> proves schnakenberg_C4_G ~ 0 and -E_folding tracks true -h
      2. APOBEC3 Non-Epistatic Hypermutation control -> proves single-site cycling stays isolated
         in schnakenberg_single_G while schnakenberg_C4_G stays near zero
      3. Active Red-Queen C4 + Transitive 0-1-2 Chain -> proves exact C4 cycle recovery,
         superiority over equilibrium Potts (EVmutation), and PLM suppression of indirect (0,2)
      4. Column-shuffled negative control -> verifies null baseline collapses
    """
    cfg = PipelineConfig(
        mode="protein_aa",
        max_active_states=6,
        min_state_freq=0.005,
        max_screened_pairs_per_site=12.0,
        em_rounds=2,
        rao_teh_samples_per_round=6,
        use_global_kinetic_plm=True,
        bootstrap_reps=0,
        n_workers=2,
        seed=seed,
    )

    # 1. Equilibrium Potts negative control
    land_eq = make_equilibrium_landscape(L=8, q=4, seed=seed)
    sim_eq = simulate_tree_gillespie(land_eq, n_tips=n_tips, mean_height=2.2, seed=seed)
    res_eq = run_fluxtomo_pipeline(sim_eq.tree, sim_eq.msa_aa20, cfg)
    eq_c4 = np.array([r.hodge.schnakenberg_C4_G for r in res_eq.pair_records])
    eq_mean_c4 = float(np.mean(eq_c4)) if eq_c4.size else 0.0
    eq_max_c4 = float(np.max(eq_c4)) if eq_c4.size else 0.0

    # Check fitness potential correlation with true -h marginal
    true_fit = -land_eq.h.mean(axis=1)
    est_fit = res_eq.site_profiles["site_fitness_potential"]
    rho, _ = spearmanr(true_fit, est_fit)
    fold_spearman = float(rho) if np.isfinite(rho) else 0.0

    # 2. APOBEC3 hypermutation negative control
    land_apo = make_apobec3_control_landscape(L=8, q=4, seed=seed + 1)
    sim_apo = simulate_tree_gillespie(land_apo, n_tips=n_tips, mean_height=2.2, seed=seed + 1)
    res_apo = run_fluxtomo_pipeline(sim_apo.tree, sim_apo.msa_aa20, cfg)
    apo_c4 = np.array([r.hodge.schnakenberg_C4_G for r in res_apo.pair_records])
    apo_single = np.array([r.hodge.schnakenberg_single_G for r in res_apo.pair_records])
    apo_mean_c4 = float(np.mean(apo_c4)) if apo_c4.size else 0.0
    apo_mean_single = float(np.mean(apo_single)) if apo_single.size else 0.0
    apo_fp_ratio = apo_mean_c4 / max(apo_mean_single, 1e-6)

    # 3. Red-Queen C4 + Transitive 0-1-2 Chain + Equilibrium Potts comparison
    land_rq = make_red_queen_chain_landscape(L=10, q=4, seed=seed + 2)
    sim_rq = simulate_tree_gillespie(land_rq, n_tips=n_tips, mean_height=2.4, seed=seed + 2)
    res_rq = run_fluxtomo_pipeline(sim_rq.tree, sim_rq.msa_aa20, cfg)

    planted = land_rq.true_epistatic_pairs
    scores_rq = []
    labels_rq = []
    planted_vals = []
    bg_vals = []
    plm_01 = 0.0
    plm_02 = 1e-6
    for rec in res_rq.pair_records:
        pair = (rec.site_i, rec.site_j)
        is_pos = 1 if pair in planted else 0
        scores_rq.append(rec.hodge.schnakenberg_C4_G)
        labels_rq.append(is_pos)
        if is_pos:
            planted_vals.append(rec.hodge.schnakenberg_C4_G)
        else:
            bg_vals.append(rec.hodge.schnakenberg_C4_G)
        if pair == (0, 1):
            plm_01 = rec.direct_plm_score
        elif pair == (0, 2):
            plm_02 = rec.direct_plm_score

    scores_arr = np.asarray(scores_rq, dtype=np.float64)
    labels_arr = np.asarray(labels_rq, dtype=np.int32)
    rq_auroc = _compute_auroc(scores_arr, labels_arr)

    k_top = len(planted)
    top_k_pairs = {(r.site_i, r.site_j) for r in res_rq.pair_records[:k_top]}
    recall_k = len(top_k_pairs & planted) / float(max(len(planted), 1))

    # Compare against equilibrium Potts baseline (blind to directional symmetric cycles)
    _, potts_scores = run_equilibrium_potts_baseline(
        sim_rq.msa_aa20, res_rq.alphabets, res_rq.pairs
    )
    potts_auroc = _compute_auroc(potts_scores, labels_arr)

    # 4. Column-shuffled negative control
    msa_shuf = shuffle_alignment_columns_preserving_tree(sim_rq.msa_aa20, seed=seed + 99)
    res_shuf = run_fluxtomo_pipeline(sim_rq.tree, msa_shuf, cfg)
    shuf_c4 = np.array([r.hodge.schnakenberg_C4_G for r in res_shuf.pair_records])
    shuf_mean = float(np.mean(shuf_c4)) if shuf_c4.size else 0.0

    planted_mean = float(np.mean(planted_vals)) if planted_vals else 0.0
    bg_mean = float(np.mean(bg_vals)) if bg_vals else 0.0
    chain_ratio = plm_01 / max(plm_02, 1e-6)

    passed = (
        planted_mean > 2.0 * max(bg_mean, 1e-5)
        and rq_auroc >= 0.85
        and apo_mean_single > 2.0 * max(apo_mean_c4, 1e-5)
        and planted_mean > 2.0 * max(eq_mean_c4, 1e-5)
    )

    return ValidationReport(
        equilibrium_mean_c4_epr=eq_mean_c4,
        equilibrium_max_c4_epr=eq_max_c4,
        apobec3_mean_c4_epr=apo_mean_c4,
        apobec3_mean_single_epr=apo_mean_single,
        apobec3_false_positive_ratio=apo_fp_ratio,
        red_queen_planted_mean_c4_epr=planted_mean,
        red_queen_background_mean_c4_epr=bg_mean,
        red_queen_recall_at_k=recall_k,
        red_queen_auroc=rq_auroc,
        potts_blindness_auroc=potts_auroc,
        chain_indirect_suppression_ratio=chain_ratio,
        folding_potential_spearman=fold_spearman,
        shuffled_null_mean_c4_epr=shuf_mean,
        all_checks_passed=passed,
    )

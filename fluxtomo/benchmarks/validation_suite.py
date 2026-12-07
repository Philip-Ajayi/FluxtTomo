from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from fluxtomo.benchmarks.chronological_escape import evaluate_chronological_gillespie_benchmark
from fluxtomo.benchmarks.dms_proteingym import _extract_site_aa_phi_tables, evaluate_synthetic_dms_benchmark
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
    chronological_fluxtomo_auroc: float
    chronological_potts_auroc: float
    dms_phi_spearman: float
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
    cfg = PipelineConfig(
        mode="viral_codon_nt",
        max_active_states=6,
        min_state_freq=0.005,
        max_screened_pairs_per_site=12.0,
        em_rounds=2,
        rao_teh_samples_per_round=12,
        use_global_kinetic_plm=True,
        bootstrap_reps=0,
        n_workers=2,
        seed=seed,
    )

    land_eq = make_equilibrium_landscape(L=8, q=4, seed=seed)
    sim_eq = simulate_tree_gillespie(land_eq, n_tips=n_tips, mean_height=2.2, seed=seed)
    res_eq = run_fluxtomo_pipeline(sim_eq.tree, sim_eq.msa_aa20, cfg)
    eq_c4 = np.array([r.hodge.schnakenberg_C4_G for r in res_eq.pair_records])
    eq_mean_c4 = float(np.mean(eq_c4)) if eq_c4.size else 0.0
    eq_max_c4 = float(np.max(eq_c4)) if eq_c4.size else 0.0

    coupled_partner: dict[int, int] = {}
    for i_p, j_p in land_eq.true_equilibrium_pairs:
        coupled_partner[i_p] = j_p
        coupled_partner[j_p] = i_p
    phi_tables = _extract_site_aa_phi_tables(res_eq)
    true_vals: list[float] = []
    est_vals: list[float] = []
    for i_s in range(land_eq.L):
        if i_s in coupled_partner:
            j_s = coupled_partner[i_s]
            E_pair = (
                land_eq.h[i_s][:, None]
                + land_eq.h[j_s][None, :]
                + land_eq.J[i_s, j_s]
            )
            pi_pair = np.exp(-(E_pair - np.min(E_pair)))
            pi_pair /= np.sum(pi_pair)
            pi_marg = np.sum(pi_pair, axis=1)
        else:
            e_s = land_eq.h[i_s]
            pi_marg = np.exp(-(e_s - np.min(e_s)))
            pi_marg /= np.sum(pi_marg)
        e_eff = -np.log(np.maximum(pi_marg, 1e-12))
        salph = res_eq.alphabets[i_s]
        loc_true: list[float] = []
        loc_est: list[float] = []
        for l_idx, aa_20 in enumerate(salph.active_aa20):
            matches = np.where(land_eq.alphabet_aa20 == aa_20)[0]
            if matches.size == 0:
                continue
            loc_true.append(-float(e_eff[int(matches[0])]))
            loc_est.append(float(phi_tables[i_s][l_idx]))
        if len(loc_true) >= 2:
            loc_true_arr = np.asarray(loc_true, dtype=np.float64)
            loc_true_arr -= float(np.mean(loc_true_arr))
            loc_est_arr = np.asarray(loc_est, dtype=np.float64)
            loc_est_arr -= float(np.mean(loc_est_arr))
            true_vals.extend(loc_true_arr.tolist())
            est_vals.extend(loc_est_arr.tolist())

    rho, _ = spearmanr(true_vals, est_vals)
    fold_spearman = float(rho) if np.isfinite(rho) else 0.0

    land_apo = make_apobec3_control_landscape(L=8, q=4, seed=seed + 1)
    sim_apo = simulate_tree_gillespie(land_apo, n_tips=n_tips, mean_height=2.2, seed=seed + 1)
    res_apo = run_fluxtomo_pipeline(sim_apo.tree, sim_apo.msa_aa20, cfg)
    apo_c4 = np.array([r.hodge.schnakenberg_C4_G for r in res_apo.pair_records])
    apo_single = np.array([r.hodge.schnakenberg_single_G for r in res_apo.pair_records])
    apo_mean_c4 = float(np.mean(apo_c4)) if apo_c4.size else 0.0
    apo_mean_single = float(np.mean(apo_single)) if apo_single.size else 0.0
    apo_fp_ratio = apo_mean_c4 / max(apo_mean_single, 1e-6)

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

    _, potts_scores = run_equilibrium_potts_baseline(
        sim_rq.msa_aa20, res_rq.alphabets, res_rq.pairs
    )
    potts_auroc = _compute_auroc(potts_scores, labels_arr)

    msa_shuf = shuffle_alignment_columns_preserving_tree(sim_rq.msa_aa20, seed=seed + 99)
    res_shuf = run_fluxtomo_pipeline(sim_rq.tree, msa_shuf, cfg)
    shuf_c4 = np.array([r.hodge.schnakenberg_C4_G for r in res_shuf.pair_records])
    shuf_mean = float(np.mean(shuf_c4)) if shuf_c4.size else 0.0

    # Chronological early -> late forecast + DMS ProteinGym calibration
    chrono_res = evaluate_chronological_gillespie_benchmark(n_tips=n_tips, seed=seed + 5)
    dms_res = evaluate_synthetic_dms_benchmark(n_tips=n_tips, seed=seed + 9)

    planted_mean = float(np.mean(planted_vals)) if planted_vals else 0.0
    bg_mean = float(np.mean(bg_vals)) if bg_vals else 0.0
    chain_ratio = plm_01 / max(plm_02, 1e-6)

    passed = (
        planted_mean > 2.0 * max(bg_mean, 1e-5)
        and rq_auroc >= 0.85
        and apo_mean_single > 2.0 * max(apo_mean_c4, 1e-5)
        and planted_mean > 2.0 * max(eq_mean_c4, 1e-5)
        and dms_res.spearman_phi_vs_dms >= 0.25
    )

    if not passed:
        top8 = [
            (
                r.site_i,
                r.site_j,
                round(r.hodge.schnakenberg_C4_G, 4),
                round(r.hodge.schnakenberg_single_G, 4),
                round(r.direct_plm_score, 4),
                round(float(np.sum(r.N_fwd)), 1),
                round(float(np.sum(r.N_rev)), 1),
            )
            for r in res_rq.pair_records[:8]
        ]
        planted_dbg = [
            (
                r.site_i,
                r.site_j,
                round(r.hodge.schnakenberg_C4_G, 4),
                round(r.hodge.schnakenberg_single_G, 4),
                round(r.direct_plm_score, 4),
                round(float(np.sum(r.N_fwd)), 1),
                round(float(np.sum(r.N_rev)), 1),
            )
            for r in res_rq.pair_records
            if (r.site_i, r.site_j) in planted
        ]
        print("RQ_TOP8:", top8)
        print("RQ_PLANTED:", planted_dbg)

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
        chronological_fluxtomo_auroc=chrono_res.fluxtomo_auroc,
        chronological_potts_auroc=chrono_res.potts_auroc,
        dms_phi_spearman=dms_res.spearman_phi_vs_dms,
        all_checks_passed=passed,
    )

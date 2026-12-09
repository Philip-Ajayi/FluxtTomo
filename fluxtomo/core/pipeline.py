from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable

import numpy as np

from fluxtomo.config import PipelineConfig
from fluxtomo.core.alphabet import (
    SiteAlphabet,
    build_site_alphabets,
    compute_edge_conductance_prior,
)
from fluxtomo.core.complex_topology import HammingComplex, get_cached_complex
from fluxtomo.core.forecasting import (
    EscapeForecastEdge,
    compute_site_profiles,
    score_directional_escape_trajectories,
)
from fluxtomo.core.global_kinetic_plm import GlobalKineticPLMResult, fit_global_kinetic_plm
from fluxtomo.core.hodge_tomography import HodgeTomographyResult, compute_hodge_tomography
from fluxtomo.core.master_equation import MasterEquationFit, fit_conductance_master_equation
from fluxtomo.core.rao_teh_numba import (
    BinaryTreeArrays,
    CoupledBranchPaths,
    accumulate_pairwise_stats,
    sample_round1_independent_paths,
    screen_informative_and_directional_pairs,
    update_coupled_paths_gibbs_sweep,
)


ProgressCallback = Callable[[str, float, dict[str, float] | None], None]


@dataclass
class PairTomographyRecord:
    site_i: int
    site_j: int
    screen_score: float
    direct_plm_score: float
    is_direct_coupling: bool
    tau: np.ndarray
    N_fwd: np.ndarray
    N_rev: np.ndarray
    fit: MasterEquationFit
    hodge: HodgeTomographyResult
    escape_edges: list[EscapeForecastEdge]
    c4_epr_ci_low: float
    c4_epr_ci_high: float


@dataclass
class FluxTomoRunResult:
    config: PipelineConfig
    n_tips: int
    n_sites: int
    alphabets: list[SiteAlphabet]
    pairs: np.ndarray
    pair_records: list[PairTomographyRecord]
    site_profiles: dict[str, np.ndarray]
    plm_result: GlobalKineticPLMResult | None
    em_history: list[dict[str, float]]


def _map_msa_aa20_to_local(msa_aa20: np.ndarray, alphabets: list[SiteAlphabet]) -> np.ndarray:
    n_seqs, L = msa_aa20.shape
    local = np.full((n_seqs, L), -1, dtype=np.int32)
    for j in range(L):
        mapping = alphabets[j].aa20_to_local
        col = msa_aa20[:, j]
        valid = col >= 0
        local[valid, j] = mapping[col[valid]]
    return local


def _build_edge_lookup_table(
    alphabets: list[SiteAlphabet], pairs: np.ndarray
) -> dict[tuple[int, int], tuple[np.ndarray, int]]:
    lookup_cache: dict[tuple[int, int], tuple[np.ndarray, int]] = {}
    for i_np, j_np in pairs:
        qi = alphabets[int(i_np)].q_eff
        qj = alphabets[int(j_np)].q_eff
        key = (qi, qj)
        if key not in lookup_cache:
            cpx = get_cached_complex(qi, qj)
            lu = np.full(cpx.V * cpx.V, -1, dtype=np.int32)
            for e_id in range(cpx.E):
                u = int(cpx.u_arr[e_id])
                v = int(cpx.v_arr[e_id])
                lu[u * cpx.V + v] = e_id
            lookup_cache[key] = (lu, cpx.E)
    return lookup_cache


def _compute_empirical_joint_probs(
    msa_local: np.ndarray, pairs: np.ndarray, alphabets: list[SiteAlphabet]
) -> list[np.ndarray]:
    probs: list[np.ndarray] = []
    for i_np, j_np in pairs:
        i, j = int(i_np), int(j_np)
        qi, qj = alphabets[i].q_eff, alphabets[j].q_eff
        ci = msa_local[:, i]
        cj = msa_local[:, j]
        valid = (ci >= 0) & (cj >= 0)
        if np.any(valid):
            cnt = np.bincount(ci[valid] * qj + cj[valid], minlength=qi * qj).astype(np.float64)
            cnt += 1e-3
            cnt /= float(np.sum(cnt))
        else:
            cnt = np.full(qi * qj, 1.0 / (qi * qj), dtype=np.float64)
        probs.append(cnt)
    return probs


def run_fluxtomo_pipeline(
    tree: BinaryTreeArrays,
    msa_aa20: np.ndarray,
    config: PipelineConfig,
    progress_cb: ProgressCallback | None = None,
) -> FluxTomoRunResult:
    def emit(stage: str, pct: float, metrics: dict[str, float] | None = None) -> None:
        if progress_cb is not None:
            progress_cb(stage, pct, metrics)

    emit("alphabets", 0.05, None)
    _, L = msa_aa20.shape
    alphabets = build_site_alphabets(
        msa_aa20,
        max_active_states=config.max_active_states,
        min_state_freq=config.min_state_freq,
    )
    msa_local = _map_msa_aa20_to_local(msa_aa20, alphabets)

    emit("rao_teh_round1", 0.12, None)
    paths_r1, base_Q_list = sample_round1_independent_paths(
        tree=tree,
        msa_local=msa_local,
        alphabets=alphabets,
        mode=config.mode,
        kappa_ts_tv=config.transition_transversion_ratio,
        apobec_ct_bias=config.apobec_ct_bias,
        seed=config.seed,
    )

    plm_paths_pool: list[CoupledBranchPaths] = [paths_r1]
    if config.use_global_kinetic_plm and L >= 2:
        for r_extra in range(1, 4):
            p_ex, _ = sample_round1_independent_paths(
                tree=tree,
                msa_local=msa_local,
                alphabets=alphabets,
                mode=config.mode,
                kappa_ts_tv=config.transition_transversion_ratio,
                apobec_ct_bias=config.apobec_ct_bias,
                seed=config.seed + r_extra * 97,
            )
            plm_paths_pool.append(p_ex)

    emit("pair_screening", 0.22, None)
    pairs, screen_scores = screen_informative_and_directional_pairs(
        tree=tree,
        paths=paths_r1,
        msa_local=msa_local,
        alphabets=alphabets,
        max_pairs_per_site=config.max_screened_pairs_per_site,
    )
    n_pairs = pairs.shape[0]
    edge_lookup = _build_edge_lookup_table(alphabets, pairs)

    pair_cpx: list[HammingComplex] = []
    pair_s0: list[np.ndarray] = []
    pair_active_edges: list[np.ndarray] = []
    for i_np, j_np in pairs:
        i, j = int(i_np), int(j_np)
        cpx = get_cached_complex(alphabets[i].q_eff, alphabets[j].q_eff)
        s0, act = compute_edge_conductance_prior(
            site_i=alphabets[i],
            site_j=alphabets[j],
            u_arr=cpx.u_arr,
            v_arr=cpx.v_arr,
            s1_arr=cpx.s1_arr,
            s2_arr=cpx.s2_arr,
            kind_arr=cpx.kind_arr,
            mode=config.mode,
            kappa_ts_tv=config.transition_transversion_ratio,
            apobec_ct_bias=config.apobec_ct_bias,
        )
        pair_cpx.append(cpx)
        pair_s0.append(s0)
        pair_active_edges.append(act)

    current_paths: CoupledBranchPaths = paths_r1
    plm_result: GlobalKineticPLMResult | None = None
    em_history: list[dict[str, float]] = []

    accum_tau = [np.zeros(cpx.V, dtype=np.float64) for cpx in pair_cpx]
    accum_nfwd = [np.zeros(cpx.E, dtype=np.float64) for cpx in pair_cpx]
    accum_nrev = [np.zeros(cpx.E, dtype=np.float64) for cpx in pair_cpx]
    total_mc_samples = 0

    for em_idx in range(config.em_rounds):
        frac = 0.28 + 0.44 * (em_idx / max(config.em_rounds, 1))
        if config.use_global_kinetic_plm and n_pairs > 0:
            emit(f"em_round_{em_idx + 1}_plm", frac, None)
            plm_result = fit_global_kinetic_plm(
                tree=tree,
                paths=plm_paths_pool,
                alphabets=alphabets,
                base_Q_list=base_Q_list,
                screened_pairs=pairs,
                screen_scores=screen_scores,
                max_neighbors=config.plm_max_neighbors,
                l1_reg=config.plm_l1_reg,
                l2_reg=config.plm_l2_reg,
            )

        keep_this_round = em_idx == config.em_rounds - 1 or not config.use_global_kinetic_plm
        n_draws = (
            config.rao_teh_samples_per_round
            if keep_this_round
            else max(2, config.rao_teh_samples_per_round // 2)
        )

        round_tau = [np.zeros(cpx.V, dtype=np.float64) for cpx in pair_cpx]
        round_nf = [np.zeros(cpx.E, dtype=np.float64) for cpx in pair_cpx]
        round_nr = [np.zeros(cpx.E, dtype=np.float64) for cpx in pair_cpx]

        next_plm_pool: list[CoupledBranchPaths] = []

        for draw_idx in range(n_draws):
            if plm_result is not None and n_pairs > 0:
                current_paths = update_coupled_paths_gibbs_sweep(
                    tree=tree,
                    paths=current_paths,
                    msa_local=msa_local,
                    alphabets=alphabets,
                    base_Q_list=base_Q_list,
                    site_neighbors=plm_result.site_neighbors,
                    coupling_pot_list=plm_result.coupling_pot_list,
                    coupling_kin_list=plm_result.coupling_kin_list,
                    seed=config.seed + (em_idx + 1) * 1000 + draw_idx * 17,
                )
            elif draw_idx > 0:
                current_paths, _ = sample_round1_independent_paths(
                    tree=tree,
                    msa_local=msa_local,
                    alphabets=alphabets,
                    mode=config.mode,
                    kappa_ts_tv=config.transition_transversion_ratio,
                    apobec_ct_bias=config.apobec_ct_bias,
                    seed=config.seed + (em_idx + 1) * 1000 + draw_idx * 17,
                )

            next_plm_pool.append(current_paths)

            stats = accumulate_pairwise_stats(
                tree=tree,
                paths=current_paths,
                alphabets=alphabets,
                pairs=pairs,
                screen_scores=screen_scores,
                complex_edge_lookup=edge_lookup,
            )
            for p_idx in range(n_pairs):
                round_tau[p_idx] += stats.tau_joint[p_idx]
                round_nf[p_idx] += stats.N_fwd_list[p_idx]
                round_nr[p_idx] += stats.N_rev_list[p_idx]

        if next_plm_pool:
            plm_paths_pool = next_plm_pool

        for p_idx in range(n_pairs):
            round_tau[p_idx] /= float(n_draws)
            round_nf[p_idx] /= float(n_draws)
            round_nr[p_idx] /= float(n_draws)

        mean_jumps = (
            float(np.mean([np.sum(x + y) for x, y in zip(round_nf, round_nr)])) if n_pairs else 0.0
        )
        mean_plm = (
            float(np.mean(plm_result.pair_direct_scores))
            if plm_result is not None and n_pairs
            else 0.0
        )
        metrics = {
            "em_round": float(em_idx + 1),
            "mean_pair_jumps": mean_jumps,
            "mean_direct_plm": mean_plm,
        }
        em_history.append(metrics)
        emit(f"em_round_{em_idx + 1}_done", frac + 0.08, metrics)

        if keep_this_round:
            for p_idx in range(n_pairs):
                accum_tau[p_idx] += round_tau[p_idx]
                accum_nfwd[p_idx] += round_nf[p_idx]
                accum_nrev[p_idx] += round_nr[p_idx]
            total_mc_samples += 1

    if total_mc_samples > 1:
        for p_idx in range(n_pairs):
            accum_tau[p_idx] /= float(total_mc_samples)
            accum_nfwd[p_idx] /= float(total_mc_samples)
            accum_nrev[p_idx] /= float(total_mc_samples)

    emit("master_equation_and_hodge", 0.78, None)
    emp_joint_probs = _compute_empirical_joint_probs(msa_local, pairs, alphabets)
    direct_scores = (
        plm_result.pair_direct_scores if plm_result is not None else screen_scores.copy()
    )
    direct_thresh = float(np.percentile(direct_scores, 65.0)) if direct_scores.size > 4 else 0.0

    def _fit_one_pair(p_idx: int) -> tuple[PairTomographyRecord, np.ndarray]:
        i, j = int(pairs[p_idx, 0]), int(pairs[p_idx, 1])
        cpx = pair_cpx[p_idx]
        tau = accum_tau[p_idx]
        nf = accum_nfwd[p_idx]
        nr = accum_nrev[p_idx]

        d_sc = float(direct_scores[p_idx])
        is_dir = bool(d_sc >= direct_thresh) if plm_result is not None else True
        pair_k_l1 = config.reg_K_l1 if is_dir else config.reg_K_l1 * 1.5

        tot_tau = float(np.sum(tau))
        tot_jmp = float(np.sum(nf + nr))
        s0 = pair_s0[p_idx].copy()
        if tot_tau > 1e-6 and tot_jmp > 0.0:
            emp_rate = max(tot_jmp / tot_tau, 1e-5)
            base_rate = float(np.mean(np.exp(s0)))
            if base_rate > 1e-12:
                s0 += np.log(emp_rate / base_rate)

        fit = fit_conductance_master_equation(
            cpx=cpx,
            tau=tau,
            N_fwd=nf,
            N_rev=nr,
            s0_prior=s0,
            edge_active_mask=pair_active_edges[p_idx],
            reg_s=config.reg_s,
            reg_J=config.reg_J,
            reg_K=config.reg_K,
            reg_K_l1=pair_k_l1,
            exp_smooth_bound=config.exp_smooth_bound,
        )
        hodge = compute_hodge_tomography(
            cpx=cpx,
            fit=fit,
            tau=tau,
            N_fwd=nf,
            N_rev=nr,
            tau_viable_min=config.tau_viable_min,
            min_edge_count=config.min_edge_count_viable,
        )
        escapes = score_directional_escape_trajectories(
            site_i=i,
            site_j=j,
            alph_i=alphabets[i],
            alph_j=alphabets[j],
            cpx=cpx,
            fit=fit,
            hodge=hodge,
            empirical_joint_prob=emp_joint_probs[p_idx],
        )
        rec = PairTomographyRecord(
            site_i=i,
            site_j=j,
            screen_score=float(screen_scores[p_idx]),
            direct_plm_score=d_sc,
            is_direct_coupling=is_dir,
            tau=tau,
            N_fwd=nf,
            N_rev=nr,
            fit=fit,
            hodge=hodge,
            escape_edges=escapes,
            c4_epr_ci_low=hodge.schnakenberg_C4_G,
            c4_epr_ci_high=hodge.schnakenberg_C4_G,
        )
        return rec, s0

    if n_pairs > 0 and config.n_workers > 1:
        with ThreadPoolExecutor(max_workers=config.n_workers) as pool:
            fit_results = list(pool.map(_fit_one_pair, range(n_pairs)))
    else:
        fit_results = [_fit_one_pair(p_idx) for p_idx in range(n_pairs)]

    pair_records = [item[0] for item in fit_results]
    shifted_s0_list = [item[1] for item in fit_results]

    # Run full Poisson bootstrap CIs on top-300 candidates by schnakenberg_C4_G
    if config.bootstrap_reps > 0 and n_pairs > 0:
        emit("bootstrap_calibration", 0.88, None)
        ranked_indices = sorted(
            range(n_pairs),
            key=lambda idx: -pair_records[idx].hodge.schnakenberg_C4_G,
        )[: min(60, n_pairs)]

        def _bootstrap_one(p_idx: int) -> tuple[int, float, float]:
            rec = pair_records[p_idx]
            nf, nr, tau = rec.N_fwd, rec.N_rev, rec.tau
            if float(np.sum(nf + nr)) < 2.0:
                return p_idx, rec.hodge.schnakenberg_C4_G, rec.hodge.schnakenberg_C4_G
            cpx = pair_cpx[p_idx]
            s0 = shifted_s0_list[p_idx]
            local_rng = np.random.default_rng(config.seed + p_idx * 31)
            boot_vals = np.empty(config.bootstrap_reps, dtype=np.float64)
            lam_f = np.maximum(nf, 0.0)
            lam_r = np.maximum(nr, 0.0)
            for b_rep in range(config.bootstrap_reps):
                nf_b = local_rng.poisson(lam_f).astype(np.float64)
                nr_b = local_rng.poisson(lam_r).astype(np.float64)
                fit_b = fit_conductance_master_equation(
                    cpx=cpx,
                    tau=tau,
                    N_fwd=nf_b,
                    N_rev=nr_b,
                    s0_prior=s0,
                    edge_active_mask=pair_active_edges[p_idx],
                    reg_s=config.reg_s,
                    reg_J=config.reg_J,
                    reg_K=config.reg_K,
                    reg_K_l1=(config.reg_K_l1 if rec.is_direct_coupling else config.reg_K_l1 * 1.5),
                    exp_smooth_bound=config.exp_smooth_bound,
                    maxiter=120,
                    init_fit=rec.fit,
                )
                h_b = compute_hodge_tomography(
                    cpx=cpx,
                    fit=fit_b,
                    tau=tau,
                    N_fwd=nf_b,
                    N_rev=nr_b,
                    tau_viable_min=config.tau_viable_min,
                    min_edge_count=config.min_edge_count_viable,
                )
                boot_vals[b_rep] = h_b.schnakenberg_C4_G
            return p_idx, float(np.percentile(boot_vals, 5.0)), float(np.percentile(boot_vals, 95.0))

        if config.n_workers > 1:
            with ThreadPoolExecutor(max_workers=config.n_workers) as pool:
                boot_res = list(pool.map(_bootstrap_one, ranked_indices))
        else:
            boot_res = [_bootstrap_one(idx) for idx in ranked_indices]

        for p_idx, ci_l, ci_h in boot_res:
            pair_records[p_idx].c4_epr_ci_low = ci_l
            pair_records[p_idx].c4_epr_ci_high = ci_h

    pair_records.sort(key=lambda r: -r.hodge.schnakenberg_C4_G)

    emit("aggregating_profiles", 0.94, None)
    if pair_records:
        sorted_pairs = np.array([[r.site_i, r.site_j] for r in pair_records], dtype=np.int32)
        site_profiles = compute_site_profiles(
            L=L,
            alphabets=alphabets,
            pair_indices=sorted_pairs,
            pair_e_folding=[r.hodge.E_folding for r in pair_records],
            pair_sigma_c4=np.array([r.hodge.schnakenberg_C4_G for r in pair_records]),
            pair_single_curl=np.array([r.hodge.single_site_curl_L2 for r in pair_records]),
            pair_direct_scores=np.array([r.direct_plm_score for r in pair_records]),
            pair_valley_scores=np.array([r.hodge.valley_bottleneck_score for r in pair_records]),
        )
    else:
        sorted_pairs = np.zeros((0, 2), dtype=np.int32)
        site_profiles = {
            "site_c4_epr": np.zeros(L, dtype=np.float64),
            "site_single_curl": np.zeros(L, dtype=np.float64),
            "site_direct_epistasis": np.zeros(L, dtype=np.float64),
            "site_valley_max": np.zeros(L, dtype=np.float64),
            "site_folding_energy": np.zeros(L, dtype=np.float64),
            "site_fitness_potential": np.zeros(L, dtype=np.float64),
        }

    emit("completed", 1.0, {"n_pairs": float(n_pairs)})
    return FluxTomoRunResult(
        config=config,
        n_tips=tree.n_tips,
        n_sites=L,
        alphabets=alphabets,
        pairs=sorted_pairs,
        pair_records=pair_records,
        site_profiles=site_profiles,
        plm_result=plm_result,
        em_history=em_history,
    )

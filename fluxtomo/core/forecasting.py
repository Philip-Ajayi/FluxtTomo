from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fluxtomo.core.alphabet import AA_ALPHABET, SiteAlphabet
from fluxtomo.core.complex_topology import HammingComplex
from fluxtomo.core.hodge_tomography import HodgeTomographyResult
from fluxtomo.core.master_equation import MasterEquationFit


@dataclass(frozen=True)
class EscapeForecastEdge:
    """
    Directional evolutionary trajectory prediction along a single Hamming-1 edge (u -> v),
    separating short-term transient escape hazard from asymptotic steady-state cycling.
    """

    site_i: int
    site_j: int
    from_state: str
    to_state: str
    mutating_site: int
    outgoing_hazard: float  # p_obs(u) * W_{u->v}: short-term escape propensity from current pool
    net_flux_ness: float         # J_ness = pi_u W_uv - pi_v W_vu (asymptotic directional current)
    log_force: float             # omega_{u->v} = ln(W_uv / W_vu)
    epistatic_curl_share: float  # |omega_C4(e)| contribution to driving force
    causal_role: str             # "permissive_step" | "compensatory_lock" | "cycling_arm"


def score_directional_escape_trajectories(
    site_i: int,
    site_j: int,
    alph_i: SiteAlphabet,
    alph_j: SiteAlphabet,
    cpx: HammingComplex,
    fit: MasterEquationFit,
    hodge: HodgeTomographyResult,
    empirical_joint_prob: np.ndarray,
    top_k: int = 8,
) -> list[EscapeForecastEdge]:
    """
    Compute directional escape edges ranked by a combination of:
      1) Short-term outgoing hazard from observed circulating states: p_obs(u) * W_{u->v}
      2) Non-equilibrium epistatic curl magnitude |omega_C4(e)|
    Classifies edges as permissive (upstream opening) vs compensatory (epistatic lock-in)
    using relative local potential gradient vs C4 curl alignment.
    """
    qi, qj = alph_i.q_eff, alph_j.q_eff
    u_arr, v_arr = cpx.u_arr, cpx.v_arr
    W_f, W_r = fit.W_fwd, fit.W_rev
    J_ness = hodge.J_ness
    omega = fit.omega
    omega_c4 = hodge.omega_C4
    E_fold = hodge.E_folding

    candidates: list[EscapeForecastEdge] = []
    labels_i = alph_i.labels
    labels_j = alph_j.labels

    for e_id in range(cpx.E):
        u = int(u_arr[e_id])
        v = int(v_arr[e_id])
        au, cu = divmod(u, qj)
        av, cv = divmod(v, qj)

        # Pick dominant flow direction
        if J_ness[e_id] >= 0.0:
            src, dst = u, v
            rate_dir = float(W_f[e_id])
            j_dir = float(J_ness[e_id])
            w_dir = float(omega[e_id])
            c4_dir = float(omega_c4[e_id])
            sa, sc = au, cu
            da, dc = av, cv
        else:
            src, dst = v, u
            rate_dir = float(W_r[e_id])
            j_dir = -float(J_ness[e_id])
            w_dir = -float(omega[e_id])
            c4_dir = -float(omega_c4[e_id])
            sa, sc = av, cv
            da, dc = au, cu

        hazard = float(empirical_joint_prob[src]) * rate_dir
        if hazard <= 1e-9 and j_dir <= 1e-9:
            continue

        dE_step = float(E_fold[dst] - E_fold[src])
        if dE_step > 0.15 and c4_dir > 0.05:
            role = "permissive_step"
        elif dE_step <= -0.15 and abs(c4_dir) > 0.05:
            role = "compensatory_lock"
        else:
            role = "cycling_arm"

        mut_site = site_i if sa != da else site_j
        candidates.append(
            EscapeForecastEdge(
                site_i=site_i,
                site_j=site_j,
                from_state=f"{labels_i[sa]}{labels_j[sc]}",
                to_state=f"{labels_i[da]}{labels_j[dc]}",
                mutating_site=mut_site,
                outgoing_hazard=hazard,
                net_flux_ness=j_dir,
                log_force=w_dir,
                epistatic_curl_share=abs(c4_dir),
                causal_role=role,
            )
        )

    candidates.sort(
        key=lambda x: -(x.outgoing_hazard * (1.0 + x.epistatic_curl_share) + 0.1 * x.net_flux_ness)
    )
    return candidates[:top_k]


def compute_site_profiles(
    L: int,
    alphabets: list[SiteAlphabet],
    pair_indices: np.ndarray,
    pair_e_folding: list[np.ndarray],
    pair_sigma_c4: np.ndarray,
    pair_single_curl: np.ndarray,
    pair_direct_scores: np.ndarray,
    pair_valley_scores: np.ndarray,
) -> dict[str, np.ndarray]:
    """
    Aggregate pairwise Hodge tomography fields onto single-site 1D profiles (L,)
    for 3D structure painting (Phi folding stability vs C4 Red-Queen conflict).
    """
    site_c4_epr = np.zeros(L, dtype=np.float64)
    site_single_curl = np.zeros(L, dtype=np.float64)
    site_direct_epistasis = np.zeros(L, dtype=np.float64)
    site_valley_max = np.zeros(L, dtype=np.float64)
    site_energy_mean = np.zeros(L, dtype=np.float64)
    site_counts = np.zeros(L, dtype=np.float64)

    for p_idx, (i_np, j_np) in enumerate(pair_indices):
        i, j = int(i_np), int(j_np)
        qi, qj = alphabets[i].q_eff, alphabets[j].q_eff
        epr_c4 = float(pair_sigma_c4[p_idx])
        sc_curl = float(pair_single_curl[p_idx])
        d_sc = float(pair_direct_scores[p_idx])
        v_sc = float(pair_valley_scores[p_idx])

        site_c4_epr[i] += epr_c4
        site_c4_epr[j] += epr_c4
        site_single_curl[i] += sc_curl
        site_single_curl[j] += sc_curl
        site_direct_epistasis[i] += d_sc
        site_direct_epistasis[j] += d_sc
        if v_sc > site_valley_max[i]:
            site_valley_max[i] = v_sc
        if v_sc > site_valley_max[j]:
            site_valley_max[j] = v_sc

        # Marginalize pair folding energy by empirical partner frequencies
        E_mat = pair_e_folding[p_idx].reshape(qi, qj)
        ei_marg = E_mat @ alphabets[j].empirical_freq
        ei_marg = ei_marg - float(np.mean(ei_marg))
        ej_marg = alphabets[i].empirical_freq @ E_mat
        ej_marg = ej_marg - float(np.mean(ej_marg))
        site_energy_mean[i] += float(np.dot(alphabets[i].empirical_freq, ei_marg))
        site_energy_mean[j] += float(np.dot(alphabets[j].empirical_freq, ej_marg))
        site_counts[i] += 1.0
        site_counts[j] += 1.0

    denom = np.maximum(site_counts, 1.0)
    site_energy_mean /= denom
    site_single_curl /= denom
    return {
        "site_c4_epr": site_c4_epr,
        "site_single_curl": site_single_curl,
        "site_direct_epistasis": site_direct_epistasis,
        "site_valley_max": site_valley_max,
        "site_folding_energy": site_energy_mean,
        "site_fitness_potential": -site_energy_mean,
    }

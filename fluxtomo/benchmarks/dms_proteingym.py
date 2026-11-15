from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
from scipy.stats import spearmanr

from fluxtomo.benchmarks.gillespie_sim import make_equilibrium_landscape, simulate_tree_gillespie
from fluxtomo.config import PipelineConfig
from fluxtomo.core.alphabet import AA_INDEX
from fluxtomo.core.pipeline import FluxTomoRunResult, run_fluxtomo_pipeline


@dataclass
class DMSCalibrationResult:
    n_variants_total: int
    n_variants_scored: int
    spearman_phi_vs_dms: float
    spearman_pvalue: float
    spearman_single_only: float
    spearman_double_epistasis: float


_MUT_TOKEN_RE = re.compile(r"^([A-Za-z])(\d+)([A-Za-z])$")


def _extract_site_aa_phi_tables(result: FluxTomoRunResult) -> list[np.ndarray]:
    """
    Marginalize pairwise Phi_fitness(a, c) onto per-site residue fitness vectors phi_i(a)
    weighted by partner empirical frequencies and direct coupling relevance.
    """
    L = result.n_sites
    phi_tables = [np.zeros(a.q_eff, dtype=np.float64) for a in result.alphabets]
    weights = np.zeros(L, dtype=np.float64)

    for rec in result.pair_records:
        i, j = rec.site_i, rec.site_j
        qi, qj = result.alphabets[i].q_eff, result.alphabets[j].q_eff
        phi_mat = rec.hodge.Phi_fitness.reshape(qi, qj)
        w = max(rec.direct_plm_score, 0.05)

        marg_i = phi_mat @ result.alphabets[j].empirical_freq
        marg_j = result.alphabets[i].empirical_freq @ phi_mat
        phi_tables[i] += w * (marg_i - float(np.mean(marg_i)))
        phi_tables[j] += w * (marg_j - float(np.mean(marg_j)))
        weights[i] += w
        weights[j] += w

    for i in range(L):
        if weights[i] > 0.0:
            phi_tables[i] /= weights[i]
    return phi_tables


def score_dms_variants(
    result: FluxTomoRunResult,
    variants: list[tuple[str, float]],
    site_index_offset: int = -1,
) -> DMSCalibrationResult:
    """
    Score single and double mutations (ProteinGym / Bloom Lab format e.g. 'A12V' or 'A12V:D45E')
    using FluxTomo's equilibrium fitness potential Phi_fitness (decoupled from non-equilibrium curls).
    site_index_offset=-1 converts 1-based PDB/DMS numbering to 0-based MSA coordinates.
    """
    phi_tables = _extract_site_aa_phi_tables(result)
    pair_lookup = {(r.site_i, r.site_j): r for r in result.pair_records}

    pred_all: list[float] = []
    obs_all: list[float] = []
    pred_single: list[float] = []
    obs_single: list[float] = []
    pred_double: list[float] = []
    obs_double: list[float] = []

    for mut_str, dms_val in variants:
        tokens = [t.strip() for t in re.split(r"[:;,/]+", mut_str) if t.strip()]
        parsed_muts: list[tuple[int, int, int]] = []
        valid = True
        for tok in tokens:
            m = _MUT_TOKEN_RE.match(tok)
            if not m:
                valid = False
                break
            wt_ch, pos_s, mut_ch = m.group(1).upper(), int(m.group(2)), m.group(3).upper()
            msa_pos = pos_s + site_index_offset
            if not (0 <= msa_pos < result.n_sites):
                valid = False
                break
            wt_20 = AA_INDEX.get(wt_ch, -1)
            mut_20 = AA_INDEX.get(mut_ch, -1)
            if wt_20 < 0 or mut_20 < 0:
                valid = False
                break
            salph = result.alphabets[msa_pos]
            wt_loc = int(salph.aa20_to_local[wt_20])
            mut_loc = int(salph.aa20_to_local[mut_20])
            if wt_loc < 0 or mut_loc < 0:
                valid = False
                break
            parsed_muts.append((msa_pos, wt_loc, mut_loc))

        if not valid or not parsed_muts:
            continue

        if len(parsed_muts) == 1:
            pos, wt_loc, mut_loc = parsed_muts[0]
            delta_phi = float(phi_tables[pos][mut_loc] - phi_tables[pos][wt_loc])
            pred_all.append(delta_phi)
            obs_all.append(dms_val)
            pred_single.append(delta_phi)
            obs_single.append(dms_val)
        elif len(parsed_muts) == 2:
            (p1, w1, m1), (p2, w2, m2) = parsed_muts
            if p1 > p2:
                p1, w1, m1, p2, w2, m2 = p2, w2, m2, p1, w1, m1
            rec = pair_lookup.get((p1, p2))
            if rec is not None:
                qj = result.alphabets[p2].q_eff
                delta_phi = float(
                    rec.hodge.Phi_fitness[m1 * qj + m2] - rec.hodge.Phi_fitness[w1 * qj + w2]
                )
            else:
                delta_phi = float(
                    (phi_tables[p1][m1] - phi_tables[p1][w1])
                    + (phi_tables[p2][m2] - phi_tables[p2][w2])
                )
            pred_all.append(delta_phi)
            obs_all.append(dms_val)
            pred_double.append(delta_phi)
            obs_double.append(dms_val)
        else:
            delta_phi = sum(
                float(phi_tables[pos][m] - phi_tables[pos][w]) for pos, w, m in parsed_muts
            )
            pred_all.append(delta_phi)
            obs_all.append(dms_val)

    def _safe_spearman(x: list[float], y: list[float]) -> tuple[float, float]:
        if len(x) < 4 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
            return 0.0, 1.0
        r, p = spearmanr(x, y)
        return (float(r), float(p)) if np.isfinite(r) else (0.0, 1.0)

    rho_all, p_all = _safe_spearman(pred_all, obs_all)
    rho_single, _ = _safe_spearman(pred_single, obs_single)
    rho_double, _ = _safe_spearman(pred_double, obs_double)

    return DMSCalibrationResult(
        n_variants_total=len(variants),
        n_variants_scored=len(pred_all),
        spearman_phi_vs_dms=rho_all,
        spearman_pvalue=p_all,
        spearman_single_only=rho_single,
        spearman_double_epistasis=rho_double,
    )


def evaluate_proteingym_csv(
    result: FluxTomoRunResult,
    dms_csv_path: Path,
    mutant_col: str = "mutant",
    score_col: str = "DMS_score",
    site_index_offset: int = -1,
) -> DMSCalibrationResult:
    """Evaluate a ProteinGym / Bloom Lab DMS CSV directly against a FluxTomoRunResult."""
    variants: list[tuple[str, float]] = []
    with open(dms_csv_path, "r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            mut_s = (row.get(mutant_col) or "").strip()
            score_s = (row.get(score_col) or "").strip()
            if not mut_s or not score_s:
                continue
            try:
                variants.append((mut_s, float(score_s)))
            except ValueError:
                continue
    return score_dms_variants(result, variants, site_index_offset=site_index_offset)


def evaluate_synthetic_dms_benchmark(n_tips: int = 160, seed: int = 42) -> DMSCalibrationResult:
    """
    Generate an equilibrium folding landscape, simulate deep phylogenetic sampling,
    evaluate all 1- and 2-site mutant fitness changes -(E_mut - E_wt), and verify
    FluxTomo Phi_fitness recovers DMS scores accurately.
    """
    land = make_equilibrium_landscape(L=8, q=4, seed=seed)
    sim = simulate_tree_gillespie(land, n_tips=n_tips, mean_height=2.2, seed=seed)
    cfg = PipelineConfig(
        mode="protein_aa",
        max_active_states=6,
        min_state_freq=0.002,
        max_screened_pairs_per_site=12.0,
        em_rounds=2,
        rao_teh_samples_per_round=6,
        bootstrap_reps=0,
        n_workers=2,
        seed=seed,
    )
    res = run_fluxtomo_pipeline(sim.tree, sim.msa_aa20, cfg)

    # Wild-type consensus sequence in local 0..q-1 coordinates
    from fluxtomo.core.alphabet import AA_ALPHABET

    wt_local = np.array([int(np.argmin(land.h[i])) for i in range(land.L)], dtype=np.int32)
    variants: list[tuple[str, float]] = []

    def _seq_energy(seq_loc: np.ndarray) -> float:
        e = float(sum(land.h[i, seq_loc[i]] for i in range(land.L)))
        for i in range(land.L):
            for j in range(i + 1, land.L):
                e += float(land.J[i, j, seq_loc[i], seq_loc[j]])
        return e

    e_wt = _seq_energy(wt_local)
    # All single mutants
    for i in range(land.L):
        wt_aa = AA_ALPHABET[int(land.alphabet_aa20[wt_local[i]])]
        for m in range(land.q):
            if m == wt_local[i]:
                continue
            mut_seq = wt_local.copy()
            mut_seq[i] = m
            mut_aa = AA_ALPHABET[int(land.alphabet_aa20[m])]
            dms_fitness = -(_seq_energy(mut_seq) - e_wt)
            variants.append((f"{wt_aa}{i + 1}{mut_aa}", dms_fitness))

    # Double mutants on coupled pairs
    for i, j in sorted(land.true_equilibrium_pairs):
        w1 = AA_ALPHABET[int(land.alphabet_aa20[wt_local[i]])]
        w2 = AA_ALPHABET[int(land.alphabet_aa20[wt_local[j]])]
        for m1 in range(land.q):
            if m1 == wt_local[i]:
                continue
            a1 = AA_ALPHABET[int(land.alphabet_aa20[m1])]
            for m2 in range(land.q):
                if m2 == wt_local[j]:
                    continue
                a2 = AA_ALPHABET[int(land.alphabet_aa20[m2])]
                mut_seq = wt_local.copy()
                mut_seq[i] = m1
                mut_seq[j] = m2
                dms_fitness = -(_seq_energy(mut_seq) - e_wt)
                variants.append((f"{w1}{i + 1}{a1}:{w2}{j + 1}{a2}", dms_fitness))

    return score_dms_variants(res, variants, site_index_offset=-1)

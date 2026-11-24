from __future__ import annotations

from dataclasses import dataclass
from io import StringIO
from pathlib import Path

from Bio import Phylo
import numpy as np

from fluxtomo.benchmarks.gillespie_sim import (
    make_red_queen_chain_landscape,
    simulate_tree_gillespie,
)
from fluxtomo.bio.baselines import run_equilibrium_potts_baseline, run_undirected_mi_baseline
from fluxtomo.bio.external_tools import extract_tip_dates_from_headers
from fluxtomo.bio.fasta_tree import (
    maybe_translate_codon_msa,
    parse_fasta,
    parse_newick_to_binary_tree,
)
from fluxtomo.config import PipelineConfig
from fluxtomo.core.alphabet import encode_msa_to_aa20
from fluxtomo.core.pipeline import run_fluxtomo_pipeline


@dataclass
class ChronologicalSplitResult:
    cutoff_time: float
    n_early_tips: int
    n_late_tips: int
    n_emerging_pairs: int
    fluxtomo_auroc: float
    potts_auroc: float
    mi_auroc: float
    fluxtomo_precision_at_k: float
    potts_precision_at_k: float


def prune_newick_to_tip_subset(newick_str: str, keep_tips: set[str]) -> str:
    """
    O(N) bottom-up phylogenetic tree pruner preserving exact patristic branch lengths
    among keep_tips and collapsing single-child internal nodes.
    """
    tree_obj = Phylo.read(StringIO(newick_str), "newick")

    def _prune_clade(clade):
        if clade.is_terminal():
            return clade if (clade.name in keep_tips) else None

        kept_children = []
        for ch in clade.clades:
            pruned_ch = _prune_clade(ch)
            if pruned_ch is not None:
                kept_children.append(pruned_ch)

        if not kept_children:
            return None
        if len(kept_children) == 1:
            only = kept_children[0]
            bl_parent = float(clade.branch_length or 0.0)
            bl_child = float(only.branch_length or 0.0)
            only.branch_length = bl_parent + bl_child
            return only
        clade.clades = kept_children
        return clade

    new_root = _prune_clade(tree_obj.root)
    if new_root is None:
        raise ValueError("No tips remained after chronological tree pruning.")
    tree_obj.root = new_root
    tree_obj.root.branch_length = 0.0
    buf = StringIO()
    Phylo.write(tree_obj, buf, "newick")
    return buf.getvalue().strip()


def _auroc_binary(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / float(pos.size * neg.size)


def evaluate_chronological_split(
    msa_aa20: np.ndarray,
    seq_ids: list[str],
    newick_str: str,
    tip_dates: dict[str, float],
    config: PipelineConfig,
    early_quantile: float = 0.65,
    emergence_delta_min: float = 0.04,
) -> ChronologicalSplitResult:
    """
    Train strictly on early-epoch tips (t <= t_0) and evaluate prediction of
    emerging coupled mutation pairs in the held-out late epoch (t > t_0).
    """
    valid_dates = [tip_dates[sid] for sid in seq_ids if sid in tip_dates]
    if len(valid_dates) < 10:
        raise ValueError("Need at least 10 dated tips for chronological split evaluation.")

    cutoff = float(np.quantile(valid_dates, early_quantile))
    early_idx = [i for i, sid in enumerate(seq_ids) if tip_dates.get(sid, cutoff + 1.0) <= cutoff]
    late_idx = [i for i, sid in enumerate(seq_ids) if tip_dates.get(sid, -1e9) > cutoff]

    if len(early_idx) < 6 or len(late_idx) < 4:
        raise ValueError(
            f"Chronological split unbalanced: early={len(early_idx)}, late={len(late_idx)}."
        )

    early_ids = [seq_ids[i] for i in early_idx]
    early_msa = msa_aa20[early_idx]
    late_msa = msa_aa20[late_idx]

    early_nwk = prune_newick_to_tip_subset(newick_str, set(early_ids))
    early_tree, _ = parse_newick_to_binary_tree(early_nwk, early_ids)

    res_early = run_fluxtomo_pipeline(early_tree, early_msa, config)
    if not res_early.pair_records:
        raise RuntimeError("No screened pairs produced on early-epoch subtree.")

    _, potts_scores = run_equilibrium_potts_baseline(early_msa, res_early.alphabets, res_early.pairs)
    _, mi_scores = run_undirected_mi_baseline(early_msa, res_early.alphabets, res_early.pairs)

    # Identify late-epoch emerging joint transitions per pair
    n_pairs = len(res_early.pair_records)
    labels = np.zeros(n_pairs, dtype=np.int32)
    flux_scores = np.zeros(n_pairs, dtype=np.float64)

    for p_idx, rec in enumerate(res_early.pair_records):
        i, j = rec.site_i, rec.site_j
        # Dominant emerging residue surge score on pair (i, j)
        ci_e, cj_e = early_msa[:, i], early_msa[:, j]
        ci_l, cj_l = late_msa[:, i], late_msa[:, j]

        ve = (ci_e >= 0) & (cj_e >= 0)
        vl = (ci_l >= 0) & (cj_l >= 0)
        emerged = False
        if np.any(ve) and np.any(vl):
            codes_e = ci_e[ve] * 20 + cj_e[ve]
            codes_l = ci_l[vl] * 20 + cj_l[vl]
            pe = np.bincount(codes_e, minlength=400).astype(np.float64) / float(np.sum(ve))
            pl = np.bincount(codes_l, minlength=400).astype(np.float64) / float(np.sum(vl))
            max_surge = float(np.max(pl - pe))
            if max_surge >= emergence_delta_min:
                emerged = True
        labels[p_idx] = 1 if emerged else 0

        top_hazard = rec.escape_edges[0].outgoing_hazard if rec.escape_edges else 0.0
        flux_scores[p_idx] = rec.hodge.schnakenberg_C4_G * (1.0 + 2.0 * top_hazard)

    # Fallback: if all or zero pairs met delta_min, mark top-15% frequency-shifting pairs
    if int(np.sum(labels)) == 0 or int(np.sum(labels)) == n_pairs:
        surges = np.zeros(n_pairs, dtype=np.float64)
        for p_idx, rec in enumerate(res_early.pair_records):
            i, j = rec.site_i, rec.site_j
            ve = (early_msa[:, i] >= 0) & (early_msa[:, j] >= 0)
            vl = (late_msa[:, i] >= 0) & (late_msa[:, j] >= 0)
            if np.any(ve) and np.any(vl):
                pe = np.bincount(early_msa[ve, i] * 20 + early_msa[ve, j], minlength=400) / float(np.sum(ve))
                pl = np.bincount(late_msa[vl, i] * 20 + late_msa[vl, j], minlength=400) / float(np.sum(vl))
                surges[p_idx] = float(np.max(pl - pe))
        thresh = float(np.percentile(surges, 85.0))
        labels = (surges >= thresh).astype(np.int32)

    k_pos = max(1, int(np.sum(labels)))
    flux_order = np.argsort(-flux_scores)[:k_pos]
    potts_order = np.argsort(-potts_scores)[:k_pos]

    return ChronologicalSplitResult(
        cutoff_time=cutoff,
        n_early_tips=len(early_idx),
        n_late_tips=len(late_idx),
        n_emerging_pairs=int(np.sum(labels)),
        fluxtomo_auroc=_auroc_binary(flux_scores, labels),
        potts_auroc=_auroc_binary(potts_scores, labels),
        mi_auroc=_auroc_binary(mi_scores, labels),
        fluxtomo_precision_at_k=float(np.mean(labels[flux_order])),
        potts_precision_at_k=float(np.mean(labels[potts_order])),
    )


def run_chronological_from_files(
    fasta_path: Path,
    tree_path: Path,
    config: PipelineConfig,
    dates_tsv: Path | None = None,
    early_quantile: float = 0.65,
) -> ChronologicalSplitResult:
    records = parse_fasta(fasta_path)
    seq_ids = [r.seq_id for r in records]
    aa_seqs = maybe_translate_codon_msa(records)
    msa_aa20 = encode_msa_to_aa20(aa_seqs)
    nwk_str = tree_path.read_text(encoding="utf-8").strip()

    tip_dates: dict[str, float] = {}
    if dates_tsv is not None and dates_tsv.exists():
        for line in dates_tsv.read_text(encoding="utf-8").splitlines()[1:]:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                try:
                    tip_dates[parts[0]] = float(parts[1])
                except ValueError:
                    pass
    else:
        tip_dates = extract_tip_dates_from_headers(records)

    return evaluate_chronological_split(
        msa_aa20=msa_aa20,
        seq_ids=seq_ids,
        newick_str=nwk_str,
        tip_dates=tip_dates,
        config=config,
        early_quantile=early_quantile,
    )


def evaluate_chronological_gillespie_benchmark(
    n_tips: int = 160, seed: int = 42
) -> ChronologicalSplitResult:
    """
    Time-stamped Gillespie arms-race benchmark evaluating early-subtree t <= t_0
    forecasting of late-epoch t > t_0 adaptive sweeps.
    """
    land = make_red_queen_chain_landscape(L=10, q=4, seed=seed)
    sim = simulate_tree_gillespie(land, n_tips=n_tips, mean_height=2.4, seed=seed)
    cfg = PipelineConfig(
        mode="protein_aa",
        max_active_states=6,
        min_state_freq=0.005,
        max_screened_pairs_per_site=12.0,
        em_rounds=2,
        rao_teh_samples_per_round=6,
        bootstrap_reps=0,
        n_workers=2,
        seed=seed,
    )
    return evaluate_chronological_split(
        msa_aa20=sim.msa_aa20,
        seq_ids=sim.seq_ids,
        newick_str=sim.newick_str,
        tip_dates=sim.tip_dates,
        config=cfg,
        early_quantile=0.65,
        emergence_delta_min=0.03,
    )

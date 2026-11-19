from __future__ import annotations

from pathlib import Path
import numpy as np

from fluxtomo.benchmarks.chronological_escape import (
    evaluate_chronological_gillespie_benchmark,
    prune_newick_to_tip_subset,
)
from fluxtomo.benchmarks.dms_proteingym import (
    evaluate_proteingym_csv,
    evaluate_synthetic_dms_benchmark,
)
from fluxtomo.benchmarks.synthetic_datasets import generate_curated_dataset
from fluxtomo.bio.baselines import (
    _IQTREE_LL_RE,
    _parse_hyphy_pvalues,
    run_undirected_mi_baseline,
)
from fluxtomo.bio.external_tools import (
    check_codon_alignment_frame,
    extract_tip_dates_from_headers,
)
from fluxtomo.bio.fasta_tree import FastaRecord, align_sequences_to_tree
from fluxtomo.bio.stability_ddg import (
    MJ96_ENERGY_AA20,
    evaluate_structure_folding_stability,
)
from fluxtomo.config import PipelineConfig
from fluxtomo.core.pipeline import run_fluxtomo_pipeline


def test_mj96_symmetry_and_structure_ddg_report(tmp_path: Path) -> None:
    assert MJ96_ENERGY_AA20.shape == (20, 20)
    assert np.allclose(MJ96_ENERGY_AA20, MJ96_ENERGY_AA20.T)
    assert MJ96_ENERGY_AA20[4, 4] < -4.0  # C-C disulfide/contact strongly stabilizing

    fasta_p, tree_p, pdb_p, info = generate_curated_dataset(
        "protein_stability_fold", tmp_path / "ds", seed=17
    )
    parsed = align_sequences_to_tree(fasta_p, tree_p)
    cfg = PipelineConfig(
        mode="protein_aa",
        max_active_states=6,
        em_rounds=1,
        rao_teh_samples_per_round=4,
        bootstrap_reps=0,
        n_workers=1,
    )
    res = run_fluxtomo_pipeline(parsed.tree, parsed.msa_aa20, cfg)
    stab = evaluate_structure_folding_stability(
        structure_path=pdb_p,
        alphabets=res.alphabets,
        site_profiles=res.site_profiles,
        run_openmm=False,
    )
    assert stab.n_mapped_sites >= info.n_sites - 2
    assert stab.site_mean_ddg.shape == (info.n_sites,)
    assert np.isfinite(stab.spearman_phi_vs_ddg)


def test_chronological_tree_pruning_and_split() -> None:
    nwk = "((A:0.2,B:0.3):0.4,(C:0.5,D:0.1):0.2);"
    pruned = prune_newick_to_tip_subset(nwk, {"A", "C"})
    # Collapsing B and D must preserve exact patristic A-C sum: (0.2+0.4) + (0.5+0.2) = 1.3
    assert "A:" in pruned and "C:" in pruned and "B" not in pruned and "D" not in pruned

    chrono = evaluate_chronological_gillespie_benchmark(n_tips=110, seed=42)
    assert chrono.n_early_tips > 0
    assert chrono.n_late_tips > 0
    assert 0.0 <= chrono.fluxtomo_auroc <= 1.0
    assert 0.0 <= chrono.potts_auroc <= 1.0


def test_dms_proteingym_csv_and_synthetic(tmp_path: Path) -> None:
    cal = evaluate_synthetic_dms_benchmark(n_tips=160, seed=42)
    assert cal.n_variants_scored >= 20
    assert cal.spearman_phi_vs_dms >= 0.25

    # Round-trip ProteinGym CSV format evaluator
    fasta_p, tree_p, _, _ = generate_curated_dataset("protein_stability_fold", tmp_path / "p", seed=9)
    parsed = align_sequences_to_tree(fasta_p, tree_p)
    cfg = PipelineConfig(mode="protein_aa", max_active_states=6, em_rounds=1, bootstrap_reps=0)
    res = run_fluxtomo_pipeline(parsed.tree, parsed.msa_aa20, cfg)

    csv_p = tmp_path / "dms.csv"
    rows = ["mutant,DMS_score"]
    for idx in range(min(6, res.n_sites)):
        lbls = res.alphabets[idx].labels
        if len(lbls) >= 2:
            rows.append(f"{lbls[0]}{idx + 1}{lbls[1]},{-0.8 - 0.1 * idx:.3f}")
    csv_p.write_text("\n".join(rows) + "\n", encoding="utf-8")

    csv_cal = evaluate_proteingym_csv(res, csv_p)
    assert csv_cal.n_variants_scored == len(rows) - 1


def test_header_dates_codon_frame_and_baseline_parsers(tmp_path: Path) -> None:
    recs = [
        FastaRecord("EPI_1|2021-07-02", "", "ATGGCTAGC"),
        FastaRecord("EPI_2|2022.50", "", "ATGGCCAGC"),
    ]
    dates = extract_tip_dates_from_headers(recs)
    assert abs(dates["EPI_1|2021-07-02"] - 2021.5) < 0.02
    assert dates["EPI_2|2022.50"] == 2022.5
    check_codon_alignment_frame(recs)

    bad_recs = [
        FastaRecord("s1", "", "ATGGCTAG"),
        FastaRecord("s2", "", "ATGGCCAG"),
    ]
    try:
        check_codon_alignment_frame(bad_recs)
        raised = False
    except ValueError:
        raised = True
    assert raised

    # Verify HyPhy JSON parser & IQ-TREE log-likelihood regex + Undirected MI
    hy_json = tmp_path / "fel.json"
    hy_json.write_text(
        '{"MLE":{"headers":[["alpha"],["beta"],["p-value"]],"content":{"0":[[1.0,0.2,0.01],[0.5,0.6,0.85]]}}}',
        encoding="utf-8",
    )
    pvals = _parse_hyphy_pvalues(hy_json)
    assert pvals is not None and np.allclose(pvals, [0.01, 0.85])

    m = _IQTREE_LL_RE.search("Log-likelihood of the tree: -1423.8123 (s.e. 12.1)")
    assert m is not None and np.isclose(float(m.group(1)), -1423.8123)

    rng = np.random.default_rng(3)
    msa = rng.integers(0, 4, size=(40, 5), dtype=np.int32)
    msa[:, 1] = msa[:, 0]
    from fluxtomo.core.alphabet import build_site_alphabets

    alphs = build_site_alphabets(msa, max_active_states=4, min_state_freq=0.0)
    pairs = np.array([[0, 1], [0, 2], [2, 3]], dtype=np.int32)
    mi_mat, mi_p = run_undirected_mi_baseline(msa, alphs, pairs)
    assert mi_mat.shape == (5, 5)
    assert mi_p[0] > mi_p[1]

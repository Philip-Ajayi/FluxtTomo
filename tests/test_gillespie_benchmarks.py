from __future__ import annotations

from pathlib import Path

from fluxtomo.benchmarks.synthetic_datasets import generate_curated_dataset
from fluxtomo.benchmarks.validation_suite import evaluate_benchmark_suite
from fluxtomo.bio.fasta_tree import align_sequences_to_tree
from fluxtomo.bio.storage_hdf5 import export_run_tsv, load_pair_detail_hdf5, load_run_hdf5, save_run_hdf5
from fluxtomo.bio.structure_3d import map_profiles_to_structure
from fluxtomo.config import PipelineConfig
from fluxtomo.core.pipeline import run_fluxtomo_pipeline


def test_gillespie_benchmark_suite_and_negative_controls() -> None:
    report = evaluate_benchmark_suite(n_tips=120, seed=42)
    assert report.all_checks_passed, repr(report)
    assert report.red_queen_auroc >= 0.85
    assert report.red_queen_auroc > report.potts_blindness_auroc
    assert report.apobec3_mean_single_epr > 2.0 * report.apobec3_mean_c4_epr
    assert report.folding_potential_spearman > 0.4


def test_curated_preset_hdf5_and_3d_mapping(tmp_path: Path) -> None:
    fasta_p, tree_p, pdb_p, info = generate_curated_dataset(
        "spike_rbd_arms_race", tmp_path / "preset", seed=42
    )
    parsed = align_sequences_to_tree(fasta_p, tree_p)
    cfg = PipelineConfig(
        mode="viral_codon_nt",
        max_active_states=6,
        em_rounds=2,
        rao_teh_samples_per_round=4,
        bootstrap_reps=5,
        n_workers=1,
    )
    res = run_fluxtomo_pipeline(parsed.tree, parsed.msa_aa20, cfg)
    assert len(res.pair_records) > 0

    h5_p = save_run_hdf5(res, tmp_path / "out.h5")
    loaded = load_run_hdf5(h5_p)
    assert loaded["n_sites"] == info.n_sites
    top_pair = loaded["pair_summary"][0]
    detail = load_pair_detail_hdf5(h5_p, top_pair["site_i"], top_pair["site_j"])
    assert len(detail["omega_C4"]) > 0

    p_tsv, s_tsv = export_run_tsv(res, tmp_path)
    assert p_tsv.exists() and s_tsv.exists()

    smap = map_profiles_to_structure(
        structure_path=pdb_p,
        ref_sequence_aa=parsed.sequences_aa[0],
        site_profiles=res.site_profiles,
        top_pairs=[(top_pair["site_i"], top_pair["site_j"], top_pair["schnakenberg_C4_G"])],
        out_dir=tmp_path / "s3d",
    )
    assert smap.annotated_pdb_path.exists()
    assert smap.pymol_script_path.exists()
    assert smap.chimerax_script_path.exists()
    assert len(smap.msa_to_resnum) >= info.n_sites - 2

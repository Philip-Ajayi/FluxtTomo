from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import numpy as np
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table
import typer

from fluxtomo.benchmarks.chronological_escape import run_chronological_from_files
from fluxtomo.benchmarks.dms_proteingym import evaluate_proteingym_csv
from fluxtomo.benchmarks.synthetic_datasets import CURATED_PRESETS, generate_curated_dataset
from fluxtomo.benchmarks.validation_suite import evaluate_benchmark_suite
from fluxtomo.bio.baselines import run_external_baselines
from fluxtomo.bio.external_tools import prepare_msa_and_tree
from fluxtomo.bio.stability_ddg import evaluate_structure_folding_stability
from fluxtomo.bio.storage_hdf5 import export_run_tsv, save_run_hdf5
from fluxtomo.bio.structure_3d import map_profiles_to_structure
from fluxtomo.config import PipelineConfig
from fluxtomo.core.pipeline import run_fluxtomo_pipeline

app = typer.Typer(
    name="fluxtomo",
    help="Conductance-parameterized non-equilibrium evolutionary flux tomography engine.",
    no_args_is_help=True,
)
console = Console()


@app.command("run")
def run_command(
    fasta: Path = typer.Option(..., "--fasta", "-f", exists=True, help="Input MSA or unaligned FASTA"),
    tree: Optional[Path] = typer.Option(None, "--tree", "-t", help="Optional rooted Newick tree"),
    pdb: Optional[Path] = typer.Option(None, "--pdb", "-p", help="Optional 3D PDB/mmCIF structure"),
    dates_tsv: Optional[Path] = typer.Option(None, "--dates", help="Optional tip dates TSV (name\\tdecimal_year)"),
    out_dir: Path = typer.Option(Path("./fluxtomo_out"), "--out", "-o", help="Output directory"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config profile"),
    mode: str = typer.Option("viral_codon_nt", "--mode", help="viral_codon_nt or protein_aa"),
    em_rounds: int = typer.Option(3, "--em-rounds", help="Coupled Rao-Teh EM rounds"),
    bootstrap_reps: int = typer.Option(40, "--bootstrap", help="Poisson bootstrap reps"),
    baselines: bool = typer.Option(False, "--baselines", help="Run Potts, Undirected MI, HyPhy & IQ-TREE NONREV"),
    openmm: bool = typer.Option(False, "--openmm", help="Run OpenMM-CPU potential energy alongside MJ96 ddG"),
) -> None:
    """Run full FluxTomo evolutionary flux tomography on an alignment and phylogeny."""
    if config_file is not None:
        cfg = PipelineConfig.from_yaml(config_file)
    else:
        cfg = PipelineConfig(
            mode=mode,  # type: ignore[arg-type]
            em_rounds=em_rounds,
            bootstrap_reps=bootstrap_reps,
            run_external_baselines=baselines,
            openmm_relax_structure=openmm,
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    prep_dir = out_dir / "prep"

    with Progress(
        SpinnerColumn(),
        TextColumn("[bold cyan]{task.description}"),
        BarColumn(),
        TextColumn("{task.percentage:>3.0f}%"),
        console=console,
    ) as progress:
        task_id = progress.add_task("Preparing alignment & phylogenetic backbone", total=100)
        parsed = prepare_msa_and_tree(
            fasta_path=fasta,
            newick_path=tree,
            work_dir=prep_dir,
            config=cfg,
            dates_tsv=dates_tsv,
        )
        resolved_tree_path = out_dir / "resolved_tree.nwk"
        resolved_tree_path.write_text(parsed.newick_str + "\n", encoding="utf-8")

        def _cb(stage: str, frac: float, _metrics: dict[str, float] | None) -> None:
            progress.update(task_id, completed=int(frac * 100), description=f"FluxTomo [{stage}]")

        res = run_fluxtomo_pipeline(
            tree=parsed.tree,
            msa_aa20=parsed.msa_aa20,
            config=cfg,
            progress_cb=_cb,
        )
        progress.update(task_id, completed=100, description="Saving HDF5 & TSV outputs")

    h5_path = save_run_hdf5(res, out_dir / "fluxtomo_results.h5")
    pairs_tsv, sites_tsv = export_run_tsv(res, out_dir)

    if baselines:
        comp = run_external_baselines(
            fasta_path=fasta,
            tree_path=resolved_tree_path,
            msa_aa20=parsed.msa_aa20,
            alphabets=res.alphabets,
            pairs=res.pairs,
            work_dir=out_dir / "baselines",
        )
        console.print(
            f"[cyan]Baselines completed:[/cyan] IQ-TREE NONREV LL={comp.iqtree_nonrev_ll} "
            f"| HyPhy FEL={'yes' if comp.hyphy_fel_pvals is not None else 'no'}"
        )

    if pdb is not None and res.pair_records:
        consensus_aa = "".join(
            a.labels[int(np.argmax(a.empirical_freq))] for a in res.alphabets
        )
        top_pairs = [
            (r.site_i, r.site_j, r.hodge.schnakenberg_C4_G)
            for r in res.pair_records[:12]
        ]
        map_profiles_to_structure(
            structure_path=pdb,
            ref_sequence_aa=consensus_aa,
            site_profiles=res.site_profiles,
            top_pairs=top_pairs,
            out_dir=out_dir / "structure_3d",
        )
        stab = evaluate_structure_folding_stability(
            structure_path=pdb,
            alphabets=res.alphabets,
            site_profiles=res.site_profiles,
            run_openmm=openmm,
        )
        console.print(
            f"[cyan]3D MJ96 Folding Stability:[/cyan] mapped={stab.n_mapped_sites} sites, "
            f"Spearman rho(Phi vs ddG)={stab.spearman_phi_vs_ddg:.4f} (p={stab.spearman_pvalue:.3g})"
        )

    table = Table(title="Top Epistatic Red-Queen Flux Pairs")
    table.add_column("Pair", style="cyan")
    table.add_column("Direct?", style="magenta")
    table.add_column("C4 EPR (G)", justify="right", style="green")
    table.add_column("Single EPR", justify="right")
    table.add_column("Valley", justify="right")
    table.add_column("Top Escape", style="yellow")

    for rec in res.pair_records[:12]:
        top_e = (
            f"{rec.escape_edges[0].from_state}->{rec.escape_edges[0].to_state} "
            f"({rec.escape_edges[0].causal_role})"
            if rec.escape_edges
            else "-"
        )
        table.add_row(
            f"({rec.site_i}, {rec.site_j})",
            "YES" if rec.is_direct_coupling else "indirect",
            f"{rec.hodge.schnakenberg_C4_G:.4f}",
            f"{rec.hodge.schnakenberg_single_G:.4f}",
            f"{rec.hodge.valley_bottleneck_score:.2f}",
            top_e,
        )

    console.print(table)
    console.print(f"[green]HDF5 archive:[/green] {h5_path}")
    console.print(f"[green]Pair TSV:[/green]     {pairs_tsv}")
    console.print(f"[green]Site TSV:[/green]     {sites_tsv}")


@app.command("benchmark")
def benchmark_command(
    n_tips: int = typer.Option(160, "--tips", help="Tips per Gillespie benchmark tree"),
    seed: int = typer.Option(42, "--seed", help="Random seed"),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Optional JSON report path"),
) -> None:
    """Run planted-truth Gillespie, chronological escape, DMS, and negative-control benchmarks."""
    console.print("[bold cyan]Running FluxTomo computational benchmark suite...[/bold cyan]")
    rep = evaluate_benchmark_suite(n_tips=n_tips, seed=seed)

    table = Table(title="FluxTomo Validation & Negative Control Report")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="green")
    table.add_row("Red-Queen Planted C4 EPR", f"{rep.red_queen_planted_mean_c4_epr:.5f}")
    table.add_row("Red-Queen Background C4 EPR", f"{rep.red_queen_background_mean_c4_epr:.5f}")
    table.add_row("Red-Queen AUROC", f"{rep.red_queen_auroc:.4f}")
    table.add_row("Equilibrium Potts Blindness AUROC", f"{rep.potts_blindness_auroc:.4f}")
    table.add_row("Transitive Chain Suppression (0,1)/(0,2)", f"{rep.chain_indirect_suppression_ratio:.2f}x")
    table.add_row("APOBEC3 Single-Site EPR (Control)", f"{rep.apobec3_mean_single_epr:.5f}")
    table.add_row("APOBEC3 C4 Leakage EPR (Control)", f"{rep.apobec3_mean_c4_epr:.5f}")
    table.add_row("Equilibrium Potts C4 EPR (Control)", f"{rep.equilibrium_mean_c4_epr:.5f}")
    table.add_row("Folding Potential Spearman rho", f"{rep.folding_potential_spearman:.4f}")
    table.add_row("Shuffled Column Null C4 EPR", f"{rep.shuffled_null_mean_c4_epr:.5f}")
    table.add_row("Chronological Escape AUROC (FluxTomo)", f"{rep.chronological_fluxtomo_auroc:.4f}")
    table.add_row("Chronological Escape AUROC (Potts)", f"{rep.chronological_potts_auroc:.4f}")
    table.add_row("DMS Fitness Spearman rho", f"{rep.dms_phi_spearman:.4f}")
    table.add_row("All Scientific Checks Passed", "PASS" if rep.all_checks_passed else "FAIL")
    console.print(table)

    if json_out is not None:
        json_out.write_text(json.dumps(rep.__dict__, indent=2), encoding="utf-8")


@app.command("benchmark-chrono")
def benchmark_chrono_command(
    fasta: Path = typer.Option(..., "--fasta", "-f", exists=True),
    tree: Path = typer.Option(..., "--tree", "-t", exists=True),
    dates_tsv: Optional[Path] = typer.Option(None, "--dates"),
    early_quantile: float = typer.Option(0.65, "--quantile"),
    mode: str = typer.Option("viral_codon_nt", "--mode"),
) -> None:
    """Evaluate chronological viral escape forecasting (train t <= t0 -> predict t > t0)."""
    cfg = PipelineConfig(mode=mode, bootstrap_reps=0)  # type: ignore[arg-type]
    res = run_chronological_from_files(
        fasta_path=fasta,
        tree_path=tree,
        config=cfg,
        dates_tsv=dates_tsv,
        early_quantile=early_quantile,
    )
    console.print(json.dumps(res.__dict__, indent=2))


@app.command("benchmark-dms")
def benchmark_dms_command(
    fasta: Path = typer.Option(..., "--fasta", "-f", exists=True),
    dms_csv: Path = typer.Option(..., "--dms-csv", "-d", exists=True),
    tree: Optional[Path] = typer.Option(None, "--tree", "-t"),
    mutant_col: str = typer.Option("mutant", "--mutant-col"),
    score_col: str = typer.Option("DMS_score", "--score-col"),
    offset: int = typer.Option(-1, "--offset", help="Index offset from DMS numbering to 0-based MSA"),
) -> None:
    """Calibrate FluxTomo Phi_fitness against a ProteinGym / Bloom Lab DMS CSV."""
    import tempfile

    cfg = PipelineConfig(mode="protein_aa", max_active_states=20, bootstrap_reps=0)
    with tempfile.TemporaryDirectory() as tmp_d:
        parsed = prepare_msa_and_tree(fasta, tree, Path(tmp_d), cfg)
    run_res = run_fluxtomo_pipeline(parsed.tree, parsed.msa_aa20, cfg)
    cal = evaluate_proteingym_csv(
        run_res,
        dms_csv,
        mutant_col=mutant_col,
        score_col=score_col,
        site_index_offset=offset,
    )
    console.print(json.dumps(cal.__dict__, indent=2))


@app.command("preset")
def preset_command(
    preset_id: str = typer.Argument(..., help=f"One of: {', '.join(CURATED_PRESETS.keys())}"),
    out_dir: Path = typer.Option(Path("./preset_data"), "--out", "-o"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    fasta_p, tree_p, pdb_p, info = generate_curated_dataset(preset_id, out_dir, seed=seed)
    console.print(f"[green]Generated preset '{info.title}':[/green]")
    console.print(f"  FASTA:  {fasta_p}")
    console.print(f"  Newick: {tree_p}")
    console.print(f"  PDB:    {pdb_p}")


@app.command("serve")
def serve_command(
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    import uvicorn

    uvicorn.run("fluxtomo.server.app:app", host=host, port=port, reload=False)

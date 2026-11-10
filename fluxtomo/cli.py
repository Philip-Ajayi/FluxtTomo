from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from typing import Optional

from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.table import Table
import typer

from fluxtomo.benchmarks.synthetic_datasets import CURATED_PRESETS, generate_curated_dataset
from fluxtomo.benchmarks.validation_suite import evaluate_benchmark_suite
from fluxtomo.bio.external_tools import prepare_msa_and_tree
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
    out_dir: Path = typer.Option(Path("./fluxtomo_out"), "--out", "-o", help="Output directory"),
    config_file: Optional[Path] = typer.Option(None, "--config", "-c", help="YAML config profile"),
    mode: str = typer.Option("viral_codon_nt", "--mode", help="viral_codon_nt or protein_aa"),
    em_rounds: int = typer.Option(3, "--em-rounds", help="Coupled Rao-Teh EM rounds"),
    bootstrap_reps: int = typer.Option(40, "--bootstrap", help="Poisson bootstrap reps"),
) -> None:
    """Run full FluxTomo evolutionary flux tomography on an alignment and phylogeny."""
    if config_file is not None:
        cfg = PipelineConfig.from_yaml(config_file)
    else:
        cfg = PipelineConfig(
            mode=mode,  # type: ignore[arg-type]
            em_rounds=em_rounds,
            bootstrap_reps=bootstrap_reps,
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
        )
        (out_dir / "resolved_tree.nwk").write_text(parsed.newick_str + "\n", encoding="utf-8")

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
    """Run planted-truth Gillespie benchmarks and negative controls."""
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
    table.add_row("All Scientific Checks Passed", "PASS" if rep.all_checks_passed else "FAIL")
    console.print(table)

    if json_out is not None:
        json_out.write_text(json.dumps(rep.__dict__, indent=2), encoding="utf-8")


@app.command("preset")
def preset_command(
    preset_id: str = typer.Argument(..., help=f"One of: {', '.join(CURATED_PRESETS.keys())}"),
    out_dir: Path = typer.Option(Path("./preset_data"), "--out", "-o"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Materialize a curated Gillespie viral/protein test dataset (FASTA + Newick + PDB)."""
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
    """Launch the FluxTomo FastAPI REST/WebSocket server and UI."""
    import uvicorn

    uvicorn.run("fluxtomo.server.app:app", host=host, port=port, reload=False)

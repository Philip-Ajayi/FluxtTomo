from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from fluxtomo.benchmarks.gillespie_sim import (
    GillespieLandscape,
    make_apobec3_control_landscape,
    make_red_queen_chain_landscape,
    simulate_tree_gillespie,
)
from fluxtomo.core.alphabet import AA_ALPHABET


@dataclass(frozen=True)
class CuratedPresetInfo:
    preset_id: str
    title: str
    mode: str
    n_tips: int
    n_sites: int
    description: str


CURATED_PRESETS: dict[str, CuratedPresetInfo] = {
    "spike_rbd_arms_race": CuratedPresetInfo(
        preset_id="spike_rbd_arms_race",
        title="SARS-CoV-2 Spike RBD Escape & Compensatory Cycles (Gillespie Planted)",
        mode="viral_codon_nt",
        n_tips=140,
        n_sites=16,
        description="Simulates active permissive-to-compensatory C4 epistatic arms races alongside "
        "a transitive 3-site equilibrium chain and APOBEC3-like C->T decoy cycling.",
    ),
    "apobec3_hypermutation_control": CuratedPresetInfo(
        preset_id="apobec3_hypermutation_control",
        title="APOBEC3 Single-Site Hypermutation Negative Control",
        mode="viral_codon_nt",
        n_tips=140,
        n_sites=12,
        description="Extreme single-site rotational asymmetry with equilibrium Potts couplings and "
        "strictly zero epistatic C4 curl, demonstrating isolation of single-site drives.",
    ),
    "protein_stability_fold": CuratedPresetInfo(
        preset_id="protein_stability_fold",
        title="Global Protein Epistasis & Fitness Valley Complex",
        mode="protein_aa",
        n_tips=140,
        n_sites=14,
        description="Multi-state protein evolution with conservative folding energy gradients, "
        "active C4 catalytic loops, and an intermediate fitness-valley bottleneck.",
    ),
}


def _generate_synthetic_pdb(consensus_aa: str, out_path: Path) -> Path:
    """
    Generate backbone PDB coordinates whose residue identities match consensus_aa
    1-to-1 so structural alignment maps 100% of MSA positions identically.
    """
    lines: list[str] = ["HEADER    FLUXTOMO CURATED TEST STRUCTURE"]
    atom_serial = 1
    aa3_map = {
        "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
        "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
        "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
        "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
    }
    for res_idx, aa_ch in enumerate(consensus_aa):
        rnum = res_idx + 1
        angle = res_idx * 0.65
        radius = 8.5 + 3.0 * np.sin(res_idx * 0.4)
        x = radius * np.cos(angle)
        y = radius * np.sin(angle)
        z = res_idx * 2.4
        res3 = aa3_map.get(aa_ch, "ALA")
        for aname, dx, dy, dz in [
            ("N", -0.8, -0.5, -0.6),
            ("CA", 0.0, 0.0, 0.0),
            ("C", 0.8, 0.4, 0.6),
            ("O", 1.2, 1.3, 0.7),
        ]:
            elem = aname[0]
            lines.append(
                f"ATOM  {atom_serial:5d}  {aname:<3s} {res3} A{rnum:4d}    "
                f"{x+dx:8.3f}{y+dy:8.3f}{z+dz:8.3f}  1.00 20.00           {elem:>2s}"
            )
            atom_serial += 1
    lines.append("END")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def generate_curated_dataset(
    preset_id: str, out_dir: Path, seed: int = 42
) -> tuple[Path, Path, Path, CuratedPresetInfo]:
    """Materialize FASTA, rooted Newick tree, and 3D PDB structure for a curated preset."""
    if preset_id not in CURATED_PRESETS:
        raise KeyError(f"Unknown curated preset '{preset_id}'. Valid: {list(CURATED_PRESETS)}")

    info = CURATED_PRESETS[preset_id]
    out_dir.mkdir(parents=True, exist_ok=True)

    if preset_id == "apobec3_hypermutation_control":
        land = make_apobec3_control_landscape(L=info.n_sites, q=4, seed=seed)
    elif preset_id == "protein_stability_fold":
        land = make_red_queen_chain_landscape(L=info.n_sites, q=5, seed=seed + 7)
        # Add deep fitness valley energy barrier at site (7, 8)
        if info.n_sites > 8:
            land.h[7, 1] = 2.8
            land.h[8, 1] = 2.8
            land.J[7, 8, 1, 1] = -5.5
            land.J[8, 7, 1, 1] = -5.5
            land.true_equilibrium_pairs.add((7, 8))
    else:
        land = make_red_queen_chain_landscape(L=info.n_sites, q=4, seed=seed)

    sim = simulate_tree_gillespie(land, n_tips=info.n_tips, mean_height=2.2, seed=seed)
    fasta_path = out_dir / f"{preset_id}.fasta"
    tree_path = out_dir / f"{preset_id}.nwk"
    pdb_path = out_dir / f"{preset_id}.pdb"

    # Compute exact column-wise consensus residue string for PDB synthesis
    cons_chars: list[str] = []
    for col_idx in range(sim.msa_aa20.shape[1]):
        col = sim.msa_aa20[:, col_idx]
        valid = col[col >= 0]
        aa_mode = int(np.argmax(np.bincount(valid, minlength=20))) if valid.size else 0
        cons_chars.append(AA_ALPHABET[aa_mode])

    fasta_path.write_text(sim.fasta_text, encoding="utf-8")
    tree_path.write_text(sim.newick_str + "\n", encoding="utf-8")
    _generate_synthetic_pdb("".join(cons_chars), pdb_path)
    return fasta_path, tree_path, pdb_path, info

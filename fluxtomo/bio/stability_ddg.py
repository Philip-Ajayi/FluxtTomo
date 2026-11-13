from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from Bio.Data import PDBData
from Bio.PDB import MMCIFParser, PDBParser
import numpy as np
from scipy.stats import spearmanr

from fluxtomo.bio.structure_3d import _align_msa_ref_to_pdb, _extract_chain_sequence
from fluxtomo.core.alphabet import AA_INDEX, SiteAlphabet


_MJ_ORDER = "CMFILVWYAGTSNQDEHRKP"
_MJ_UPPER_ROWS = (
    (-5.44,-4.99,-5.80,-5.50,-5.83,-4.96,-4.95,-4.16,-3.57,-3.16,-3.11,-2.86,-2.59,-2.85,-2.41,-2.27,-3.60,-2.57,-1.95,-3.07),
    (-5.46,-6.56,-6.02,-6.41,-5.32,-5.55,-4.91,-3.94,-3.39,-3.51,-3.03,-2.95,-3.30,-2.57,-2.89,-3.98,-3.12,-2.48,-3.45),
    (-7.26,-6.84,-7.28,-6.29,-6.16,-5.66,-4.81,-4.13,-4.28,-4.02,-3.75,-4.10,-3.48,-3.56,-4.77,-3.98,-3.36,-4.25),
    (-6.54,-7.04,-6.05,-5.78,-5.25,-4.58,-3.78,-4.03,-3.52,-3.24,-3.67,-3.17,-3.27,-4.14,-3.63,-3.01,-3.76),
    (-7.37,-6.48,-6.14,-5.67,-4.91,-4.16,-4.34,-3.92,-3.74,-4.04,-3.40,-3.59,-4.54,-4.03,-3.37,-4.20),
    (-5.52,-5.18,-4.62,-4.04,-3.38,-3.46,-3.05,-2.83,-3.07,-2.48,-2.67,-3.58,-3.07,-2.49,-3.32),
    (-5.06,-4.66,-3.82,-3.42,-3.22,-2.99,-3.07,-3.11,-2.84,-2.99,-3.98,-3.41,-2.69,-3.73),
    (-4.17,-3.36,-3.01,-3.01,-2.78,-2.76,-2.97,-2.76,-2.79,-3.52,-3.16,-2.60,-3.19),
    (-2.72,-2.31,-2.32,-2.01,-1.84,-1.89,-1.70,-1.51,-2.41,-1.83,-1.31,-2.03),
    (-2.24,-2.08,-1.82,-1.74,-1.66,-1.59,-1.22,-2.15,-1.72,-1.15,-1.87),
    (-2.12,-1.96,-1.88,-1.90,-1.80,-1.74,-2.42,-1.90,-1.31,-1.90),
    (-1.67,-1.58,-1.49,-1.63,-1.48,-2.11,-1.62,-1.05,-1.57),
    (-1.68,-1.71,-1.68,-1.51,-2.08,-1.64,-1.21,-1.53),
    (-1.54,-1.46,-1.42,-1.98,-1.80,-1.29,-1.73),
    (-1.21,-1.02,-2.32,-2.29,-1.68,-1.33),
    (-0.91,-2.15,-2.27,-1.80,-1.26),
    (-3.05,-2.16,-1.35,-2.25),
    (-1.55,-0.59,-1.70),
    (-0.12,-0.97),
    (-1.75,),
)


def _build_mj96_aa20() -> np.ndarray:
    matrix = np.zeros((20, 20), dtype=np.float64)
    for row, values in enumerate(_MJ_UPPER_ROWS):
        for offset, value in enumerate(values):
            col = row + offset
            matrix[row, col] = matrix[col, row] = value
    result = np.zeros_like(matrix)
    for i, aa_i in enumerate(_MJ_ORDER):
        for j, aa_j in enumerate(_MJ_ORDER):
            result[AA_INDEX[aa_i], AA_INDEX[aa_j]] = matrix[i, j]
    return result


MJ96_ENERGY_AA20 = _build_mj96_aa20()
KYTE_DOOLITTLE_AA20 = np.asarray(
    [1.8,-4.5,-3.5,-3.5,2.5,-3.5,-3.5,-0.4,-3.2,4.5,3.8,-3.9,1.9,2.8,-1.6,-0.8,-0.7,-0.9,-1.3,4.2],
    dtype=np.float64,
)
RESIDUE_VOLUME_AA20 = np.asarray(
    [88.6,173.4,114.1,111.1,108.5,143.8,138.4,60.1,153.2,166.7,166.7,168.6,162.9,189.9,112.7,89.0,116.1,227.8,193.6,140.0],
    dtype=np.float64,
)


@dataclass
class StructureStabilityReport:
    chain_id: str
    n_mapped_sites: int
    site_mean_ddg: np.ndarray
    site_burial_contacts: np.ndarray
    spearman_phi_vs_ddg: float
    spearman_pvalue: float
    openmm_native_energy_kj: float | None


def _residue_interaction_point(residue) -> np.ndarray | None:
    atom = residue["CB"] if "CB" in residue else residue["CA"] if "CA" in residue else None
    return None if atom is None else np.asarray(atom.get_coord(), dtype=np.float64)


def compute_openmm_potential_energy(structure_path: Path) -> float:
    """Minimize and evaluate an AMBER14/OBC2 potential using OpenMM's CPU platform."""
    try:
        from openmm import Platform, VerletIntegrator, unit
        from openmm.app import ForceField, Modeller, PDBFile, PDBxFile, Simulation
    except ImportError as exc:
        raise ImportError("OpenMM is required; install fluxtomo[biophysics].") from exc
    loaded = PDBxFile(str(structure_path)) if structure_path.suffix.lower() in (".cif", ".mmcif") else PDBFile(str(structure_path))
    forcefield = ForceField("amber14-all.xml", "implicit/obc2.xml")
    modeller = Modeller(loaded.topology, loaded.positions)
    modeller.addHydrogens(forcefield)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=None)
    integrator = VerletIntegrator(0.002 * unit.picoseconds)
    simulation = Simulation(modeller.topology, system, integrator, Platform.getPlatformByName("CPU"))
    simulation.context.setPositions(modeller.positions)
    simulation.minimizeEnergy(maxIterations=100)
    state = simulation.context.getState(getEnergy=True)
    return float(state.getPotentialEnergy().value_in_unit(unit.kilojoules_per_mole))


def evaluate_structure_folding_stability(
    structure_path: Path,
    alphabets: list[SiteAlphabet],
    site_profiles: dict[str, np.ndarray],
    chain_id: str | None = None,
    contact_cutoff_angstrom: float = 7.0,
    run_openmm: bool = False,
) -> StructureStabilityReport:
    """Estimate mutational folding ddG from MJ96 contacts, desolvation and steric packing."""
    consensus = "".join(a.labels[int(np.argmax(a.empirical_freq))] for a in alphabets)
    parser = MMCIFParser(QUIET=True) if structure_path.suffix.lower() in (".cif", ".mmcif") else PDBParser(QUIET=True)
    structure = parser.get_structure("target", str(structure_path))
    resolved, residue_numbers, pdb_sequence, _ = _extract_chain_sequence(structure, chain_id)
    msa_to_residue = _align_msa_ref_to_pdb(consensus, pdb_sequence, residue_numbers)
    model = next(structure.get_models())
    chain = next(c for c in model.get_chains() if c.id == resolved)

    aa_by_number, point_by_number = {}, {}
    for residue in chain.get_residues():
        if residue.id[0] != " " or residue.id[2] != " ":
            continue
        number = int(residue.id[1])
        aa = PDBData.protein_letters_3to1_extended.get(residue.get_resname().strip(), "X")
        point = _residue_interaction_point(residue)
        if aa in AA_INDEX and point is not None:
            aa_by_number[number] = AA_INDEX[aa]
            point_by_number[number] = point

    numbers = sorted(point_by_number)
    points = np.vstack([point_by_number[n] for n in numbers]) if numbers else np.zeros((0, 3))
    distances = np.sqrt(np.sum((points[:, None, :] - points[None, :, :]) ** 2, axis=2)) if numbers else np.zeros((0, 0))
    index = {number: i for i, number in enumerate(numbers)}
    site_ddg = np.zeros(len(alphabets), dtype=np.float64)
    site_contacts = np.zeros(len(alphabets), dtype=np.float64)
    mapped = []

    for site, number in msa_to_residue.items():
        if site >= len(alphabets) or number not in index:
            continue
        wt = aa_by_number[number]
        neighbors = [j for j, other in enumerate(numbers)
                     if abs(other - number) >= 2 and distances[index[number], j] <= contact_cutoff_angstrom]
        burial = min(1.0, len(neighbors) / 10.0)
        site_contacts[site] = float(len(neighbors))
        mapped.append(site)
        mutation_sum = 0.0
        for mutant in range(20):
            if mutant == wt:
                continue
            contact_delta = sum(
                MJ96_ENERGY_AA20[mutant, aa_by_number[numbers[j]]] -
                MJ96_ENERGY_AA20[wt, aa_by_number[numbers[j]]] for j in neighbors
            )
            desolvation = -0.35 * burial * (KYTE_DOOLITTLE_AA20[mutant] - KYTE_DOOLITTLE_AA20[wt])
            overpacking = max(0.0, (RESIDUE_VOLUME_AA20[mutant] - RESIDUE_VOLUME_AA20[wt]) / 50.0) * burial * 0.65
            mutation_sum += 0.59 * contact_delta + desolvation + overpacking
        site_ddg[site] = mutation_sum / 19.0

    rho, pvalue = 0.0, 1.0
    if len(mapped) >= 6:
        phi = np.asarray(site_profiles["site_fitness_potential"])[mapped]
        ddg = site_ddg[mapped]
        if np.std(phi) > 1e-9 and np.std(ddg) > 1e-9:
            correlation, p = spearmanr(ddg, phi)
            if np.isfinite(correlation):
                rho, pvalue = float(correlation), float(p)
    openmm_energy = compute_openmm_potential_energy(structure_path) if run_openmm else None
    return StructureStabilityReport(resolved, len(mapped), site_ddg, site_contacts, rho, pvalue, openmm_energy)

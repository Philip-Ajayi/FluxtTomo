from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from Bio import Align
from Bio.Data import PDBData
from Bio.PDB import MMCIFParser, PDBIO, PDBParser
import numpy as np

from fluxtomo.core.alphabet import AA_ALPHABET


@dataclass
class StructureMappingResult:
    chain_id: str
    residue_numbers: list[int]
    msa_to_resnum: dict[int, int]
    res_coords_ca: dict[int, tuple[float, float, float]]
    annotated_pdb_path: Path
    pymol_script_path: Path
    chimerax_script_path: Path


def _extract_chain_sequence(
    structure, chain_id: str | None = None
) -> tuple[str, list[int], str, dict[int, tuple[float, float, float]]]:
    model = next(structure.get_models())
    chosen_chain = None
    if chain_id:
        for ch in model.get_chains():
            if ch.id == chain_id:
                chosen_chain = ch
                break
    if chosen_chain is None:
        best_len = -1
        for ch in model.get_chains():
            res_cnt = sum(1 for r in ch.get_residues() if r.id[0] == " " and r.id[2] == " ")
            if res_cnt > best_len:
                best_len = res_cnt
                chosen_chain = ch
    if chosen_chain is None:
        raise ValueError("No valid polypeptide chain found in structure file.")

    aa1_list: list[str] = []
    resnums: list[int] = []
    coords: dict[int, tuple[float, float, float]] = {}

    for res in chosen_chain.get_residues():
        if res.id[0] != " " or res.id[2] != " ":
            continue
        resname = res.get_resname().strip()
        aa1 = PDBData.protein_letters_3to1_extended.get(resname, "X")
        if aa1 not in AA_ALPHABET:
            aa1 = "X"
        rnum = int(res.id[1])
        aa1_list.append(aa1)
        resnums.append(rnum)
        if "CA" in res:
            ca = res["CA"].get_coord()
            coords[rnum] = (float(ca[0]), float(ca[1]), float(ca[2]))

    return chosen_chain.id, resnums, "".join(aa1_list), coords


def _align_msa_ref_to_pdb(ref_aa: str, pdb_aa: str, pdb_resnums: list[int]) -> dict[int, int]:
    """Needleman-Wunsch global alignment aligning MSA sites (0-based) to PDB residue numbers."""
    clean_ref = "".join(ch if ch in AA_ALPHABET else "X" for ch in ref_aa)
    aligner = Align.PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -4.0
    aligner.extend_gap_score = -0.5

    aln = next(iter(aligner.align(clean_ref, pdb_aa)))
    msa_to_res: dict[int, int] = {}
    for (r_start, r_end), (p_start, p_end) in zip(*aln.aligned):
        for off in range(min(r_end - r_start, p_end - p_start)):
            msa_idx = int(r_start + off)
            pdb_idx = int(p_start + off)
            if 0 <= pdb_idx < len(pdb_resnums):
                msa_to_res[msa_idx] = pdb_resnums[pdb_idx]
    return msa_to_res


def map_profiles_to_structure(
    structure_path: Path,
    ref_sequence_aa: str,
    site_profiles: dict[str, np.ndarray],
    top_pairs: list[tuple[int, int, float]],
    out_dir: Path,
    chain_id: str | None = None,
) -> StructureMappingResult:
    """
    Map FluxTomo site profiles (C4 entropy production, folding energy E_folding) onto
    PDB/mmCIF B-factors and generate ready-to-open PyMOL (.pml) and ChimeraX (.cxc) scripts.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = structure_path.suffix.lower()
    parser = MMCIFParser(QUIET=True) if suffix in (".cif", ".mmcif") else PDBParser(QUIET=True)
    structure = parser.get_structure("target", str(structure_path))

    resolved_chain, resnums, pdb_seq, ca_coords = _extract_chain_sequence(structure, chain_id)
    msa_to_res = _align_msa_ref_to_pdb(ref_sequence_aa, pdb_seq, resnums)

    c4_prof = site_profiles["site_c4_epr"]
    fold_prof = site_profiles["site_folding_energy"]

    res_c4: dict[int, float] = {}
    res_fold: dict[int, float] = {}
    for msa_i, rnum in msa_to_res.items():
        if msa_i < c4_prof.size:
            res_c4[rnum] = float(c4_prof[msa_i])
            res_fold[rnum] = float(fold_prof[msa_i])

    c4_vals = np.array(list(res_c4.values()), dtype=np.float64)
    c4_max = float(np.max(c4_vals)) if c4_vals.size > 0 else 1.0
    scale = 99.0 / max(c4_max, 1e-9)

    model = next(structure.get_models())
    # PDBIO supports only single-character chain IDs.
    pdb_chain_id = resolved_chain[0] if len(resolved_chain) > 1 else resolved_chain
    for ch in list(model.get_chains()):
        is_target = ch.id == resolved_chain
        if len(ch.id) > 1:
            ch.id = pdb_chain_id if is_target else ch.id[0]
        for res in ch.get_residues():
            if res.id[0] != " " or res.id[2] != " ":
                for atom in res.get_atoms():
                    atom.set_bfactor(0.0)
                continue
            rnum = int(res.id[1])
            bfac = float(res_c4.get(rnum, 0.0) * scale) if is_target else 0.0
            for atom in res.get_atoms():
                atom.set_bfactor(min(99.99, max(0.0, bfac)))

    annotated_pdb = out_dir / "fluxtomo_annotated.pdb"
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(annotated_pdb))

    pml_lines = [
        f"load {annotated_pdb.name}, flux_target",
        "hide everything",
        "show cartoon, flux_target",
        "color gray80, flux_target",
        f"spectrum b, blue_white_red, flux_target and chain {pdb_chain_id}, minimum=0, maximum=99",
    ]
    for idx, (si, sj, score) in enumerate(top_pairs[:12]):
        ri = msa_to_res.get(si)
        rj = msa_to_res.get(sj)
        if ri is not None and rj is not None:
            pml_lines.append(
                f"distance rq_pair_{idx}, chain {pdb_chain_id} and resi {ri} and name CA, "
                f"chain {pdb_chain_id} and resi {rj} and name CA"
            )
            pml_lines.append(f"color orange, rq_pair_{idx}")
            pml_lines.append(
                f"show sticks, chain {pdb_chain_id} and resi {ri}+{rj}"
            )
    pml_lines.append("set dash_width, 3.0")
    pml_lines.append("bg_color white")
    pymol_path = out_dir / "visualize_fluxtomo.pml"
    pymol_path.write_text("\n".join(pml_lines) + "\n", encoding="utf-8")

    cxc_lines = [
        f"open {annotated_pdb.name}",
        "hide atoms",
        "show cartoons",
        f"color byattribute bfactor /:{pdb_chain_id} palette #1d4ed8:#f8fafc:#dc2626 range 0,99",
    ]
    for si, sj, _ in top_pairs[:12]:
        ri = msa_to_res.get(si)
        rj = msa_to_res.get(sj)
        if ri is not None and rj is not None:
            cxc_lines.append(f"distance /{pdb_chain_id}:{ri}@CA /{pdb_chain_id}:{rj}@CA")
            cxc_lines.append(f"show /{pdb_chain_id}:{ri},{rj} atoms")
    cxc_lines.append("set bgColor white")
    chimerax_path = out_dir / "visualize_fluxtomo.cxc"
    chimerax_path.write_text("\n".join(cxc_lines) + "\n", encoding="utf-8")

    return StructureMappingResult(
        chain_id=pdb_chain_id,
        residue_numbers=resnums,
        msa_to_resnum=msa_to_res,
        res_coords_ca=ca_coords,
        annotated_pdb_path=annotated_pdb,
        pymol_script_path=pymol_path,
        chimerax_script_path=chimerax_path,
    )

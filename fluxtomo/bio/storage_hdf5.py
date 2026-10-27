from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from fluxtomo.core.pipeline import FluxTomoRunResult


def save_run_hdf5(result: FluxTomoRunResult, out_path: Path) -> Path:
    """Persist complete FluxTomo tomography result into chunked HDF5 archive."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_path, "w") as hf:
        hf.attrs["n_tips"] = result.n_tips
        hf.attrs["n_sites"] = result.n_sites
        hf.attrs["config_json"] = result.config.model_dump_json()
        hf.attrs["em_history_json"] = json.dumps(result.em_history)

        alph_meta = [
            {
                "site_idx": a.site_idx,
                "labels": a.labels,
                "active_aa20": a.active_aa20.tolist(),
                "empirical_freq": a.empirical_freq.tolist(),
            }
            for a in result.alphabets
        ]
        hf.attrs["alphabets_json"] = json.dumps(alph_meta)

        prof_grp = hf.create_group("site_profiles")
        for key, arr in result.site_profiles.items():
            prof_grp.create_dataset(key, data=arr, compression="gzip")

        if result.plm_result is not None:
            hf.create_dataset(
                "direct_score_matrix",
                data=result.plm_result.direct_score_matrix,
                compression="gzip",
            )

        n_pairs = len(result.pair_records)
        hf.create_dataset("pairs", data=result.pairs)

        summary_dtype = np.dtype(
            [
                ("site_i", "i4"),
                ("site_j", "i4"),
                ("screen_score", "f8"),
                ("direct_plm_score", "f8"),
                ("is_direct", "bool"),
                ("schnakenberg_total", "f8"),
                ("schnakenberg_C4_G", "f8"),
                ("schnakenberg_single_G", "f8"),
                ("c4_epr_ci_low", "f8"),
                ("c4_epr_ci_high", "f8"),
                ("epistatic_curl_L2", "f8"),
                ("single_site_curl_L2", "f8"),
                ("valley_bottleneck_score", "f8"),
                ("viable_betti_1", "i4"),
                ("flux_directionality", "f8"),
            ]
        )
        summary = np.zeros(n_pairs, dtype=summary_dtype)
        pairs_grp = hf.create_group("pair_details")

        for idx, rec in enumerate(result.pair_records):
            summary[idx] = (
                rec.site_i,
                rec.site_j,
                rec.screen_score,
                rec.direct_plm_score,
                rec.is_direct_coupling,
                rec.hodge.schnakenberg_total,
                rec.hodge.schnakenberg_C4_G,
                rec.hodge.schnakenberg_single_G,
                rec.c4_epr_ci_low,
                rec.c4_epr_ci_high,
                rec.hodge.epistatic_curl_L2,
                rec.hodge.single_site_curl_L2,
                rec.hodge.valley_bottleneck_score,
                rec.hodge.viable_betti_1,
                rec.hodge.flux_directionality,
            )
            pg = pairs_grp.create_group(f"{rec.site_i}_{rec.site_j}")
            pg.create_dataset("tau", data=rec.tau)
            pg.create_dataset("N_fwd", data=rec.N_fwd)
            pg.create_dataset("N_rev", data=rec.N_rev)
            pg.create_dataset("Phi_fitness", data=rec.hodge.Phi_fitness)
            pg.create_dataset("E_folding", data=rec.hodge.E_folding)
            pg.create_dataset("omega", data=rec.fit.omega)
            pg.create_dataset("omega_grad", data=rec.hodge.omega_grad)
            pg.create_dataset("omega_H1_single", data=rec.hodge.omega_H1_single)
            pg.create_dataset("omega_C4", data=rec.hodge.omega_C4)
            pg.create_dataset("c4_circulations", data=rec.hodge.c4_circulations)
            pg.create_dataset("J_ness", data=rec.hodge.J_ness)
            pg.create_dataset("W_fwd", data=rec.fit.W_fwd)
            pg.create_dataset("W_rev", data=rec.fit.W_rev)
            pg.create_dataset("stationary_pi", data=rec.fit.stationary_pi)
            pg.attrs["escape_edges_json"] = json.dumps(
                [
                    {
                        "from_state": e.from_state,
                        "to_state": e.to_state,
                        "mutating_site": e.mutating_site,
                        "outgoing_hazard": e.outgoing_hazard,
                        "net_flux_ness": e.net_flux_ness,
                        "log_force": e.log_force,
                        "epistatic_curl_share": e.epistatic_curl_share,
                        "causal_role": e.causal_role,
                    }
                    for e in rec.escape_edges
                ]
            )

        hf.create_dataset("pair_summary", data=summary, compression="gzip")
    return out_path


def load_run_hdf5(h5_path: Path) -> dict[str, Any]:
    """Read summary metadata, site profiles, and pair table from an HDF5 archive."""
    with h5py.File(h5_path, "r") as hf:
        summary_arr = hf["pair_summary"][:]
        pair_rows = []
        for row in summary_arr:
            pair_rows.append(
                {
                    "site_i": int(row["site_i"]),
                    "site_j": int(row["site_j"]),
                    "screen_score": float(row["screen_score"]),
                    "direct_plm_score": float(row["direct_plm_score"]),
                    "is_direct": bool(row["is_direct"]),
                    "schnakenberg_total": float(row["schnakenberg_total"]),
                    "schnakenberg_C4_G": float(row["schnakenberg_C4_G"]),
                    "schnakenberg_single_G": float(row["schnakenberg_single_G"]),
                    "c4_epr_ci_low": float(row["c4_epr_ci_low"]),
                    "c4_epr_ci_high": float(row["c4_epr_ci_high"]),
                    "epistatic_curl_L2": float(row["epistatic_curl_L2"]),
                    "single_site_curl_L2": float(row["single_site_curl_L2"]),
                    "valley_bottleneck_score": float(row["valley_bottleneck_score"]),
                    "viable_betti_1": int(row["viable_betti_1"]),
                    "flux_directionality": float(row["flux_directionality"]),
                }
            )
        profiles = {k: hf["site_profiles"][k][:].tolist() for k in hf["site_profiles"].keys()}
        direct_mat = (
            hf["direct_score_matrix"][:].tolist() if "direct_score_matrix" in hf else None
        )
        return {
            "n_tips": int(hf.attrs["n_tips"]),
            "n_sites": int(hf.attrs["n_sites"]),
            "config": json.loads(str(hf.attrs["config_json"])),
            "em_history": json.loads(str(hf.attrs["em_history_json"])),
            "alphabets": json.loads(str(hf.attrs["alphabets_json"])),
            "site_profiles": profiles,
            "direct_score_matrix": direct_mat,
            "pair_summary": pair_rows,
        }


def load_pair_detail_hdf5(h5_path: Path, site_i: int, site_j: int) -> dict[str, Any]:
    """Load exact state-complex fluxes, potentials, and C4 circulations for one pair."""
    i, j = (site_i, site_j) if site_i < site_j else (site_j, site_i)
    key = f"{i}_{j}"
    with h5py.File(h5_path, "r") as hf:
        alphabets = json.loads(str(hf.attrs["alphabets_json"]))
        if key not in hf["pair_details"]:
            raise KeyError(f"Pair ({i}, {j}) not found in {h5_path}")
        pg = hf["pair_details"][key]
        return {
            "site_i": i,
            "site_j": j,
            "labels_i": alphabets[i]["labels"],
            "labels_j": alphabets[j]["labels"],
            "tau": pg["tau"][:].tolist(),
            "N_fwd": pg["N_fwd"][:].tolist(),
            "N_rev": pg["N_rev"][:].tolist(),
            "Phi_fitness": pg["Phi_fitness"][:].tolist(),
            "E_folding": pg["E_folding"][:].tolist(),
            "omega": pg["omega"][:].tolist(),
            "omega_grad": pg["omega_grad"][:].tolist(),
            "omega_H1_single": pg["omega_H1_single"][:].tolist(),
            "omega_C4": pg["omega_C4"][:].tolist(),
            "c4_circulations": pg["c4_circulations"][:].tolist(),
            "J_ness": pg["J_ness"][:].tolist(),
            "W_fwd": pg["W_fwd"][:].tolist(),
            "W_rev": pg["W_rev"][:].tolist(),
            "stationary_pi": pg["stationary_pi"][:].tolist(),
            "escape_edges": json.loads(str(pg.attrs["escape_edges_json"])),
        }


def export_run_tsv(result: FluxTomoRunResult, out_dir: Path) -> tuple[Path, Path]:
    """Export pair-level tomography table and site-level profiles as clean TSV files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs_tsv = out_dir / "fluxtomo_pairs.tsv"
    sites_tsv = out_dir / "fluxtomo_sites.tsv"

    header_p = [
        "site_i", "site_j", "screen_score", "direct_plm_score", "is_direct",
        "schnakenberg_total", "schnakenberg_C4_G", "schnakenberg_single_G",
        "c4_epr_ci_low", "c4_epr_ci_high", "epistatic_curl_L2",
        "single_site_curl_L2", "valley_bottleneck_score", "viable_betti_1",
        "flux_directionality", "top_escape_transition", "top_escape_hazard",
    ]
    lines_p = ["\t".join(header_p)]
    for rec in result.pair_records:
        top_tr = f"{rec.escape_edges[0].from_state}->{rec.escape_edges[0].to_state}" if rec.escape_edges else "-"
        top_hz = f"{rec.escape_edges[0].outgoing_hazard:.6g}" if rec.escape_edges else "0"
        lines_p.append(
            "\t".join(
                [
                    str(rec.site_i),
                    str(rec.site_j),
                    f"{rec.screen_score:.6f}",
                    f"{rec.direct_plm_score:.6f}",
                    "1" if rec.is_direct_coupling else "0",
                    f"{rec.hodge.schnakenberg_total:.6f}",
                    f"{rec.hodge.schnakenberg_C4_G:.6f}",
                    f"{rec.hodge.schnakenberg_single_G:.6f}",
                    f"{rec.c4_epr_ci_low:.6f}",
                    f"{rec.c4_epr_ci_high:.6f}",
                    f"{rec.hodge.epistatic_curl_L2:.6f}",
                    f"{rec.hodge.single_site_curl_L2:.6f}",
                    f"{rec.hodge.valley_bottleneck_score:.6f}",
                    str(rec.hodge.viable_betti_1),
                    f"{rec.hodge.flux_directionality:.6f}",
                    top_tr,
                    top_hz,
                ]
            )
        )
    pairs_tsv.write_text("\n".join(lines_p) + "\n", encoding="utf-8")

    header_s = [
        "site", "active_states", "site_c4_epr", "site_single_curl",
        "site_direct_epistasis", "site_valley_max", "site_folding_energy",
        "site_fitness_potential",
    ]
    lines_s = ["\t".join(header_s)]
    for idx, alph in enumerate(result.alphabets):
        lines_s.append(
            "\t".join(
                [
                    str(idx),
                    ",".join(alph.labels),
                    f"{result.site_profiles['site_c4_epr'][idx]:.6f}",
                    f"{result.site_profiles['site_single_curl'][idx]:.6f}",
                    f"{result.site_profiles['site_direct_epistasis'][idx]:.6f}",
                    f"{result.site_profiles['site_valley_max'][idx]:.6f}",
                    f"{result.site_profiles['site_folding_energy'][idx]:.6f}",
                    f"{result.site_profiles['site_fitness_potential'][idx]:.6f}",
                ]
            )
        )
    sites_tsv.write_text("\n".join(lines_s) + "\n", encoding="utf-8")
    return pairs_tsv, sites_tsv

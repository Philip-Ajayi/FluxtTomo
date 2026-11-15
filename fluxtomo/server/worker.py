from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from typing import Any

from fastapi import WebSocket
import numpy as np

from fluxtomo.bio.baselines import run_equilibrium_potts_baseline, run_external_baselines
from fluxtomo.bio.external_tools import prepare_msa_and_tree
from fluxtomo.bio.stability_ddg import evaluate_structure_folding_stability
from fluxtomo.bio.storage_hdf5 import export_run_tsv, save_run_hdf5
from fluxtomo.bio.structure_3d import map_profiles_to_structure
from fluxtomo.config import PipelineConfig, ServerConfig
from fluxtomo.core.pipeline import run_fluxtomo_pipeline
from fluxtomo.server.database import JobDatabase


class TelemetryHub:
    def __init__(self) -> None:
        self._connections: dict[str, set[WebSocket]] = {}
        self._loop: asyncio.AbstractEventLoop | None = None

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    async def subscribe(self, job_id: str, ws: WebSocket) -> None:
        await ws.accept()
        self._connections.setdefault(job_id, set()).add(ws)

    def unsubscribe(self, job_id: str, ws: WebSocket) -> None:
        peers = self._connections.get(job_id)
        if peers is not None:
            peers.discard(ws)
            if not peers:
                self._connections.pop(job_id, None)

    def publish_sync(self, job_id: str, payload: dict[str, Any]) -> None:
        if self._loop is None or not self._connections.get(job_id):
            return
        asyncio.run_coroutine_threadsafe(self._broadcast(job_id, payload), self._loop)

    async def _broadcast(self, job_id: str, payload: dict[str, Any]) -> None:
        peers = list(self._connections.get(job_id, set()))
        dead: list[WebSocket] = []
        for ws in peers:
            try:
                await ws.send_json(payload)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.unsubscribe(job_id, ws)


class JobWorkerPool:
    def __init__(self, db: JobDatabase, hub: TelemetryHub, srv_cfg: ServerConfig) -> None:
        self.db = db
        self.hub = hub
        self.srv_cfg = srv_cfg
        self.executor = ThreadPoolExecutor(max_workers=max(1, srv_cfg.max_concurrent_jobs))

    def submit(
        self,
        job_id: str,
        work_dir: Path,
        fasta_path: Path,
        tree_path: Path | None,
        pdb_path: Path | None,
        config: PipelineConfig,
        run_potts_baseline: bool = True,
        chain_id: str | None = None,
    ) -> None:
        self.executor.submit(
            self._run_job,
            job_id,
            work_dir,
            fasta_path,
            tree_path,
            pdb_path,
            config,
            run_potts_baseline,
            chain_id,
        )

    def _run_job(
        self,
        job_id: str,
        work_dir: Path,
        fasta_path: Path,
        tree_path: Path | None,
        pdb_path: Path | None,
        config: PipelineConfig,
        run_potts_baseline: bool,
        chain_id: str | None,
    ) -> None:
        def _notify(stage: str, pct: float, metrics: dict[str, float] | None = None) -> None:
            self.db.update_progress(job_id, "running", stage, pct)
            self.hub.publish_sync(
                job_id,
                {
                    "job_id": job_id,
                    "status": "running",
                    "stage": stage,
                    "progress": pct,
                    "metrics": metrics or {},
                },
            )

        try:
            _notify("preparing_msa_and_tree", 0.02, None)
            prep_dir = work_dir / "prep"
            parsed = prepare_msa_and_tree(
                fasta_path=fasta_path,
                newick_path=tree_path,
                work_dir=prep_dir,
                config=config,
                srv_cfg=self.srv_cfg,
            )
            resolved_tree_path = work_dir / "resolved_tree.nwk"
            resolved_tree_path.write_text(parsed.newick_str + "\n", encoding="utf-8")

            res = run_fluxtomo_pipeline(
                tree=parsed.tree,
                msa_aa20=parsed.msa_aa20,
                config=config,
                progress_cb=_notify,
            )

            _notify("serializing_artifacts", 0.96, None)
            h5_path = save_run_hdf5(res, work_dir / "fluxtomo_results.h5")
            export_run_tsv(res, work_dir)

            potts_json_path: Path | None = None
            if (run_potts_baseline or config.run_external_baselines) and parsed.msa_aa20.shape[1] >= 2:
                if config.run_external_baselines:
                    b_comp = run_external_baselines(
                        fasta_path=fasta_path,
                        tree_path=resolved_tree_path,
                        msa_aa20=parsed.msa_aa20,
                        alphabets=res.alphabets,
                        pairs=res.pairs,
                        work_dir=work_dir / "baselines",
                        srv_cfg=self.srv_cfg,
                    )
                    base_payload = {
                        "potts_apc_matrix": b_comp.potts_apc_matrix.tolist(),
                        "mi_apc_matrix": b_comp.mi_apc_matrix.tolist(),
                        "hyphy_fel_pvals": (
                            b_comp.hyphy_fel_pvals.tolist()
                            if b_comp.hyphy_fel_pvals is not None
                            else None
                        ),
                        "hyphy_meme_pvals": (
                            b_comp.hyphy_meme_pvals.tolist()
                            if b_comp.hyphy_meme_pvals is not None
                            else None
                        ),
                        "iqtree_nonrev_ll": b_comp.iqtree_nonrev_ll,
                    }
                else:
                    apc_mat, _ = run_equilibrium_potts_baseline(
                        parsed.msa_aa20, res.alphabets, res.pairs
                    )
                    base_payload = {"potts_apc_matrix": apc_mat.tolist()}

                potts_json_path = work_dir / "potts_baseline.json"
                potts_json_path.write_text(json.dumps(base_payload), encoding="utf-8")

            structure_json_path: Path | None = None
            if pdb_path is not None and pdb_path.exists():
                consensus_aa = "".join(
                    a.labels[int(np.argmax(a.empirical_freq))] for a in res.alphabets
                )
                top_pairs = [
                    (r.site_i, r.site_j, r.hodge.schnakenberg_C4_G)
                    for r in res.pair_records[:12]
                ]
                s_map = map_profiles_to_structure(
                    structure_path=pdb_path,
                    ref_sequence_aa=consensus_aa,
                    site_profiles=res.site_profiles,
                    top_pairs=top_pairs,
                    out_dir=work_dir / "structure_3d",
                    chain_id=chain_id,
                )
                stab_rep = evaluate_structure_folding_stability(
                    structure_path=pdb_path,
                    alphabets=res.alphabets,
                    site_profiles=res.site_profiles,
                    chain_id=chain_id,
                    run_openmm=config.openmm_relax_structure,
                )
                structure_json_path = work_dir / "structure_payload.json"
                structure_json_path.write_text(
                    json.dumps(
                        {
                            "chain_id": s_map.chain_id,
                            "pdb_text": s_map.annotated_pdb_path.read_text(encoding="utf-8"),
                            "msa_to_resnum": {str(k): v for k, v in s_map.msa_to_resnum.items()},
                            "res_coords_ca": {
                                str(k): list(v) for k, v in s_map.res_coords_ca.items()
                            },
                            "site_c4_epr": res.site_profiles["site_c4_epr"].tolist(),
                            "site_folding_energy": res.site_profiles["site_folding_energy"].tolist(),
                            "site_mean_ddg": stab_rep.site_mean_ddg.tolist(),
                            "site_burial_contacts": stab_rep.site_burial_contacts.tolist(),
                            "stability_spearman_rho": stab_rep.spearman_phi_vs_ddg,
                            "stability_spearman_pval": stab_rep.spearman_pvalue,
                            "openmm_native_energy_kj": stab_rep.openmm_native_energy_kj,
                        }
                    ),
                    encoding="utf-8",
                )

            self.db.mark_completed(
                job_id=job_id,
                n_tips=res.n_tips,
                n_sites=res.n_sites,
                n_pairs=len(res.pair_records),
                h5_path=h5_path,
                potts_json_path=potts_json_path,
                structure_json_path=structure_json_path,
            )
            self.hub.publish_sync(
                job_id,
                {
                    "job_id": job_id,
                    "status": "completed",
                    "stage": "completed",
                    "progress": 1.0,
                    "metrics": {"n_pairs": float(len(res.pair_records))},
                },
            )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            self.db.mark_failed(job_id, err_msg)
            self.hub.publish_sync(
                job_id,
                {
                    "job_id": job_id,
                    "status": "failed",
                    "stage": "failed",
                    "progress": 0.0,
                    "error": err_msg,
                },
            )

    def shutdown(self) -> None:
        self.executor.shutdown(wait=False)

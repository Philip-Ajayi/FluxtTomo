from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import shutil
import uuid

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from fluxtomo import __version__
from fluxtomo.benchmarks.synthetic_datasets import CURATED_PRESETS, generate_curated_dataset
from fluxtomo.benchmarks.validation_suite import evaluate_benchmark_suite
from fluxtomo.bio.external_tools import discover_tools
from fluxtomo.bio.storage_hdf5 import load_pair_detail_hdf5, load_run_hdf5
from fluxtomo.config import PipelineConfig, ServerConfig
from fluxtomo.server.database import JobDatabase, JobRow
from fluxtomo.server.schemas import (
    BenchmarkReportOut,
    HealthStatusOut,
    JobCreateParams,
    JobRecordOut,
    PairComplexDetailOut,
    PresetOut,
    RunResultsOut,
    StructurePayloadOut,
)
from fluxtomo.server.worker import JobWorkerPool, TelemetryHub


def _row_to_schema(row: JobRow) -> JobRecordOut:
    return JobRecordOut(
        job_id=row.job_id,
        title=row.title,
        status=row.status,  # type: ignore[arg-type]
        stage=row.stage,
        progress=row.progress,
        created_at=row.created_at,
        updated_at=row.updated_at,
        n_tips=row.n_tips,
        n_sites=row.n_sites,
        n_pairs=row.n_pairs,
        has_structure=bool(row.has_structure),
        error_message=row.error_message,
        config=json.loads(row.config_json or "{}"),
    )


def create_app(
    srv_cfg: ServerConfig | None = None,
    frontend_dist_dir: Path | None = None,
) -> FastAPI:
    cfg = srv_cfg or ServerConfig()
    cfg.ensure_dirs()
    db = JobDatabase(cfg.db_url)
    hub = TelemetryHub()
    worker = JobWorkerPool(db=db, hub=hub, srv_cfg=cfg)

    def _verify_write_secret(x_fluxtomo_key: str | None = Header(default=None)) -> None:
        if cfg.api_key and x_fluxtomo_key != cfg.api_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-FluxTomo-Key header.")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        hub.bind_loop(asyncio.get_running_loop())
        yield
        worker.shutdown()

    application = FastAPI(
        title="FluxTomo Non-Equilibrium Evolutionary Flux Tomography API",
        version=__version__,
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origin_list(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/api/health", response_model=HealthStatusOut)
    def health() -> HealthStatusOut:
        tools = discover_tools(cfg)
        active, total = db.count_jobs()
        return HealthStatusOut(
            status="ok",
            version=__version__,
            tools={
                "mafft": tools.mafft is not None,
                "mmseqs2": tools.mmseqs is not None,
                "iqtree2": tools.iqtree is not None,
                "treetime": tools.treetime is not None,
                "hyphy": tools.hyphy is not None,
            },
            active_jobs=active,
            total_jobs=total,
        )

    @application.get("/api/presets", response_model=list[PresetOut])
    def list_presets() -> list[PresetOut]:
        return [
            PresetOut(
                preset_id=p.preset_id,
                title=p.title,
                mode=p.mode,
                n_tips=p.n_tips,
                n_sites=p.n_sites,
                description=p.description,
            )
            for p in CURATED_PRESETS.values()
        ]

    @application.post(
        "/api/jobs/preset/{preset_id}",
        response_model=JobRecordOut,
        dependencies=[Depends(_verify_write_secret)],
    )
    def run_preset_job(preset_id: str) -> JobRecordOut:
        if preset_id not in CURATED_PRESETS:
            raise HTTPException(status_code=404, detail=f"Unknown preset: {preset_id}")
        job_id = uuid.uuid4().hex[:12]
        work_dir = cfg.data_dir / "runs" / job_id
        fasta_p, tree_p, pdb_p, info = generate_curated_dataset(
            preset_id, work_dir / "inputs", seed=42
        )
        p_cfg = PipelineConfig(
            mode=info.mode,  # type: ignore[arg-type]
            max_active_states=8,
            em_rounds=3,
            rao_teh_samples_per_round=8,
            bootstrap_reps=30,
            run_external_baselines=False,
            n_workers=cfg.workers,
        )
        row = db.create_job(
            job_id=job_id,
            title=info.title,
            config_dict=p_cfg.model_dump(),
            work_dir=work_dir,
            fasta_path=fasta_p,
            tree_path=tree_p,
            pdb_path=pdb_p,
        )
        worker.submit(
            job_id=job_id,
            work_dir=work_dir,
            fasta_path=fasta_p,
            tree_path=tree_p,
            pdb_path=pdb_p,
            config=p_cfg,
            run_potts_baseline=True,
        )
        return _row_to_schema(row)

    @application.post(
        "/api/jobs",
        response_model=JobRecordOut,
        dependencies=[Depends(_verify_write_secret)],
    )
    async def create_job(
        fasta_file: UploadFile = File(...),
        tree_file: UploadFile | None = File(default=None),
        pdb_file: UploadFile | None = File(default=None),
        params_json: str = Form(default="{}"),
    ) -> JobRecordOut:
        try:
            params = JobCreateParams(**json.loads(params_json))
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid params_json: {exc}")

        job_id = uuid.uuid4().hex[:12]
        work_dir = cfg.data_dir / "runs" / job_id
        in_dir = work_dir / "inputs"
        in_dir.mkdir(parents=True, exist_ok=True)

        max_bytes = cfg.max_upload_mb * 1024 * 1024
        fasta_bytes = await fasta_file.read()
        if not fasta_bytes or len(fasta_bytes) > max_bytes:
            raise HTTPException(status_code=400, detail="Empty or oversized FASTA file.")
        fasta_path = in_dir / Path(fasta_file.filename or "input.fasta").name
        fasta_path.write_bytes(fasta_bytes)

        tree_path: Path | None = None
        if tree_file is not None and tree_file.filename:
            tree_bytes = await tree_file.read()
            if tree_bytes:
                tree_path = in_dir / Path(tree_file.filename).name
                tree_path.write_bytes(tree_bytes)

        pdb_path: Path | None = None
        if pdb_file is not None and pdb_file.filename:
            pdb_bytes = await pdb_file.read()
            if pdb_bytes:
                pdb_path = in_dir / Path(pdb_file.filename).name
                pdb_path.write_bytes(pdb_bytes)

        p_cfg = PipelineConfig(
            mode=params.mode,
            max_active_states=params.max_active_states,
            max_screened_pairs_per_site=params.max_screened_pairs_per_site,
            em_rounds=params.em_rounds,
            rao_teh_samples_per_round=params.rao_teh_samples_per_round,
            use_global_kinetic_plm=params.use_global_kinetic_plm,
            bootstrap_reps=params.bootstrap_reps,
            transition_transversion_ratio=params.transition_transversion_ratio,
            apobec_ct_bias=params.apobec_ct_bias,
            run_external_baselines=params.run_external_baselines,
            openmm_relax_structure=params.openmm_relax_structure,
            n_workers=cfg.workers,
        )
        row = db.create_job(
            job_id=job_id,
            title=params.title,
            config_dict=p_cfg.model_dump(),
            work_dir=work_dir,
            fasta_path=fasta_path,
            tree_path=tree_path,
            pdb_path=pdb_path,
        )
        worker.submit(
            job_id=job_id,
            work_dir=work_dir,
            fasta_path=fasta_path,
            tree_path=tree_path,
            pdb_path=pdb_path,
            config=p_cfg,
            run_potts_baseline=params.run_potts_baseline,
            chain_id=params.chain_id,
        )
        return _row_to_schema(row)

    @application.get("/api/jobs", response_model=list[JobRecordOut])
    def list_jobs() -> list[JobRecordOut]:
        return [_row_to_schema(r) for r in db.list_jobs()]

    @application.get("/api/jobs/{job_id}", response_model=JobRecordOut)
    def get_job(job_id: str) -> JobRecordOut:
        row = db.get_job(job_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return _row_to_schema(row)

    @application.delete(
        "/api/jobs/{job_id}",
        dependencies=[Depends(_verify_write_secret)],
    )
    def delete_job(job_id: str) -> dict[str, bool]:
        row = db.get_job(job_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Job not found")
        work_dir = Path(row.work_dir)
        db.delete_job(job_id)
        if work_dir.exists():
            shutil.rmtree(work_dir, ignore_errors=True)
        return {"deleted": True}

    @application.get("/api/jobs/{job_id}/results", response_model=RunResultsOut)
    def get_job_results(job_id: str) -> RunResultsOut:
        row = db.get_job(job_id)
        if row is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if row.status != "completed" or not row.h5_path:
            raise HTTPException(status_code=409, detail=f"Job status is '{row.status}'")
        h5_data = load_run_hdf5(Path(row.h5_path))

        potts_mat = None
        mi_mat = None
        fel_p = None
        meme_p = None
        nonrev_ll = None
        if row.potts_json_path and Path(row.potts_json_path).exists():
            b_data = json.loads(Path(row.potts_json_path).read_text(encoding="utf-8"))
            potts_mat = b_data.get("potts_apc_matrix")
            mi_mat = b_data.get("mi_apc_matrix")
            fel_p = b_data.get("hyphy_fel_pvals")
            meme_p = b_data.get("hyphy_meme_pvals")
            nonrev_ll = b_data.get("iqtree_nonrev_ll")

        nwk_path = Path(row.work_dir) / "resolved_tree.nwk"
        nwk_str = nwk_path.read_text(encoding="utf-8").strip() if nwk_path.exists() else None

        return RunResultsOut(
            job=_row_to_schema(row),
            em_history=h5_data["em_history"],
            alphabets=h5_data["alphabets"],
            site_profiles=h5_data["site_profiles"],
            direct_score_matrix=h5_data["direct_score_matrix"],
            potts_apc_matrix=potts_mat,
            mi_apc_matrix=mi_mat,
            hyphy_fel_pvals=fel_p,
            hyphy_meme_pvals=meme_p,
            iqtree_nonrev_ll=nonrev_ll,
            newick_str=nwk_str,
            pair_summary=h5_data["pair_summary"],
        )

    @application.get("/api/jobs/{job_id}/pairs/{site_i}/{site_j}", response_model=PairComplexDetailOut)
    def get_pair_detail(job_id: str, site_i: int, site_j: int) -> PairComplexDetailOut:
        row = db.get_job(job_id)
        if row is None or row.status != "completed" or not row.h5_path:
            raise HTTPException(status_code=404, detail="Completed job not found")
        try:
            detail = load_pair_detail_hdf5(Path(row.h5_path), site_i, site_j)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return PairComplexDetailOut(**detail)

    @application.get("/api/jobs/{job_id}/structure", response_model=StructurePayloadOut)
    def get_job_structure(job_id: str) -> StructurePayloadOut:
        row = db.get_job(job_id)
        if row is None or not row.structure_json_path or not Path(row.structure_json_path).exists():
            raise HTTPException(status_code=404, detail="Structure payload not available for this job")
        payload = json.loads(Path(row.structure_json_path).read_text(encoding="utf-8"))
        return StructurePayloadOut(**payload)

    @application.get("/api/jobs/{job_id}/download/{artifact}")
    def download_artifact(job_id: str, artifact: str):
        row = db.get_job(job_id)
        if row is None or row.status != "completed":
            raise HTTPException(status_code=404, detail="Completed job not found")
        wdir = Path(row.work_dir)
        artifact_map = {
            "h5": (wdir / "fluxtomo_results.h5", f"fluxtomo_{job_id}.h5"),
            "pairs_tsv": (wdir / "fluxtomo_pairs.tsv", f"fluxtomo_{job_id}_pairs.tsv"),
            "sites_tsv": (wdir / "fluxtomo_sites.tsv", f"fluxtomo_{job_id}_sites.tsv"),
            "resolved_nwk": (wdir / "resolved_tree.nwk", f"fluxtomo_{job_id}_tree.nwk"),
            "annotated_pdb": (wdir / "structure_3d" / "fluxtomo_annotated.pdb", f"fluxtomo_{job_id}.pdb"),
            "pymol_pml": (wdir / "structure_3d" / "visualize_fluxtomo.pml", f"fluxtomo_{job_id}.pml"),
            "chimerax_cxc": (wdir / "structure_3d" / "visualize_fluxtomo.cxc", f"fluxtomo_{job_id}.cxc"),
        }
        entry = artifact_map.get(artifact)
        if entry is None or not entry[0].exists():
            raise HTTPException(status_code=404, detail=f"Artifact '{artifact}' unavailable")
        return FileResponse(path=str(entry[0]), filename=entry[1])

    @application.post("/api/benchmarks/run", response_model=BenchmarkReportOut)
    async def run_benchmarks_endpoint(n_tips: int = 120, seed: int = 42) -> BenchmarkReportOut:
        n_tips = max(40, min(400, n_tips))
        loop = asyncio.get_running_loop()
        rep = await loop.run_in_executor(None, evaluate_benchmark_suite, n_tips, seed)
        return BenchmarkReportOut(**rep.__dict__)

    @application.websocket("/ws/jobs/{job_id}")
    async def job_ws(websocket: WebSocket, job_id: str) -> None:
        await hub.subscribe(job_id, websocket)
        row = db.get_job(job_id)
        if row is not None:
            await websocket.send_json(
                {
                    "job_id": job_id,
                    "status": row.status,
                    "stage": row.stage,
                    "progress": row.progress,
                    "error": row.error_message,
                }
            )
        try:
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            hub.unsubscribe(job_id, websocket)

    dist_path = (
        frontend_dist_dir
        or cfg.frontend_dist
        or Path(__file__).resolve().parents[2] / "frontend" / "dist"
    )
    if dist_path.exists() and (dist_path / "index.html").exists():
        dist_resolved = dist_path.resolve()
        assets_dir = dist_resolved / "assets"
        if assets_dir.exists():
            application.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

        @application.get("/{full_path:path}")
        async def spa_fallback(full_path: str):
            if full_path.startswith("api/") or full_path == "api" or full_path.startswith("ws/"):
                raise HTTPException(status_code=404, detail="Endpoint not found")
            target = (dist_resolved / full_path).resolve()
            if full_path and target.is_relative_to(dist_resolved) and target.is_file():
                return FileResponse(str(target))
            return FileResponse(str(dist_resolved / "index.html"))

    return application


app = create_app()

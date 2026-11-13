from __future__ import annotations

from pathlib import Path
import time

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from fluxtomo.cli import app as cli_app
from fluxtomo.config import ServerConfig
from fluxtomo.server.app import create_app


def test_cli_preset_and_run(tmp_path: Path) -> None:
    runner = CliRunner()
    preset_dir = tmp_path / "p"
    res1 = runner.invoke(cli_app, ["preset", "apobec3_hypermutation_control", "--out", str(preset_dir)])
    assert res1.exit_code == 0

    out_dir = tmp_path / "cli_out"
    res2 = runner.invoke(
        cli_app,
        [
            "run",
            "--fasta",
            str(preset_dir / "apobec3_hypermutation_control.fasta"),
            "--tree",
            str(preset_dir / "apobec3_hypermutation_control.nwk"),
            "--pdb",
            str(preset_dir / "apobec3_hypermutation_control.pdb"),
            "--out",
            str(out_dir),
            "--em-rounds",
            "1",
            "--bootstrap",
            "0",
        ],
    )
    assert res2.exit_code == 0, res2.stdout
    assert (out_dir / "fluxtomo_results.h5").exists()
    assert (out_dir / "fluxtomo_pairs.tsv").exists()
    assert (out_dir / "structure_3d" / "visualize_fluxtomo.pml").exists()


def test_fastapi_endpoints_and_secret_auth(tmp_path: Path, tmp_server_cfg: ServerConfig) -> None:
    app = create_app(srv_cfg=tmp_server_cfg)
    with TestClient(app) as client:
        h = client.get("/api/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        presets = client.get("/api/presets").json()
        assert len(presets) >= 3

        launch = client.post("/api/jobs/preset/spike_rbd_arms_race")
        assert launch.status_code == 200
        job_id = launch.json()["job_id"]

        status = "queued"
        for _ in range(240):
            r = client.get(f"/api/jobs/{job_id}")
            assert r.status_code == 200
            status = r.json()["status"]
            if status in ("completed", "failed"):
                break
            time.sleep(0.5)
        assert status == "completed"

        results = client.get(f"/api/jobs/{job_id}/results")
        assert results.status_code == 200
        payload = results.json()
        assert len(payload["pair_summary"]) > 0
        top = payload["pair_summary"][0]

        pair_det = client.get(f"/api/jobs/{job_id}/pairs/{top['site_i']}/{top['site_j']}")
        assert pair_det.status_code == 200
        assert len(pair_det.json()["omega_C4"]) > 0

        struct = client.get(f"/api/jobs/{job_id}/structure")
        assert struct.status_code == 200
        assert "ATOM" in struct.json()["pdb_text"]

        dl = client.get(f"/api/jobs/{job_id}/download/pymol_pml")
        assert dl.status_code == 200

        del_res = client.delete(f"/api/jobs/{job_id}")
        assert del_res.status_code == 200

    secured_cfg = ServerConfig(
        data_dir=tmp_path / "sec_data",
        db_url=f"sqlite:///{tmp_path / 'sec.db'}",
        api_key="lab-secret-token",
    )
    sec_app = create_app(srv_cfg=secured_cfg)
    with TestClient(sec_app) as sec_client:
        unauth = sec_client.post("/api/jobs/preset/spike_rbd_arms_race")
        assert unauth.status_code == 401
        auth_ok = sec_client.post(
            "/api/jobs/preset/spike_rbd_arms_race",
            headers={"X-FluxTomo-Key": "lab-secret-token"},
        )
        assert auth_ok.status_code == 200
        sec_id = auth_ok.json()["job_id"]
        for _ in range(240):
            sr = sec_client.get(f"/api/jobs/{sec_id}")
            if sr.json()["status"] in ("completed", "failed"):
                break
            time.sleep(0.5)
        assert sr.json()["status"] == "completed"
